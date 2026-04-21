"""
report_runner.py — Programmatic report generation for evaluation.

Extracts the core logic from parse.py into a callable function.
"""
import logging
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def generate_report(outline_path: str, db_path: str, model_backend: str = None, model_name: str = None, validate: bool = True) -> dict:
    """
    Generate a Medulla report for a single trace.

    Args:
        outline_path: Path to the Markdown outline file.
        db_path: SQLAlchemy DB URL (e.g. "sqlite:///real_app_dbs/trace_7.db").
        model_backend: "gemini" or "openai". Overrides env var if provided.
        model_name: Model name (e.g. "gpt-4o", "gemini-2.5-flash"). Overrides env var if provided.
        validate: If True (default), run validate_fact() loop. If False, skip validation.

    Returns:
        dict with keys: trace_name, flagged_issues, raw_report, facts,
                        correction_count, total_facts
    """
    # Set environment variables for this run
    os.environ["DB_PATH"] = db_path
    if model_backend:
        os.environ["MODEL_BACKEND"] = model_backend
    if model_name:
        if model_backend == "openai":
            os.environ["MODEL_NAME"] = model_name
        else:
            os.environ["GEMINI_MODEL"] = model_name

    os.environ["MD_FILE"] = outline_path

    # Reinitialize the DB engine
    import nerves
    nerves.reinit_engine(db_path)

    # Re-import/re-initialize markdown_to_tree to pick up the new MD_FILE
    # We need to reload the module to re-parse the outline
    import importlib
    import markdown_to_tree
    importlib.reload(markdown_to_tree)
    root = markdown_to_tree.root

    import postparse
    importlib.reload(postparse)
    postparse.process_node(root)

    # Reset the completions counter
    import chat as chat_module
    chat_module.completions = 0
    # Override the module-level backend
    chat_module._model_backend = model_backend or os.getenv("MODEL_BACKEND", "gemini")

    # Track corrections
    _original_validate_fact = chat_module.Chat.validate_fact
    correction_count = [0]
    total_facts = [0]

    def _tracking_validate_fact(self, fact):
        total_facts[0] += 1
        result = _original_validate_fact(self, fact)
        if result is False:
            correction_count[0] += 1
        return result

    # Monkey-patch validate_fact to track corrections
    chat_module.Chat.validate_fact = _tracking_validate_fact

    try:
        # --- Run the parse.py logic ---
        from anytree import RenderTree, PreOrderIter
        from anytree.search import find

        def find_node(search_root, name):
            return find(search_root, lambda n: n.name == name)

        def attach_prompt(node):
            if node.example != '':
                example = f"Example analysis:\n{node.example}"
            else:
                example = ''

            assert len(node.ancestors) != 0
            table_of_contents = []
            for p in list(node.ancestors[1:]) + [node]:
                text = f"{p.section_number} - {p.title}"
                if hasattr(p, 'example') and p.example:
                    text += f" [Example: {p.example}]"
                table_of_contents += [text]
            parents_toc = '\n'.join(table_of_contents)

            import prompts as prompts_module
            import descriptions
            node.sys_prompt = (
                prompts_module.prompt_skel_brain.format(
                    title=node.title,
                    example=example,
                    parents_toc=parents_toc,
                )
                + prompts_module.prompt_skel_medulla
                + prompts_module.prompt_skel_nerves.format(data_sources=descriptions.list_tables())
                + prompts_module.prompt_skel_header.format(header_info=nerves.sql_query("select nprocs as ranks, runtime as runtime_seconds from header;")['output'][0])
            )

            if hasattr(node, 'context_from'):
                ctx_id = node.context_from
                subnode = find_node(root, ctx_id)
                context = get_value(subnode)
                node.sys_prompt += prompts_module.prompt_skel_context.format(context=context)

            if getattr(node.parent, 'children_eval', None) == 'sequential':
                siblings = node.parent.children
                assert node in siblings
                less_siblings = siblings[:siblings.index(node)]
                if len(less_siblings) > 0 and not (getattr(node.parent.parent, 'children_eval', None) == 'sequential' and node.parent.parent.children[0] != node.parent):
                    previous_section_conclusions = '\n'.join(sib.value for sib in less_siblings)
                    if getattr(node.parent.parent, 'children_eval', None) == 'sequential' and node.parent.parent.children[0] != node.parent:
                        previous_section_conclusions = node.parent.parent.children[0].value + '\n' + f"> {node.parent.section_number}: {node.parent.title}\n" + previous_section_conclusions
                    node.sys_prompt += \
                        prompts_module.prompt_skel_accum.format(previous_section_conclusions=previous_section_conclusions)

        def attach_node_value(node):
            approach = "No approach given by the user. Please rely on the title and any example given and the rest of the report." if node.approach == '' or node.approach == None else node.approach

            while getattr(node, 'facts', None) == None:
                node.chat = chat_module.create_chat(
                    node.sys_prompt, approach,
                    breakpoint_on_failure=True,
                    fact_list_from_output=lambda x: x,
                    model_backend=model_backend,
                    model_name=model_name,
                    validate=validate,
                )

                node.facts = node.chat.run_until_completion()

            if len(getattr(node, 'flags', {})) > 0:
                node.flagged = node.chat.check_flags(node.flags)

            all_conclusions = []
            if isinstance(node.facts, list):
                for fact in node.facts:
                    if isinstance(fact, dict):
                        all_conclusions.append(fact.get('conclusion', str(fact)))
                    else:
                        all_conclusions.append(str(fact))
            else:
                all_conclusions.append(str(node.facts))
                
            conclusions = '\n'.join(all_conclusions)
            node.value = f"> {node.section_number}: {node.title}\n{conclusions}\n"

        def handle(node):
            if len(node.children) > 1:
                for child in node.children:
                    handle(child)

                subsections = '\n'.join([child.value for child in node.children])
                node.value = f"> {node.section_number}: {node.title}\n{subsections}\n"
            else:
                attach_prompt(node)
                attach_node_value(node)

        def get_value(node):
            if getattr(node, 'value', None):
                return node.value
            else:
                handle(node)
                return node.value

        # Run the report
        handle(root)

        # Collect flagged issues
        root.all_flagged = {}
        for node in PreOrderIter(root):
            if hasattr(node, "flagged") and isinstance(node.flagged, dict):
                root.all_flagged |= node.flagged

        # Collect all facts
        all_facts = []
        for node in PreOrderIter(root):
            if hasattr(node, "facts") and node.facts:
                all_facts.extend(node.facts)

        # Build raw report text
        raw_report = root.value if hasattr(root, 'value') else ""

        # Convert flagged issues to label list
        flagged_issues = list(root.all_flagged.keys())

        # Normalize flag names to ground truth label format
        flag_to_label = {
            "HIGH_METADATA_LOAD": "high_metadata_load",
            "MISALIGNED_ACCESS": "misaligned_write",  # maps to both, but conservatively one
            "RANDOM_READS": "random_access_read",
            "RANDOM_WRITES": "random_access_write",
            "SMALL_READS": "small_read_io",
            "SMALL_WRITES": "small_write_io",
            "REDUNDANT_READS": "redundant_reads",
            "OST_LOAD_IMBALANCE": "server_load_imbalance",
            "RANK_LOAD_IMBALANCE": "rank_load_imbalance",
            "NO_MPIIO": "multi_process_no_mpi",
            "ALL_INDEPENDENT_READS": "no_collective_io_read",
            "ALL_INDEPENDENT_WRITES": "no_collective_io_write",
            "HIGH_STDIO": "low_level_library_write",
        }
        normalized_issues = []
        for flag in flagged_issues:
            label = flag_to_label.get(flag, flag.lower())
            normalized_issues.append(label)

        trace_name = os.path.basename(db_path).replace(".db", "")

        return {
            "trace_name": trace_name,
            "flagged_issues": normalized_issues,
            "raw_flags": dict(root.all_flagged),
            "raw_report": raw_report,
            "facts": [{"query": f.get("query", ""), "output": f.get("output", ""), "conclusion": f.get("conclusion", "")} for f in all_facts],
            "correction_count": correction_count[0],
            "total_facts": total_facts[0],
            "completions": chat_module.completions,
        }
    finally:
        # Restore original validate_fact
        chat_module.Chat.validate_fact = _original_validate_fact
