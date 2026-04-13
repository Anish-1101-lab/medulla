#!/usr/bin/env python3
"""
eval/tracebench_runner.py — Run Medulla on all TraceBench traces.

Usage:
    python eval/tracebench_runner.py \\
        --traces-dir real_app_dbs/ \\
        --outline outlines/outline.md \\
        --output-dir eval/results/ \\
        [--model-backend gemini] \\
        [--model-name gemini-2.5-flash]
"""
import argparse
import json
import logging
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    parser = argparse.ArgumentParser(
        description="Run Medulla on TraceBench traces and save per-trace results as JSON."
    )
    parser.add_argument(
        "--traces-dir", required=True,
        help="Directory of SQLite DBs (one per trace, named <trace_name>.db)."
    )
    parser.add_argument(
        "--outline", required=True,
        help="Path to the Markdown outline file."
    )
    parser.add_argument(
        "--model-backend", default=None,
        help="Model backend: 'gemini' or 'openai'. Defaults to env var MODEL_BACKEND."
    )
    parser.add_argument(
        "--model-name", default=None,
        help="Model name (e.g. 'gpt-4o', 'gemini-2.5-flash'). Defaults to env var."
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory to save per-trace JSON results."
    )
    parser.add_argument(
        "--validate", default=True, type=lambda x: x.lower() != "false",
        help="Whether to run fact validation (default: true)."
    )
    args = parser.parse_args()

    # Ensure output dir exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Find all .db files in traces directory
    db_files = sorted([
        f for f in os.listdir(args.traces_dir)
        if f.endswith(".db")
    ])

    if not db_files:
        logger.error(f"No .db files found in {args.traces_dir}")
        sys.exit(1)

    completed = 0
    skipped = 0
    failed = 0

    for db_file in db_files:
        trace_name = db_file.replace(".db", "")
        output_path = os.path.join(args.output_dir, f"{trace_name}.json")

        # Skip if output already exists (resumable)
        if os.path.exists(output_path):
            logger.info(f"Skipping {trace_name} — output already exists at {output_path}")
            skipped += 1
            continue

        db_path = f"sqlite:///{os.path.join(args.traces_dir, db_file)}"
        logger.info(f"Running trace: {trace_name} (db: {db_path})")

        try:
            from report_runner import generate_report
            result = generate_report(
                outline_path=args.outline,
                db_path=db_path,
                model_backend=args.model_backend,
                model_name=args.model_name,
                validate=args.validate,
            )

            # Save result as JSON
            with open(output_path, "w") as f:
                json.dump(result, f, indent=2, default=str)

            logger.info(f"Completed {trace_name}: {len(result.get('flagged_issues', []))} issues flagged, "
                        f"{result.get('correction_count', 0)} corrections out of {result.get('total_facts', 0)} facts.")
            completed += 1

        except Exception as e:
            logger.error(f"Failed on trace {trace_name}: {e}", exc_info=True)
            failed += 1

    # Summary
    print("\n" + "=" * 60)
    print(f"TraceBench Runner Summary")
    print(f"  Completed: {completed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Failed:    {failed}")
    print(f"  Total:     {len(db_files)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
