#!/usr/bin/env python3
"""
experiments/multi_llm/run_multi_llm.py — Run TraceBench evaluation with multiple LLM backends.

Runs generate_report() on all 35 TraceBench traces with three model configurations:
  - gemini: MODEL_BACKEND=gemini, GEMINI_MODEL from env (default gemini-2.5-flash)
  - gpt-4o: MODEL_BACKEND=openai, MODEL_NAME=gpt-4o
  - gpt-4o-mini: MODEL_BACKEND=openai, MODEL_NAME=gpt-4o-mini

Usage:
    python experiments/multi_llm/run_multi_llm.py \\
        --traces-dir real_app_dbs/ \\
        --outline outlines/outline.md
"""
import argparse
import json
import logging
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

MODEL_CONFIGS = {
    "gemini": {
        "model_backend": "gemini",
        "model_name": os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite-preview-02-05"),
    },
    "gpt-4o": {
        "model_backend": "openai",
        "model_name": "gpt-4o",
    },
    "gpt-4o-mini": {
        "model_backend": "openai",
        "model_name": "gpt-4o-mini",
    },
    "llama-3-8b": {
        "model_backend": "huggingface",
        "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
    },
    "llama-3-70b": {
        "model_backend": "huggingface",
        "model_name": "meta-llama/Meta-Llama-3-70B-Instruct",
    },
    "mistral-7b": {
        "model_backend": "huggingface",
        "model_name": "mistralai/Mistral-7B-Instruct-v0.3",
    },
    "gemma-2b": {
        "model_backend": "huggingface",
        "model_name": "google/gemma-2-2b-it",
    },
    "gemma-3-12b": {
        "model_backend": "huggingface",
        "model_name": "google/gemma-3-12b-it",
    },
    "ollama-llama-3.2": {
        "model_backend": "ollama",
        "model_name": "llama3.2",
    },
    "ollama-gemma4": {
        "model_backend": "ollama",
        "model_name": "gemma4:31b-cloud",
    },
}


def main():
    parser = argparse.ArgumentParser(
        description="Run TraceBench evaluation with multiple LLM backends."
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
        "--models", nargs="*", default=None,
        help=f"Which models to run (default: all). Options: {', '.join(MODEL_CONFIGS.keys())}"
    )
    args = parser.parse_args()

    results_base = os.path.join(os.path.dirname(__file__), "results")

    # Find all .db files
    db_files = sorted([
        f for f in os.listdir(args.traces_dir)
        if f.endswith(".db")
    ])

    if not db_files:
        logger.error(f"No .db files found in {args.traces_dir}")
        sys.exit(1)

    models_to_run = args.models or list(MODEL_CONFIGS.keys())

    for model_key in models_to_run:
        if model_key not in MODEL_CONFIGS:
            logger.error(f"Unknown model: {model_key}. Options: {list(MODEL_CONFIGS.keys())}")
            continue

        config = MODEL_CONFIGS[model_key]
        output_dir = os.path.join(results_base, model_key)
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"\n{'='*60}")
        logger.info(f"Running model: {model_key} ({config['model_backend']}/{config['model_name']})")
        logger.info(f"{'='*60}")

        completed = 0
        skipped = 0

        for db_file in db_files:
            trace_name = db_file.replace(".db", "")
            output_path = os.path.join(output_dir, f"{trace_name}.json")

            if os.path.exists(output_path):
                logger.info(f"  Skipping {trace_name} — output exists.")
                skipped += 1
                continue

            db_path = f"sqlite:///{os.path.join(args.traces_dir, db_file)}"
            logger.info(f"  Running {trace_name}...")

            try:
                from report_runner import generate_report
                result = generate_report(
                    outline_path=args.outline,
                    db_path=db_path,
                    model_backend=config["model_backend"],
                    model_name=config["model_name"],
                    validate=True,
                )

                with open(output_path, "w") as f:
                    json.dump(result, f, indent=2, default=str)

                logger.info(f"  Completed {trace_name}: "
                            f"corrections={result.get('correction_count', 0)}/{result.get('total_facts', 0)}")
                completed += 1

            except Exception as e:
                logger.error(f"  Failed on {trace_name}: {e}", exc_info=True)

        logger.info(f"Model {model_key}: {completed} completed, {skipped} skipped, "
                     f"{len(db_files) - completed - skipped} failed.")


if __name__ == "__main__":
    main()
