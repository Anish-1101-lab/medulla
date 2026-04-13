#!/usr/bin/env python3
"""
experiments/ablation/run_ablation.py — Run TraceBench with and without validation.

Runs gpt-4o evaluation twice:
  - WITH validation: normal behavior (validate_fact checks query outputs)
  - WITHOUT validation: skip validation entirely

Usage:
    python experiments/ablation/run_ablation.py \\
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


CONDITIONS = {
    "with_validation": {"validate": True},
    "without_validation": {"validate": False},
}


def main():
    parser = argparse.ArgumentParser(
        description="Run TraceBench evaluation with and without validation (ablation study)."
    )
    parser.add_argument(
        "--traces-dir", required=True,
        help="Directory of SQLite DBs."
    )
    parser.add_argument(
        "--outline", required=True,
        help="Path to the Markdown outline file."
    )
    parser.add_argument(
        "--model-backend", default="openai",
        help="Model backend (default: openai)."
    )
    parser.add_argument(
        "--model-name", default="gpt-4o",
        help="Model name (default: gpt-4o)."
    )
    parser.add_argument(
        "--conditions", nargs="*", default=None,
        help="Which conditions to run (default: all). Options: with_validation, without_validation"
    )
    args = parser.parse_args()

    results_base = os.path.join(os.path.dirname(__file__), "results")

    db_files = sorted([
        f for f in os.listdir(args.traces_dir)
        if f.endswith(".db")
    ])

    if not db_files:
        logger.error(f"No .db files found in {args.traces_dir}")
        sys.exit(1)

    conditions_to_run = args.conditions or list(CONDITIONS.keys())

    for condition in conditions_to_run:
        if condition not in CONDITIONS:
            logger.error(f"Unknown condition: {condition}")
            continue

        validate = CONDITIONS[condition]["validate"]
        output_dir = os.path.join(results_base, condition)
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"\n{'='*60}")
        logger.info(f"Running condition: {condition} (validate={validate})")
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
                    model_backend=args.model_backend,
                    model_name=args.model_name,
                    validate=validate,
                )

                with open(output_path, "w") as f:
                    json.dump(result, f, indent=2, default=str)

                logger.info(f"  Completed {trace_name}: "
                            f"corrections={result.get('correction_count', 0)}/{result.get('total_facts', 0)}")
                completed += 1

            except Exception as e:
                logger.error(f"  Failed on {trace_name}: {e}", exc_info=True)

        logger.info(f"Condition {condition}: {completed} completed, {skipped} skipped.")


if __name__ == "__main__":
    main()
