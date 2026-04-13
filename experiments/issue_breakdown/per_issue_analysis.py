#!/usr/bin/env python3
"""
experiments/issue_breakdown/per_issue_analysis.py — Per-issue label analysis.

Computes TP, FP, FN, F1 for each issue label for both Medulla and Drishti.

Usage:
    python experiments/issue_breakdown/per_issue_analysis.py \\
        [--medulla-results experiments/multi_llm/results/gpt-4o] \\
        [--drishti-results eval/baselines/drishti_results]
"""
import argparse
import csv
import json
import logging
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from eval.ground_truth import GROUND_TRUTH, ALL_LABELS
from eval.scorer import load_results


def compute_per_issue(results, tool_name):
    """
    For each issue label, compute TP, FP, FN across all traces.

    Returns: list of dicts with keys: label, tool, TP, FP, FN, F1
    """
    per_issue = []

    for label in ALL_LABELS:
        tp = fp = fn = 0

        for trace_name, result in results.items():
            gt = set(GROUND_TRUTH.get(trace_name, []))
            flagged = set(result.get("flagged_issues", []))

            actual = label in gt
            predicted = label in flagged

            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_issue.append({
            "label": label,
            "tool": tool_name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "F1": round(f1, 4),
        })

    return per_issue


def main():
    parser = argparse.ArgumentParser(
        description="Per-issue label analysis for Medulla and Drishti."
    )
    parser.add_argument(
        "--medulla-results",
        default=os.path.join(os.path.dirname(__file__), "..", "multi_llm", "results", "gpt-4o"),
        help="Directory containing Medulla (gpt-4o) results."
    )
    parser.add_argument(
        "--drishti-results",
        default=os.path.join(os.path.dirname(__file__), "..", "..", "eval", "baselines", "drishti_results"),
        help="Directory containing Drishti baseline results."
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(__file__)
    all_rows = []

    # --- Medulla results ---
    if os.path.isdir(args.medulla_results):
        medulla_results = load_results(args.medulla_results)
        logger.info(f"Loaded {len(medulla_results)} Medulla results.")
        medulla_per_issue = compute_per_issue(medulla_results, "medulla")
        all_rows.extend(medulla_per_issue)
    else:
        logger.warning(f"Medulla results not found at {args.medulla_results}. "
                        "Run experiments/multi_llm/run_multi_llm.py first.")
        # Add empty placeholder rows
        for label in ALL_LABELS:
            all_rows.append({"label": label, "tool": "medulla", "TP": 0, "FP": 0, "FN": 0, "F1": 0.0})

    # --- Drishti results ---
    if os.path.isdir(args.drishti_results):
        drishti_results = load_results(args.drishti_results)
        logger.info(f"Loaded {len(drishti_results)} Drishti results.")
        drishti_per_issue = compute_per_issue(drishti_results, "drishti")
        all_rows.extend(drishti_per_issue)
    else:
        logger.warning(f"Drishti baseline results not found at {args.drishti_results}. "
                        "Using empty placeholder results. "
                        "To add Drishti results, create JSON files in eval/baselines/drishti_results/.")
        for label in ALL_LABELS:
            all_rows.append({"label": label, "tool": "drishti", "TP": 0, "FP": 0, "FN": 0, "F1": 0.0})

    # --- Save CSV ---
    csv_path = os.path.join(output_dir, "per_issue_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "tool", "TP", "FP", "FN", "F1"])
        writer.writeheader()
        writer.writerows(all_rows)

    logger.info(f"Per-issue results saved to {csv_path}")

    # --- Print comparison ---
    print("\n" + "=" * 60)
    print("PER-ISSUE LABEL COMPARISON")
    print("=" * 60)

    medulla_f1 = {r["label"]: r["F1"] for r in all_rows if r["tool"] == "medulla"}
    drishti_f1 = {r["label"]: r["F1"] for r in all_rows if r["tool"] == "drishti"}

    medulla_better = []
    drishti_better = []

    for label in ALL_LABELS:
        m_f1 = medulla_f1.get(label, 0.0)
        d_f1 = drishti_f1.get(label, 0.0)
        if m_f1 > d_f1:
            medulla_better.append(label)
        elif d_f1 > m_f1:
            drishti_better.append(label)

    print(f"\nLabels where Medulla outperforms Drishti: {', '.join(medulla_better) if medulla_better else 'none'}")
    print(f"Labels where Drishti outperforms Medulla: {', '.join(drishti_better) if drishti_better else 'none'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
