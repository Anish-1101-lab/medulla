#!/usr/bin/env python3
"""
experiments/ablation/compare_ablation.py — Compare with-validation vs without-validation results.

Usage:
    python experiments/ablation/compare_ablation.py [--results-base experiments/ablation/results]

Outputs:
    - ablation_table.csv
    - ablation_figure.pdf
    - Prints counterfactual precision to stdout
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

from eval.ground_truth import GROUND_TRUTH, TRACE_CATEGORIES, ALL_LABELS
from eval.scorer import score_trace, compute_metrics, load_results, score_all


CONDITIONS = ["with_validation", "without_validation"]
CATEGORIES = ["io500", "single_bench", "real_app", "total"]


def main():
    parser = argparse.ArgumentParser(
        description="Compare validation ablation results."
    )
    parser.add_argument(
        "--results-base", default=os.path.join(os.path.dirname(__file__), "results"),
        help="Base directory containing condition subdirectories."
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(__file__)

    # Load results for both conditions
    all_condition_results = {}
    all_condition_scores = {}

    for condition in CONDITIONS:
        cond_dir = os.path.join(args.results_base, condition)
        if not os.path.isdir(cond_dir):
            logger.warning(f"No results directory for {condition} at {cond_dir}")
            continue

        results = load_results(cond_dir)
        if not results:
            logger.warning(f"No results found for {condition}")
            continue

        all_condition_results[condition] = results
        per_trace, by_category, overall = score_all(results, condition)
        all_condition_scores[condition] = {
            "per_trace": per_trace,
            "by_category": by_category,
            "overall": overall,
        }

    if not all_condition_scores:
        logger.error("No results found. Run run_ablation.py first.")
        sys.exit(1)

    # --- ablation_table.csv ---
    csv_path = os.path.join(output_dir, "ablation_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "category", "precision", "recall", "f1"])

        for condition in CONDITIONS:
            if condition not in all_condition_scores:
                continue
            scores = all_condition_scores[condition]

            for category in sorted(scores["by_category"].keys()):
                tp, fp, fn, tn = scores["by_category"][category]
                acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
                writer.writerow([condition, category, f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

            tp, fp, fn, tn = scores["overall"]
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            writer.writerow([condition, "total", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

    logger.info(f"Ablation CSV saved to {csv_path}")

    # --- Side-by-side bar chart ---
    fig_path = os.path.join(output_dir, "ablation_figure.pdf")
    conditions_present = [c for c in CONDITIONS if c in all_condition_scores]
    n_conditions = len(conditions_present)
    metrics_names = ["precision", "recall", "f1"]
    colors = ["#4A90D9", "#E57373"][:n_conditions]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(5 * len(CATEGORIES), 5), sharey=True)
    if len(CATEGORIES) == 1:
        axes = [axes]

    bar_width = 0.3

    for ax, category in zip(axes, CATEGORIES):
        x = np.arange(len(metrics_names))

        for i, condition in enumerate(conditions_present):
            scores = all_condition_scores[condition]
            if category == "total":
                tp, fp, fn, tn = scores["overall"]
            else:
                tp, fp, fn, tn = scores["by_category"].get(category, (0, 0, 0, 0))
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            values = [prec, rec, f1]

            label = condition.replace("_", " ").title() if ax == axes[0] else ""
            bars = ax.bar(x + i * bar_width, values, bar_width,
                         label=label, color=colors[i], edgecolor="white", linewidth=0.5)

            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f"{val:.2f}", ha="center", va="bottom", fontsize=7)

        ax.set_title(category.replace("_", " ").title(), fontsize=12, fontweight="bold")
        ax.set_xticks(x + bar_width * (n_conditions - 1) / 2)
        ax.set_xticklabels([m.title() for m in metrics_names], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Ablation figure saved to {fig_path}")

    # --- Counterfactual precision analysis ---
    # For the with_validation condition: compute what precision would have been
    # if corrections had not been applied (i.e., using incorrect claims as correct)
    print("\n" + "=" * 60)
    print("VALIDATION ABLATION ANALYSIS")
    print("=" * 60)

    if "with_validation" in all_condition_results:
        results_wv = all_condition_results["with_validation"]
        total_corrections = 0
        total_facts_count = 0

        for trace_name, result in results_wv.items():
            total_corrections += result.get("correction_count", 0)
            total_facts_count += result.get("total_facts", 0)

        correction_rate = total_corrections / total_facts_count if total_facts_count > 0 else 0.0

        print(f"\nWith Validation:")
        print(f"  Total facts validated: {total_facts_count}")
        print(f"  Total corrections made: {total_corrections}")
        print(f"  Correction rate: {correction_rate:.4f} ({correction_rate*100:.1f}%)")

        # The counterfactual: without corrections, some correct facts would have been wrong
        # This means the effective accuracy of the LLM's raw outputs was (1 - correction_rate)
        counterfactual_precision = 1.0 - correction_rate
        print(f"\n  *** Counterfactual precision without corrections: {counterfactual_precision:.4f} ***")
        print(f"  (This is the key number for the paper: without the validation loop,")
        print(f"   the LLM's fact-level accuracy would have been only {counterfactual_precision*100:.1f}%)")

    for condition in conditions_present:
        scores = all_condition_scores[condition]
        tp, fp, fn, tn = scores["overall"]
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        print(f"\n{condition.replace('_', ' ').title()}:")
        print(f"  Overall: P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")

    print("=" * 60)


if __name__ == "__main__":
    main()
