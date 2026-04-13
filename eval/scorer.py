#!/usr/bin/env python3
"""
eval/scorer.py — Compute precision, recall, F1 against TraceBench ground truth.

Usage:
    python eval/scorer.py \\
        --results-dir eval/results/ \\
        --output-dir eval/scores/

Outputs:
    - results_summary.csv
    - results_table.tex
    - results_figure.pdf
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.ground_truth import GROUND_TRUTH, TRACE_CATEGORIES, ALL_LABELS


def compute_metrics(tp, fp, fn, tn):
    """Compute accuracy, precision, recall, F1 from confusion counts."""
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def score_trace(flagged_issues, ground_truth_labels):
    """
    Compare flagged_issues against ground truth labels.
    Each label is treated as a binary classification.

    Returns: (tp, fp, fn, tn) across all labels.
    """
    tp = fp = fn = tn = 0
    flagged_set = set(flagged_issues)
    gt_set = set(ground_truth_labels)

    for label in ALL_LABELS:
        predicted = label in flagged_set
        actual = label in gt_set

        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1

    return tp, fp, fn, tn


def load_results(results_dir):
    """Load all per-trace JSON result files."""
    results = {}
    for fname in os.listdir(results_dir):
        if not fname.endswith(".json"):
            continue
        trace_name = fname.replace(".json", "")
        with open(os.path.join(results_dir, fname)) as f:
            results[trace_name] = json.load(f)
    return results


def score_all(results, tool_name="medulla"):
    """
    Score all results against ground truth.

    Returns:
        per_trace: dict of trace_name -> (tp, fp, fn, tn)
        by_category: dict of category -> (tp, fp, fn, tn) aggregated
        overall: (tp, fp, fn, tn) aggregated over everything
    """
    per_trace = {}
    by_category = {}
    overall = [0, 0, 0, 0]

    for trace_name, result in results.items():
        gt = GROUND_TRUTH.get(trace_name, [])
        flagged = result.get("flagged_issues", [])
        tp, fp, fn, tn = score_trace(flagged, gt)
        per_trace[trace_name] = (tp, fp, fn, tn)

        category = TRACE_CATEGORIES.get(trace_name, "unknown")
        if category not in by_category:
            by_category[category] = [0, 0, 0, 0]
        by_category[category][0] += tp
        by_category[category][1] += fp
        by_category[category][2] += fn
        by_category[category][3] += tn

        overall[0] += tp
        overall[1] += fp
        overall[2] += fn
        overall[3] += tn

    return per_trace, by_category, tuple(overall)


def main():
    parser = argparse.ArgumentParser(
        description="Score Medulla results against TraceBench ground truth."
    )
    parser.add_argument(
        "--results-dir", required=True,
        help="Directory containing per-trace JSON result files."
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory to save scoring outputs."
    )
    parser.add_argument(
        "--tool-name", default="medulla",
        help="Name of the tool being scored (for CSV/table output)."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load results
    results = load_results(args.results_dir)
    if not results:
        logger.error(f"No results found in {args.results_dir}")
        sys.exit(1)

    logger.info(f"Loaded {len(results)} trace results.")

    # Score
    per_trace, by_category, overall = score_all(results, args.tool_name)

    # --- CSV output ---
    csv_path = os.path.join(args.output_dir, "results_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "tool", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1"])

        for category in sorted(by_category.keys()):
            tp, fp, fn, tn = by_category[category]
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            writer.writerow([category, args.tool_name, tp, fp, fn, tn,
                             f"{acc:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

        tp, fp, fn, tn = overall
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        writer.writerow(["total", args.tool_name, tp, fp, fn, tn,
                         f"{acc:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

    logger.info(f"CSV saved to {csv_path}")

    # --- LaTeX table ---
    tex_path = os.path.join(args.output_dir, "results_table.tex")
    with open(tex_path, "w") as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{TraceBench evaluation results.}\n")
        f.write("\\label{tab:results}\n")
        f.write("\\begin{tabular}{lcccccccc}\n")
        f.write("\\toprule\n")
        f.write("Category & Tool & TP & FP & FN & TN & Accuracy & Precision & Recall & F1 \\\\\n")
        f.write("\\midrule\n")

        for category in sorted(by_category.keys()):
            tp, fp, fn, tn = by_category[category]
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            cat_display = category.replace("_", " ").title()
            f.write(f"{cat_display} & {args.tool_name} & {tp} & {fp} & {fn} & {tn} & "
                    f"{acc:.3f} & {prec:.3f} & {rec:.3f} & {f1:.3f} \\\\\n")

        tp, fp, fn, tn = overall
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        f.write("\\midrule\n")
        f.write(f"Total & {args.tool_name} & {tp} & {fp} & {fn} & {tn} & "
                f"{acc:.3f} & {prec:.3f} & {rec:.3f} & {f1:.3f} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    logger.info(f"LaTeX table saved to {tex_path}")

    # --- Bar chart ---
    fig_path = os.path.join(args.output_dir, "results_figure.pdf")
    categories = sorted(by_category.keys()) + ["total"]
    metrics_data = {"accuracy": [], "precision": [], "recall": [], "f1": []}

    for cat in categories:
        if cat == "total":
            tp, fp, fn, tn = overall
        else:
            tp, fp, fn, tn = by_category[cat]
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        metrics_data["accuracy"].append(acc)
        metrics_data["precision"].append(prec)
        metrics_data["recall"].append(rec)
        metrics_data["f1"].append(f1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    cat_labels = [c.replace("_", "\n").title() for c in categories]
    x = np.arange(len(categories))
    bar_color = "#4A90D9"

    for ax, (metric_name, values) in zip(axes, metrics_data.items()):
        bars = ax.bar(x, values, color=bar_color, width=0.6, edgecolor="white", linewidth=0.5)
        ax.set_title(metric_name.title(), fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cat_labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score" if ax == axes[0] else "")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # Add value labels
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Figure saved to {fig_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Scoring Summary")
    for cat in sorted(by_category.keys()):
        tp, fp, fn, tn = by_category[cat]
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        print(f"  {cat:20s}: P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
    tp, fp, fn, tn = overall
    acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
    print(f"  {'TOTAL':20s}: P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
