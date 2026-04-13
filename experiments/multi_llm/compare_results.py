#!/usr/bin/env python3
"""
experiments/multi_llm/compare_results.py — Compare TraceBench results across multiple LLMs.

Usage:
    python experiments/multi_llm/compare_results.py [--results-base experiments/multi_llm/results]

Outputs:
    - comparison_table.csv
    - comparison_figure.pdf
    - correction_rate_figure.pdf
    - Prints LaTeX table to stdout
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


MODELS = ["gemini", "gpt-4o", "gpt-4o-mini"]
CATEGORIES = ["io500", "single_bench", "real_app", "total"]


def main():
    parser = argparse.ArgumentParser(
        description="Compare TraceBench results across multiple LLMs."
    )
    parser.add_argument(
        "--results-base", default=os.path.join(os.path.dirname(__file__), "results"),
        help="Base directory containing per-model result subdirectories."
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(__file__)

    # Load results for all models
    all_model_results = {}
    all_model_scores = {}

    for model in MODELS:
        model_dir = os.path.join(args.results_base, model)
        if not os.path.isdir(model_dir):
            logger.warning(f"No results directory for {model} at {model_dir}")
            continue

        results = load_results(model_dir)
        if not results:
            logger.warning(f"No results found for {model}")
            continue

        all_model_results[model] = results
        per_trace, by_category, overall = score_all(results, model)
        all_model_scores[model] = {
            "per_trace": per_trace,
            "by_category": by_category,
            "overall": overall,
        }

    if not all_model_scores:
        logger.error("No model results found. Run run_multi_llm.py first.")
        sys.exit(1)

    # --- Comparison table CSV ---
    csv_path = os.path.join(output_dir, "comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "category", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1"])

        for model in MODELS:
            if model not in all_model_scores:
                continue
            scores = all_model_scores[model]

            for category in sorted(scores["by_category"].keys()):
                tp, fp, fn, tn = scores["by_category"][category]
                acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
                writer.writerow([model, category, tp, fp, fn, tn,
                                 f"{acc:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

            tp, fp, fn, tn = scores["overall"]
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            writer.writerow([model, "total", tp, fp, fn, tn,
                             f"{acc:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}"])

    logger.info(f"Comparison CSV saved to {csv_path}")

    # --- Grouped bar chart: metrics per category per model ---
    fig_path = os.path.join(output_dir, "comparison_figure.pdf")
    metrics_names = ["precision", "recall", "f1"]
    models_present = [m for m in MODELS if m in all_model_scores]
    n_models = len(models_present)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(5 * len(CATEGORIES), 5), sharey=True)
    if len(CATEGORIES) == 1:
        axes = [axes]

    colors = ["#4A90D9", "#E57373", "#81C784"][:n_models]
    bar_width = 0.25

    for ax, category in zip(axes, CATEGORIES):
        x = np.arange(len(metrics_names))

        for i, model in enumerate(models_present):
            scores = all_model_scores[model]
            if category == "total":
                tp, fp, fn, tn = scores["overall"]
            else:
                tp, fp, fn, tn = scores["by_category"].get(category, (0, 0, 0, 0))
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            values = [prec, rec, f1]

            bars = ax.bar(x + i * bar_width, values, bar_width,
                         label=model if ax == axes[0] else "",
                         color=colors[i], edgecolor="white", linewidth=0.5)

            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f"{val:.2f}", ha="center", va="bottom", fontsize=7)

        ax.set_title(category.replace("_", " ").title(), fontsize=12, fontweight="bold")
        ax.set_xticks(x + bar_width * (n_models - 1) / 2)
        ax.set_xticklabels([m.title() for m in metrics_names], fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Comparison figure saved to {fig_path}")

    # --- Correction rate figure ---
    corr_fig_path = os.path.join(output_dir, "correction_rate_figure.pdf")
    correction_rates = {}

    for model in models_present:
        results = all_model_results[model]
        rates = []
        for trace_name, result in results.items():
            total = result.get("total_facts", 0)
            corrections = result.get("correction_count", 0)
            if total > 0:
                rates.append(corrections / total)
        correction_rates[model] = np.mean(rates) if rates else 0.0

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(models_present))
    rates = [correction_rates[m] for m in models_present]

    bars = ax.bar(x, rates, color=colors[:n_models], width=0.5, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models_present, fontsize=10)
    ax.set_ylabel("Validation Correction Rate", fontsize=11)
    ax.set_title("Average Correction Rate by Model", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(corr_fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Correction rate figure saved to {corr_fig_path}")

    # --- Print LaTeX table to stdout ---
    print("\n% LaTeX Table — Multi-LLM Comparison")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{Multi-LLM comparison on TraceBench.}")
    print("\\label{tab:multi_llm}")
    print("\\begin{tabular}{ll" + "c" * 4 + "}")
    print("\\toprule")
    print("Model & Category & Precision & Recall & F1 & Corr. Rate \\\\")
    print("\\midrule")

    for model in models_present:
        scores = all_model_scores[model]
        cr = correction_rates.get(model, 0.0)

        for category in sorted(scores["by_category"].keys()):
            tp, fp, fn, tn = scores["by_category"][category]
            acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
            cat_display = category.replace("_", " ").title()
            print(f"{model} & {cat_display} & {prec:.3f} & {rec:.3f} & {f1:.3f} & {cr:.3f} \\\\")

        tp, fp, fn, tn = scores["overall"]
        acc, prec, rec, f1 = compute_metrics(tp, fp, fn, tn)
        print(f"\\textbf{{{model}}} & \\textbf{{Total}} & \\textbf{{{prec:.3f}}} & \\textbf{{{rec:.3f}}} & \\textbf{{{f1:.3f}}} & \\textbf{{{cr:.3f}}} \\\\")
        print("\\midrule")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == "__main__":
    main()
