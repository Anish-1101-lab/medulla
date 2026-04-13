#!/usr/bin/env python3
"""
experiments/issue_breakdown/plot_issue_breakdown.py — Visualize per-issue label analysis.

Usage:
    python experiments/issue_breakdown/plot_issue_breakdown.py

Outputs:
    - per_issue_heatmap.pdf
    - ioagent_recall_breakdown.pdf (placeholder if IOAgent results unavailable)
"""
import argparse
import csv
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from eval.ground_truth import ALL_LABELS


def main():
    parser = argparse.ArgumentParser(
        description="Plot per-issue label analysis results."
    )
    parser.add_argument(
        "--csv", default=os.path.join(os.path.dirname(__file__), "per_issue_results.csv"),
        help="Path to per_issue_results.csv."
    )
    parser.add_argument(
        "--ioagent-results", default=os.path.join(os.path.dirname(__file__), "..", "..", "eval", "baselines", "ioagent_results"),
        help="Directory containing IOAgent baseline results."
    )
    args = parser.parse_args()

    output_dir = os.path.dirname(__file__)

    # Load per-issue CSV
    if not os.path.exists(args.csv):
        logger.error(f"Per-issue results CSV not found at {args.csv}. "
                      "Run per_issue_analysis.py first.")
        sys.exit(1)

    df = pd.read_csv(args.csv)

    # --- Heatmap: rows = issue labels, columns = tools, color = F1 ---
    heatmap_path = os.path.join(output_dir, "per_issue_heatmap.pdf")

    # Pivot the data
    tools = df["tool"].unique()
    heatmap_data = df.pivot(index="label", columns="tool", values="F1")
    heatmap_data = heatmap_data.reindex(ALL_LABELS)  # ensure consistent ordering

    fig, ax = plt.subplots(figsize=(4 + len(tools) * 1.5, max(6, len(ALL_LABELS) * 0.4)))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        cbar_kws={"label": "F1 Score"},
    )

    ax.set_title("Per-Issue F1 Score by Tool", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Issue Label", fontsize=11)
    ax.set_xlabel("Tool", fontsize=11)

    # Format y-axis labels
    ylabels = [l.replace("_", " ").title() for l in ALL_LABELS]
    ax.set_yticklabels(ylabels, fontsize=8, rotation=0)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=9)

    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Heatmap saved to {heatmap_path}")

    # --- IOAgent recall breakdown ---
    ioagent_path = os.path.join(output_dir, "ioagent_recall_breakdown.pdf")

    if os.path.isdir(args.ioagent_results) and os.listdir(args.ioagent_results):
        # Load IOAgent results and compute TP/FP per label
        from eval.scorer import load_results
        ioagent_results = load_results(args.ioagent_results)
        from eval.ground_truth import GROUND_TRUTH

        tp_per_label = {l: 0 for l in ALL_LABELS}
        fp_per_label = {l: 0 for l in ALL_LABELS}

        for trace_name, result in ioagent_results.items():
            gt = set(GROUND_TRUTH.get(trace_name, []))
            flagged = set(result.get("flagged_issues", []))

            for label in ALL_LABELS:
                if label in flagged:
                    if label in gt:
                        tp_per_label[label] += 1
                    else:
                        fp_per_label[label] += 1

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(ALL_LABELS))
        tp_vals = [tp_per_label[l] for l in ALL_LABELS]
        fp_vals = [fp_per_label[l] for l in ALL_LABELS]

        ax.bar(x, tp_vals, label="True Positives", color="#81C784", edgecolor="white")
        ax.bar(x, fp_vals, bottom=tp_vals, label="False Positives", color="#E57373", edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels([l.replace("_", "\n") for l in ALL_LABELS], fontsize=6, rotation=45, ha="right")
        ax.set_ylabel("Count")
        ax.set_title("IOAgent Recall Breakdown: TP vs FP per Label", fontsize=13, fontweight="bold")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        plt.savefig(ioagent_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"IOAgent recall breakdown saved to {ioagent_path}")
    else:
        logger.warning(f"IOAgent results not found at {args.ioagent_results}. "
                        "Creating placeholder figure. "
                        "To add IOAgent results, create JSON files in eval/baselines/ioagent_results/.")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "IOAgent results not available.\n"
                "Place results in eval/baselines/ioagent_results/ and re-run.",
                ha="center", va="center", fontsize=12, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFF3E0", edgecolor="#FF9800"))
        ax.set_title("IOAgent Recall Breakdown (Placeholder)", fontsize=13, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        plt.tight_layout()
        plt.savefig(ioagent_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Placeholder IOAgent figure saved to {ioagent_path}")

    # --- Print comparison text for the paper ---
    medulla_f1 = {}
    drishti_f1 = {}

    for _, row in df.iterrows():
        if row["tool"] == "medulla":
            medulla_f1[row["label"]] = row["F1"]
        elif row["tool"] == "drishti":
            drishti_f1[row["label"]] = row["F1"]

    medulla_better = []
    drishti_better = []

    for label in ALL_LABELS:
        m = medulla_f1.get(label, 0.0)
        d = drishti_f1.get(label, 0.0)
        if m > d:
            medulla_better.append(label)
        elif d > m:
            drishti_better.append(label)

    print(f"\nLabels where Medulla outperforms Drishti: {', '.join(medulla_better) if medulla_better else 'none'}")
    print(f"Labels where Drishti outperforms Medulla: {', '.join(drishti_better) if drishti_better else 'none'}")


if __name__ == "__main__":
    main()
