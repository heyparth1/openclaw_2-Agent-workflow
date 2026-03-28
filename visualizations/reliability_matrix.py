"""Reliability heatmap: model x tier matrix colored by success rate %."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def generate_reliability_matrix(
    timings_path: str = "results/raw_timings.jsonl",
    output_path: str = "results/charts/reliability_matrix.png",
) -> None:
    """Generate heatmap of structural validity + semantic accuracy."""
    runs = []
    with open(timings_path) as f:
        for line in f:
            runs.append(json.loads(line))

    if not runs:
        print("No data found.")
        return

    # Group by (model, tier)
    groups: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"total": 0, "struct_valid": 0, "semantic_acc": 0, "semantic_total": 0}
    )
    for run in runs:
        model_short = run["model"].split("/")[-1][:20]
        tier = run["tier"]
        key = (model_short, tier)
        groups[key]["total"] += 1
        if run["structured_output_valid"]:
            groups[key]["struct_valid"] += 1
            groups[key]["semantic_total"] += 1
            if run.get("semantic_accuracy"):
                groups[key]["semantic_acc"] += 1

    models = sorted(set(k[0] for k in groups))
    tiers = ["raw", "constrained", "constrained_retry"]

    # Build matrices
    struct_matrix = np.zeros((len(models), len(tiers)))
    semantic_matrix = np.zeros((len(models), len(tiers)))
    annot_struct = np.empty((len(models), len(tiers)), dtype=object)
    annot_semantic = np.empty((len(models), len(tiers)), dtype=object)

    for i, model in enumerate(models):
        for j, tier in enumerate(tiers):
            g = groups[(model, tier)]
            if g["total"] > 0:
                rate = g["struct_valid"] / g["total"] * 100
                struct_matrix[i, j] = rate
                annot_struct[i, j] = f"{rate:.0f}%\n({g['struct_valid']}/{g['total']})"
            else:
                annot_struct[i, j] = "N/A"

            if g["semantic_total"] > 0:
                rate = g["semantic_acc"] / g["semantic_total"] * 100
                semantic_matrix[i, j] = rate
                annot_semantic[i, j] = f"{rate:.0f}%\n({g['semantic_acc']}/{g['semantic_total']})"
            else:
                annot_semantic[i, j] = "N/A"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(4, len(models) * 1.5)))

    sns.heatmap(
        struct_matrix,
        annot=annot_struct,
        fmt="",
        xticklabels=tiers,
        yticklabels=models,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        ax=ax1,
        cbar_kws={"label": "Success %"},
    )
    ax1.set_title("Structural Validity Rate")

    sns.heatmap(
        semantic_matrix,
        annot=annot_semantic,
        fmt="",
        xticklabels=tiers,
        yticklabels=models,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        ax=ax2,
        cbar_kws={"label": "Accuracy %"},
    )
    ax2.set_title("Semantic Accuracy Rate")

    plt.suptitle("Structured Output Reliability: Structural Validity vs Semantic Accuracy", y=1.02)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    generate_reliability_matrix()
