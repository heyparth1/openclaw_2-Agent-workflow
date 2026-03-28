"""Latency waterfall: stacked bar chart decomposing E2E latency per (model, tier)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate_waterfall(
    timings_path: str = "results/raw_timings.jsonl",
    output_path: str = "results/charts/latency_waterfall.png",
) -> None:
    """Generate stacked bar chart of latency components."""
    runs = []
    with open(timings_path) as f:
        for line in f:
            runs.append(json.loads(line))

    if not runs:
        print("No data found.")
        return

    # Group by (model_short, tier)
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        model_short = run["model"].split("/")[-1][:20]
        tier = run["tier"]
        key = f"{model_short}\n{tier}"
        groups[key]["a1_ttft"].append(run["agent1_timing"]["ttft_ms"])
        groups[key]["a1_decode"].append(run["agent1_timing"]["decode_ms"])
        groups[key]["overhead"].append(run["inter_agent_overhead_ms"])
        groups[key]["a2_ttft"].append(run["agent2_timing"]["ttft_ms"])
        groups[key]["a2_decode"].append(run["agent2_timing"]["decode_ms"])

    labels = list(groups.keys())
    components = ["a1_ttft", "a1_decode", "overhead", "a2_ttft", "a2_decode"]
    colors = ["#2196F3", "#64B5F6", "#FFC107", "#FF5722", "#FF8A65"]
    display_names = [
        "Agent 1 TTFT",
        "Agent 1 Decode",
        "Inter-agent Overhead",
        "Agent 2 TTFT",
        "Agent 2 Decode",
    ]

    # Compute medians
    medians = {
        label: {comp: np.median(groups[label][comp]) for comp in components}
        for label in labels
    }

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 2), 6))
    x = np.arange(len(labels))
    width = 0.6

    bottom = np.zeros(len(labels))
    for comp, color, name in zip(components, colors, display_names):
        values = [medians[label][comp] for label in labels]
        ax.bar(x, values, width, bottom=bottom, label=name, color=color, edgecolor="white")
        bottom += values

    ax.set_ylabel("Latency (ms) — Median")
    ax.set_title("End-to-End Latency Waterfall (p50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    generate_waterfall()
