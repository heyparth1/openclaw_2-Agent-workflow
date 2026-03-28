"""Failure distribution: grouped bar chart of failure categories per model."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FAILURE_TYPES = [
    "json_syntax_error",
    "markdown_wrapping",
    "preamble_text",
    "trailing_text",
    "schema_violation",
    "wrong_rule_count",
    "hallucinated_field",
    "wrong_enum_value",
    "truncation",
    "empty_response",
    "semantic_error",
]

SHORT_NAMES = [
    "Syntax\nError",
    "Markdown\nWrap",
    "Preamble",
    "Trailing\nText",
    "Schema\nViolation",
    "Wrong\nCount",
    "Halluc.\nField",
    "Wrong\nEnum",
    "Truncation",
    "Empty",
    "Semantic\nError",
]


def generate_failure_distribution(
    failure_log_path: str = "results/failure_log.jsonl",
    output_path: str = "results/charts/failure_distribution.png",
) -> None:
    """Generate grouped bar chart of failure categories."""
    failures = []
    with open(failure_log_path) as f:
        for line in f:
            failures.append(json.loads(line))

    if not failures:
        print("No failures found.")
        return

    # Group by model
    model_failures: dict[str, Counter] = defaultdict(Counter)
    for entry in failures:
        model_short = entry["model"].split("/")[-1][:20]
        ftype = entry.get("failure_type", "unknown")
        model_failures[model_short][ftype] += 1

    models = sorted(model_failures.keys())
    x = np.arange(len(FAILURE_TYPES))
    width = 0.8 / max(len(models), 1)
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(models), 2)))

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, model in enumerate(models):
        counts = [model_failures[model].get(ft, 0) for ft in FAILURE_TYPES]
        offset = (i - len(models) / 2 + 0.5) * width
        ax.bar(x + offset, counts, width, label=model, color=colors[i], edgecolor="white")

    ax.set_ylabel("Count")
    ax.set_title("Failure Distribution by Category and Model")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_NAMES, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    generate_failure_distribution()
