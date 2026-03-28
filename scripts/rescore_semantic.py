#!/usr/bin/env python3
"""Re-score semantic accuracy on existing raw_timings.jsonl using updated ground truth logic.

This script reads raw_timings.jsonl, re-evaluates semantic accuracy with the
updated compatibility-based ground truth checker, and writes the corrected data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from src.schemas import ValidationResult
from src.ground_truth import score_semantic_accuracy

from rich.console import Console
from rich.table import Table
from collections import defaultdict

console = Console()


def rescore(input_path: str, output_path: str | None = None) -> None:
    if output_path is None:
        output_path = input_path  # overwrite in place

    runs = []
    with open(input_path) as f:
        for line in f:
            if line.strip():
                runs.append(json.loads(line))

    total = 0
    changed = 0
    per_rule_matches = defaultdict(lambda: {"match": 0, "mismatch": 0, "total": 0})

    for run in runs:
        vr_data = run.get("validation_result")
        if vr_data is None:
            continue

        total += 1
        old_accuracy = run.get("semantic_accuracy")

        try:
            vr = ValidationResult(**vr_data)
        except Exception:
            continue

        new_accuracy, mismatches = score_semantic_accuracy(
            vr, run["raw_agent1_output"], run.get("credit_score")
        )

        # Track per-rule accuracy
        from src.ground_truth import compute_ground_truth
        gt = compute_ground_truth(run["raw_agent1_output"], run.get("credit_score"))
        for rule_result in vr.rules:
            gt_verdict = gt.get(rule_result.rule_id)
            if gt_verdict is None:
                continue
            rule_key = rule_result.rule_id
            per_rule_matches[rule_key]["total"] += 1
            if rule_result.verdict.value == gt_verdict.value:
                per_rule_matches[rule_key]["match"] += 1
            else:
                per_rule_matches[rule_key]["mismatch"] += 1

        run["semantic_accuracy"] = new_accuracy

        if old_accuracy != new_accuracy:
            changed += 1

    # Write back
    with open(output_path, "w") as f:
        for run in runs:
            f.write(json.dumps(run) + "\n")

    # Print results
    new_true = sum(1 for r in runs if r.get("semantic_accuracy") is True)
    new_false = sum(1 for r in runs if r.get("semantic_accuracy") is False)

    console.print(f"\n[bold]Re-scored {total} runs[/bold]")
    console.print(f"  Changed: {changed}")
    console.print(f"  Semantic accuracy: {new_true}/{total} ({100*new_true/total:.1f}%)")
    console.print()

    # Per-rule table
    table = Table(title="Per-Rule Exact Match (model vs ground truth heuristic)")
    table.add_column("Rule", style="cyan")
    table.add_column("Exact Match", style="green")
    table.add_column("Disagree", style="red")
    table.add_column("Match Rate", style="yellow")

    for rule_id in sorted(per_rule_matches.keys()):
        stats = per_rule_matches[rule_id]
        rate = stats["match"] / stats["total"] * 100 if stats["total"] > 0 else 0
        table.add_row(
            rule_id,
            str(stats["match"]),
            str(stats["mismatch"]),
            f"{rate:.1f}%",
        )
    console.print(table)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/raw_timings.jsonl"
    rescore(path)
