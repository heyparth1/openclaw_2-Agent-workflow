#!/usr/bin/env python3
"""Compile benchmark results into summary statistics and markdown tables."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np
from rich.console import Console
from rich.table import Table

from benchmarks.statistics import compute_percentile_with_ci, wilson_score_ci, compute_summary_stats

console = Console()


def load_runs(path: str = "results/raw_timings.jsonl") -> list[dict]:
    runs = []
    with open(path) as f:
        for line in f:
            runs.append(json.loads(line))
    return runs


def generate_summary(runs: list[dict]) -> dict:
    """Compute summary statistics grouped by (model, tier)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for run in runs:
        model_short = run["model"].split("/")[-1]
        key = (model_short, run["tier"])
        groups[key].append(run)

    summary = {}
    for (model, tier), group_runs in sorted(groups.items()):
        e2e = np.array([r["total_e2e_ms"] for r in group_runs])
        a1_ttft = np.array([r["agent1_timing"]["ttft_ms"] for r in group_runs])
        a2_ttft = np.array([r["agent2_timing"]["ttft_ms"] for r in group_runs])
        a1_tps = np.array([r["agent1_timing"]["tokens_per_sec"] for r in group_runs])
        a2_tps = np.array([r["agent2_timing"]["tokens_per_sec"] for r in group_runs])

        valid_count = sum(1 for r in group_runs if r["structured_output_valid"])
        semantic_valid = [r for r in group_runs if r.get("semantic_accuracy") is not None]
        semantic_count = sum(1 for r in semantic_valid if r["semantic_accuracy"])

        struct_rate, struct_lo, struct_hi = wilson_score_ci(valid_count, len(group_runs))
        if semantic_valid:
            sem_rate, sem_lo, sem_hi = wilson_score_ci(semantic_count, len(semantic_valid))
        else:
            sem_rate, sem_lo, sem_hi = 0.0, 0.0, 0.0

        key = f"{model}_{tier}"
        summary[key] = {
            "model": model,
            "tier": tier,
            "n": len(group_runs),
            "e2e_latency": compute_summary_stats(e2e, "e2e_ms"),
            "agent1_ttft": compute_summary_stats(a1_ttft, "a1_ttft"),
            "agent2_ttft": compute_summary_stats(a2_ttft, "a2_ttft"),
            "agent1_tps": compute_summary_stats(a1_tps, "a1_tps"),
            "agent2_tps": compute_summary_stats(a2_tps, "a2_tps"),
            "structural_validity": {
                "rate": struct_rate,
                "ci_lower": struct_lo,
                "ci_upper": struct_hi,
                "valid": valid_count,
                "total": len(group_runs),
            },
            "semantic_accuracy": {
                "rate": sem_rate,
                "ci_lower": sem_lo,
                "ci_upper": sem_hi,
                "valid": semantic_count,
                "total": len(semantic_valid),
            },
        }

    return summary


def print_tables(summary: dict) -> None:
    """Print rich tables to console."""
    # Latency table
    table = Table(title="End-to-End Latency (ms)")
    table.add_column("Model", style="cyan")
    table.add_column("Tier", style="yellow")
    table.add_column("n", style="dim")
    table.add_column("p50 [95% CI]", style="green")
    table.add_column("p95 [95% CI]", style="red")

    for key, s in sorted(summary.items()):
        e = s["e2e_latency"]
        p50 = e["p50"]
        p95 = e["p95"]
        table.add_row(
            s["model"],
            s["tier"],
            str(s["n"]),
            f"{p50['value']:.0f} [{p50['ci_lower']:.0f}, {p50['ci_upper']:.0f}]",
            f"{p95['value']:.0f} [{p95['ci_lower']:.0f}, {p95['ci_upper']:.0f}]",
        )
    console.print(table)

    # Reliability table
    table2 = Table(title="Structured Output Reliability")
    table2.add_column("Model", style="cyan")
    table2.add_column("Tier", style="yellow")
    table2.add_column("Structural Validity", style="green")
    table2.add_column("Semantic Accuracy", style="magenta")

    for key, s in sorted(summary.items()):
        sv = s["structural_validity"]
        sa = s["semantic_accuracy"]
        table2.add_row(
            s["model"],
            s["tier"],
            f"{sv['rate']*100:.0f}% [{sv['ci_lower']*100:.0f}-{sv['ci_upper']*100:.0f}%] ({sv['valid']}/{sv['total']})",
            f"{sa['rate']*100:.0f}% [{sa['ci_lower']*100:.0f}-{sa['ci_upper']*100:.0f}%] ({sa['valid']}/{sa['total']})",
        )
    console.print(table2)


def count_failures(path: str = "results/failure_log.jsonl") -> None:
    """Print failure distribution."""
    if not Path(path).exists():
        return

    failures: dict[str, int] = defaultdict(int)
    with open(path) as f:
        for line in f:
            entry = json.loads(line)
            ftype = entry.get("failure_type", "unknown")
            failures[ftype] += 1

    if not failures:
        console.print("[green]No failures recorded![/green]")
        return

    table = Table(title="Failure Distribution")
    table.add_column("Failure Type", style="red")
    table.add_column("Count", style="yellow")

    for ftype, count in sorted(failures.items(), key=lambda x: -x[1]):
        table.add_row(ftype, str(count))
    console.print(table)


def main():
    timings_path = "results/raw_timings.jsonl"
    if not Path(timings_path).exists():
        console.print(f"[red]No results found at {timings_path}[/red]")
        return

    runs = load_runs(timings_path)
    console.print(f"\n[bold]Loaded {len(runs)} pipeline runs[/bold]\n")

    summary = generate_summary(runs)

    # Save summary
    out_path = Path("results/summary_stats.json")
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    console.print(f"[dim]Summary saved to {out_path}[/dim]\n")

    print_tables(summary)
    count_failures()


if __name__ == "__main__":
    main()
