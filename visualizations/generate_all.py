"""Generate all visualizations from benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rich.console import Console

console = Console()


def generate_cdf(
    timings_path: str = "results/raw_timings.jsonl",
    output_path: str = "results/charts/latency_cdf.png",
) -> None:
    """Generate CDF plot of E2E latency per tier."""
    runs = []
    with open(timings_path) as f:
        for line in f:
            runs.append(json.loads(line))

    if not runs:
        return

    tier_data: dict[str, list[float]] = {}
    for run in runs:
        key = f"{run['model'].split('/')[-1][:15]} / {run['tier']}"
        tier_data.setdefault(key, []).append(run["total_e2e_ms"])

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(tier_data), 2)))

    for (label, data), color in zip(sorted(tier_data.items()), colors):
        sorted_data = np.sort(data)
        cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        ax.plot(sorted_data, cdf, label=f"{label} (n={len(data)})", color=color, linewidth=2)

    ax.set_xlabel("End-to-End Latency (ms)")
    ax.set_ylabel("Cumulative Probability")
    ax.set_title("Latency CDF by Model and Tier")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="p50")
    ax.axhline(y=0.95, color="red", linestyle="--", alpha=0.5, label="p95")

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def generate_throughput_chart(
    throughput_path: str = "results/throughput_results.json",
    output_path: str = "results/charts/throughput_vs_concurrency.png",
) -> None:
    """Generate throughput vs concurrency plot."""
    path = Path(throughput_path)
    if not path.exists():
        print(f"Skipping throughput chart: {throughput_path} not found")
        return

    with open(throughput_path) as f:
        results = json.load(f)

    concurrency = [r["concurrency"] for r in results]
    throughput = [r["throughput_pipelines_per_sec"] for r in results]
    avg_latency = [r["avg_latency_ms"] for r in results]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    ax1.plot(concurrency, throughput, "b-o", linewidth=2, label="Throughput (pipe/s)")
    ax2.plot(concurrency, avg_latency, "r--s", linewidth=2, label="Avg Latency (ms)")

    ax1.set_xlabel("Concurrency Level")
    ax1.set_ylabel("Throughput (pipelines/sec)", color="blue")
    ax2.set_ylabel("Avg Latency (ms)", color="red")
    ax1.set_title("Throughput vs Concurrency")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    """Generate all charts."""
    console.print("[bold cyan]Generating all visualizations...[/bold cyan]\n")

    timings = "results/raw_timings.jsonl"
    failures = "results/failure_log.jsonl"

    if Path(timings).exists():
        from visualizations.latency_waterfall import generate_waterfall
        from visualizations.reliability_matrix import generate_reliability_matrix

        generate_waterfall(timings)
        generate_reliability_matrix(timings)
        generate_cdf(timings)
    else:
        console.print(f"[yellow]Skipping: {timings} not found[/yellow]")

    if Path(failures).exists():
        from visualizations.failure_distribution import generate_failure_distribution

        generate_failure_distribution(failures)
    else:
        console.print(f"[yellow]Skipping: {failures} not found[/yellow]")

    generate_throughput_chart()

    console.print("\n[bold green]All visualizations generated![/bold green]")


if __name__ == "__main__":
    main()
