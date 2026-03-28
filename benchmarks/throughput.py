"""Concurrent throughput test: measure pipelines/second at varying concurrency.

vLLM with continuous batching on A100 should scale well up to a point —
finding where it saturates is valuable production insight.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.config import PRIMARY_MODEL, TEST_QUERIES, BorrowerQuery
from src.llm_client import create_client
from src.pipeline import run_pipeline

console = Console()

CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]


async def _run_single(model: str, query: BorrowerQuery, run_id: int) -> dict:
    """Run a single pipeline (in thread pool since openai client is sync)."""
    loop = asyncio.get_event_loop()
    client = create_client()
    result = await loop.run_in_executor(
        None,
        lambda: run_pipeline(
            client=client,
            model=model,
            query=query,
            tier="constrained",
            run_id=run_id,
        ),
    )
    return {
        "run_id": run_id,
        "e2e_ms": result.total_e2e_ms,
        "valid": result.structured_output_valid,
    }


async def throughput_test(
    model: str | None = None,
    concurrency_levels: list[int] | None = None,
    output_dir: str = "results",
) -> list[dict]:
    """Measure throughput at various concurrency levels.

    Returns list of {concurrency, total_time_s, throughput_pipelines_per_sec, avg_latency_ms}.
    """
    model = model or PRIMARY_MODEL
    levels = concurrency_levels or CONCURRENCY_LEVELS
    queries = list(TEST_QUERIES)
    results = []

    for n in levels:
        console.print(f"\n[cyan]Concurrency level: {n}[/cyan]")

        # Pick n random queries
        selected = [random.choice(queries) for _ in range(n)]

        start = time.perf_counter()
        tasks = [
            _run_single(model, q, i)
            for i, q in enumerate(selected)
        ]
        run_results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        throughput = n / elapsed
        avg_latency = sum(r["e2e_ms"] for r in run_results) / n
        valid_count = sum(1 for r in run_results if r["valid"])

        entry = {
            "concurrency": n,
            "total_time_s": round(elapsed, 3),
            "throughput_pipelines_per_sec": round(throughput, 3),
            "avg_latency_ms": round(avg_latency, 1),
            "valid_count": valid_count,
            "total_count": n,
        }
        results.append(entry)
        console.print(
            f"  Time: {elapsed:.2f}s | Throughput: {throughput:.2f} pipe/s | "
            f"Avg latency: {avg_latency:.0f}ms | Valid: {valid_count}/{n}"
        )

    # Save results
    out_path = Path(output_dir) / "throughput_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)

    # Print table
    table = Table(title="Throughput Test Results")
    table.add_column("Concurrency", style="cyan")
    table.add_column("Total Time (s)", style="green")
    table.add_column("Throughput (pipe/s)", style="green")
    table.add_column("Avg Latency (ms)", style="yellow")
    table.add_column("Valid", style="magenta")

    for r in results:
        table.add_row(
            str(r["concurrency"]),
            f"{r['total_time_s']:.2f}",
            f"{r['throughput_pipelines_per_sec']:.2f}",
            f"{r['avg_latency_ms']:.0f}",
            f"{r['valid_count']}/{r['total_count']}",
        )
    console.print(table)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run throughput test")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    asyncio.run(throughput_test(model=args.model, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
