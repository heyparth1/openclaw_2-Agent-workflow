"""Main benchmark runner: warm-up, N runs across tiers and models, save JSONL results."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.config import (
    DEFAULT_BENCHMARK_RUNS,
    TEST_QUERIES,
    ADVERSARIAL_QUERIES,
    WARMUP_RUNS,
    BorrowerQuery,
)
from src.llm_client import create_client
from src.pipeline import run_pipeline

console = Console()

TIERS: list[Literal["raw", "constrained", "constrained_retry"]] = [
    "raw",
    "constrained",
    "constrained_retry",
]


def warmup(model: str, n: int = WARMUP_RUNS) -> None:
    """Run N warm-up requests (discarded) to eliminate cold-start effects."""
    client = create_client()
    console.print(f"[yellow]Warming up {model} with {n} requests...[/yellow]")
    for i in range(n):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": f"Hello, warm-up request {i}"}],
                max_tokens=32,
            )
            _ = resp.choices[0].message.content
        except Exception as e:
            console.print(f"[red]Warm-up request {i} failed: {e}[/red]")
    console.print("[green]Warm-up complete.[/green]")


def run_benchmark(
    model: str,
    n_runs: int = DEFAULT_BENCHMARK_RUNS,
    tiers: list[str] | None = None,
    prompt_variant: str = "detailed",
    include_adversarial: bool = True,
    output_dir: str = "results",
) -> Path:
    """Run the full benchmark suite.

    Args:
        model: Model identifier as served by vLLM
        n_runs: Number of runs per tier
        tiers: Which tiers to benchmark (default: all three)
        prompt_variant: Which prompt to use (minimal, detailed, cot)
        include_adversarial: Whether to include adversarial queries
        output_dir: Directory for output files

    Returns:
        Path to the raw_timings.jsonl file
    """
    if tiers is None:
        tiers = list(TIERS)

    client = create_client()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timings_file = out_path / "raw_timings.jsonl"
    failure_file = out_path / "failure_log.jsonl"

    # Build query pool
    queries: list[BorrowerQuery] = list(TEST_QUERIES)
    if include_adversarial:
        queries.extend(ADVERSARIAL_QUERIES)

    # Warm up
    warmup(model)

    run_id = 0
    total_runs = n_runs * len(tiers)

    console.print(
        f"\n[bold cyan]Benchmark: {model}[/bold cyan]\n"
        f"  Runs per tier: {n_runs}\n"
        f"  Tiers: {tiers}\n"
        f"  Prompt: {prompt_variant}\n"
        f"  Total pipeline runs: {total_runs}\n"
    )

    with (
        timings_file.open("a") as tf,
        failure_file.open("a") as ff,
        Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress,
    ):
        for tier in tiers:
            task = progress.add_task(f"[cyan]{tier}[/cyan]", total=n_runs)

            for i in range(n_runs):
                query = queries[i % len(queries)]

                try:
                    result = run_pipeline(
                        client=client,
                        model=model,
                        query=query,
                        tier=tier,
                        run_id=run_id,
                        prompt_variant=prompt_variant,
                    )

                    # Write timing data
                    tf.write(result.model_dump_json() + "\n")
                    tf.flush()

                    # Write failures
                    if not result.structured_output_valid:
                        ff.write(result.model_dump_json() + "\n")
                        ff.flush()

                    run_id += 1

                except Exception as e:
                    console.print(f"[red]Run {run_id} failed: {e}[/red]")
                    run_id += 1

                progress.advance(task)

    console.print(f"\n[green]Benchmark complete. Results: {timings_file}[/green]")
    return timings_file


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the two-agent pipeline benchmark")
    parser.add_argument("--model", default=None, help="Model identifier")
    parser.add_argument("--runs", type=int, default=DEFAULT_BENCHMARK_RUNS)
    parser.add_argument("--tiers", nargs="+", default=None)
    parser.add_argument("--prompt", default="detailed", choices=["minimal", "detailed", "cot"])
    parser.add_argument("--no-adversarial", action="store_true")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    from src.config import PRIMARY_MODEL

    model = args.model or PRIMARY_MODEL
    run_benchmark(
        model=model,
        n_runs=args.runs,
        tiers=args.tiers,
        prompt_variant=args.prompt,
        include_adversarial=not args.no_adversarial,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
