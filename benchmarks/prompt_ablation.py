"""Prompt sensitivity ablation: test 3 prompt variants x tiers x models.

Shows whether prompt engineering or constrained decoding has more impact on reliability.
"""

from __future__ import annotations

from rich.console import Console

from src.config import PRIMARY_MODEL, DEFAULT_BENCHMARK_RUNS
from benchmarks.runner import run_benchmark

console = Console()

PROMPT_VARIANTS = ["minimal", "detailed", "cot"]


def run_prompt_ablation(
    model: str | None = None,
    n_runs: int = 30,  # Fewer runs per variant since we're testing 3x
    output_dir: str = "results",
) -> None:
    """Run benchmarks for each prompt variant."""
    model = model or PRIMARY_MODEL

    for variant in PROMPT_VARIANTS:
        console.print(f"\n[bold yellow]{'=' * 60}[/bold yellow]")
        console.print(f"[bold yellow]Prompt Variant: {variant}[/bold yellow]")
        console.print(f"[bold yellow]{'=' * 60}[/bold yellow]\n")

        variant_dir = f"{output_dir}/prompt_ablation/{variant}"
        run_benchmark(
            model=model,
            n_runs=n_runs,
            prompt_variant=variant,
            output_dir=variant_dir,
            include_adversarial=False,  # Standard queries only for fair comparison
        )

    console.print("\n[bold green]Prompt ablation complete![/bold green]")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run prompt ablation benchmark")
    parser.add_argument("--model", default=None)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    run_prompt_ablation(model=args.model, n_runs=args.runs, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
