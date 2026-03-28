#!/usr/bin/env python3
"""Interactive single-run demo of the two-agent pipeline."""

from __future__ import annotations

import sys
sys.path.insert(0, ".")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from src.config import PRIMARY_MODEL, TEST_QUERIES
from src.llm_client import create_client
from src.pipeline import run_pipeline

console = Console()


def demo_single_run(query_index: int = 0, tier: str = "constrained") -> None:
    """Run a single pipeline and display results nicely."""
    query = TEST_QUERIES[query_index % len(TEST_QUERIES)]
    client = create_client()
    model = PRIMARY_MODEL

    console.print(Panel(
        f"[bold]Query:[/bold] {query.question}\n"
        f"[bold]Credit Score:[/bold] {query.credit_score or 'Not specified'}\n"
        f"[bold]Model:[/bold] {model}\n"
        f"[bold]Tier:[/bold] {tier}",
        title="Pipeline Demo",
        border_style="cyan",
    ))

    console.print("\n[yellow]Running pipeline...[/yellow]\n")

    result = run_pipeline(
        client=client,
        model=model,
        query=query,
        tier=tier,
        run_id=0,
    )

    # Agent 1 output
    console.print(Panel(
        result.raw_agent1_output,
        title="Agent 1: Borrower Advisor Response",
        border_style="blue",
    ))

    # Agent 2 output
    console.print(Panel(
        result.raw_agent2_output[:2000],
        title="Agent 2: Compliance Validator Output",
        border_style="green" if result.structured_output_valid else "red",
    ))

    # Timing table
    table = Table(title="Timing Breakdown")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Agent 1 TTFT", f"{result.agent1_timing.ttft_ms:.1f} ms")
    table.add_row("Agent 1 Decode", f"{result.agent1_timing.decode_ms:.1f} ms")
    table.add_row("Agent 1 Total", f"{result.agent1_timing.total_ms:.1f} ms")
    table.add_row("Agent 1 Tokens/sec", f"{result.agent1_timing.tokens_per_sec:.1f}")
    table.add_row("Inter-agent Overhead", f"{result.inter_agent_overhead_ms:.2f} ms")
    table.add_row("Agent 2 TTFT", f"{result.agent2_timing.ttft_ms:.1f} ms")
    table.add_row("Agent 2 Decode", f"{result.agent2_timing.decode_ms:.1f} ms")
    table.add_row("Agent 2 Total", f"{result.agent2_timing.total_ms:.1f} ms")
    table.add_row("Agent 2 Tokens/sec", f"{result.agent2_timing.tokens_per_sec:.1f}")
    table.add_row("", "")
    table.add_row("[bold]Total E2E[/bold]", f"[bold]{result.total_e2e_ms:.1f} ms[/bold]")

    console.print(table)

    # Validation result
    status = "[green]VALID" if result.structured_output_valid else "[red]INVALID"
    console.print(f"\nStructured Output: {status}")

    if result.semantic_accuracy is not None:
        sem = "[green]CORRECT" if result.semantic_accuracy else "[red]INCORRECT"
        console.print(f"Semantic Accuracy: {sem}")

    if result.failure_type:
        console.print(f"[red]Failure Type: {result.failure_type}[/red]")
        console.print(f"[red]Detail: {result.failure_detail}[/red]")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run a single pipeline demo")
    parser.add_argument("--query", type=int, default=0, help="Query index (0-9)")
    parser.add_argument("--tier", default="constrained", choices=["raw", "constrained", "constrained_retry"])
    args = parser.parse_args()

    demo_single_run(args.query, args.tier)


if __name__ == "__main__":
    main()
