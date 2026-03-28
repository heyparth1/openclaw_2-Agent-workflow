#!/usr/bin/env python3
"""End-to-end OpenClaw pipeline demo.

Demonstrates the full two-agent flow orchestrated through the OpenClaw framework:
  1. Loads openclaw.json config, workspace prompts, and routing rules
  2. Runs the borrower-advisor agent (Agent 1)
  3. Routes output to the compliance-validator agent (Agent 2)
  4. Validates structured output and scores semantic accuracy
  5. Measures end-to-end latency

Runs in mock mode by default (USE_MOCK=1) so no GPU/vLLM is required.
Set USE_MOCK=0 to use a live vLLM server.

Usage:
    python scripts/run_openclaw_demo.py                    # All queries, mock mode
    python scripts/run_openclaw_demo.py --query 0          # Single query
    python scripts/run_openclaw_demo.py --tier raw          # Specific tier
    USE_MOCK=0 python scripts/run_openclaw_demo.py          # Live vLLM mode
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, ".")

# Default to mock mode if not explicitly set
if "USE_MOCK" not in os.environ:
    os.environ["USE_MOCK"] = "1"

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from src.config import PRIMARY_MODEL, TEST_QUERIES
from src.llm_client import create_client
from src.openclaw_runtime import load_openclaw_config, OpenClawPipeline
from src.pipeline import run_pipeline

console = Console()


def show_openclaw_config() -> OpenClawPipeline:
    """Display the loaded OpenClaw configuration."""
    config = load_openclaw_config()
    pipeline = OpenClawPipeline(config)

    tree = Tree("[bold cyan]OpenClaw Configuration[/bold cyan]")

    # Agents
    agents_tree = tree.add("[bold]Agents[/bold]")
    for name, defn in config.agents.items():
        agent_node = agents_tree.add(f"[green]{name}[/green]")
        agent_node.add(f"Model: {defn.model_ref}")
        agent_node.add(f"Workspace: {defn.workspace_path}")
        if defn.workspace:
            prompt_preview = defn.workspace.system_prompt[:80].replace("\n", " ")
            agent_node.add(f"System prompt: {prompt_preview}...")

    # Routes
    routes_tree = tree.add("[bold]Agent-to-Agent Routes[/bold]")
    for route in config.routes:
        routes_tree.add(f"[yellow]{route.from_agent}[/yellow] -> [yellow]{route.to_agent}[/yellow]")

    # Skills
    skills_tree = tree.add("[bold]Skills[/bold]")
    for skill_name, skill in config.skills.items():
        skill_node = skills_tree.add(f"[magenta]{skill_name}[/magenta]")
        skill_node.add(f"{skill.description}")

    # Providers
    providers_tree = tree.add("[bold]Model Providers[/bold]")
    for pname, provider in config.providers.items():
        pnode = providers_tree.add(f"[blue]{pname}[/blue]")
        pnode.add(f"URL: {provider.base_url}")
        pnode.add(f"API: {provider.api}")

    console.print(tree)
    console.print()
    return pipeline


def run_single_query(query_index: int, tier: str, model: str) -> dict:
    """Run a single query through the OpenClaw pipeline."""
    query = TEST_QUERIES[query_index % len(TEST_QUERIES)]

    console.print(Panel(
        f"[bold]Query:[/bold] {query.question}\n"
        f"[bold]Credit Score:[/bold] {query.credit_score or 'Not specified'}\n"
        f"[bold]Expected Triggers:[/bold] {query.expected_rule_triggers or 'None'}\n"
        f"[bold]Model:[/bold] {model}\n"
        f"[bold]Tier:[/bold] {tier}\n"
        f"[bold]Mode:[/bold] {'Mock (no GPU)' if os.getenv('USE_MOCK', '0') in ('1', 'true') else 'Live vLLM'}",
        title=f"Pipeline Run — Query {query_index}",
        border_style="cyan",
    ))

    client = create_client()
    result = run_pipeline(
        client=client,
        model=model,
        query=query,
        tier=tier,
        run_id=query_index,
        use_openclaw=True,
    )

    # Agent 1 output
    console.print(Panel(
        result.raw_agent1_output[:1500],
        title="[bold blue]Agent 1: Borrower Advisor (via OpenClaw borrower-advisor workspace)[/bold blue]",
        border_style="blue",
    ))

    # Agent 2 output
    valid_color = "green" if result.structured_output_valid else "red"
    console.print(Panel(
        result.raw_agent2_output[:2000],
        title=f"[bold {valid_color}]Agent 2: Compliance Validator (via OpenClaw compliance-validator workspace)[/bold {valid_color}]",
        border_style=valid_color,
    ))

    # Timing table
    table = Table(title="Timing Breakdown (End-to-End Latency)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Agent 1 TTFT", f"{result.agent1_timing.ttft_ms:.1f} ms")
    table.add_row("Agent 1 Decode", f"{result.agent1_timing.decode_ms:.1f} ms")
    table.add_row("Agent 1 Total", f"{result.agent1_timing.total_ms:.1f} ms")
    table.add_row("Agent 1 Tokens/sec", f"{result.agent1_timing.tokens_per_sec:.1f}")
    table.add_row("Inter-agent Overhead", f"{result.inter_agent_overhead_ms:.3f} ms")
    table.add_row("Agent 2 TTFT", f"{result.agent2_timing.ttft_ms:.1f} ms")
    table.add_row("Agent 2 Decode", f"{result.agent2_timing.decode_ms:.1f} ms")
    table.add_row("Agent 2 Total", f"{result.agent2_timing.total_ms:.1f} ms")
    table.add_row("Agent 2 Tokens/sec", f"{result.agent2_timing.tokens_per_sec:.1f}")
    table.add_row("", "")
    table.add_row("[bold]Total E2E Latency[/bold]", f"[bold]{result.total_e2e_ms:.1f} ms[/bold]")
    console.print(table)

    # Validation status
    status = "[green]VALID[/green]" if result.structured_output_valid else "[red]INVALID[/red]"
    console.print(f"\nStructured Output: {status}")

    if result.semantic_accuracy is not None:
        sem = "[green]CORRECT[/green]" if result.semantic_accuracy else "[red]INCORRECT[/red]"
        console.print(f"Semantic Accuracy: {sem}")

    if result.failure_type:
        console.print(f"[red]Failure: {result.failure_type} — {result.failure_detail}[/red]")

    # Per-rule breakdown
    if result.validation_result:
        rule_table = Table(title="Per-Rule Verdicts")
        rule_table.add_column("Rule", style="cyan")
        rule_table.add_column("Verdict", style="bold")
        rule_table.add_column("Explanation")
        for rule in result.validation_result.get("rules", []):
            v = rule["verdict"]
            color = "green" if v == "pass" else ("red" if v == "fail" else "yellow")
            rule_table.add_row(
                rule["rule_name"],
                f"[{color}]{v}[/{color}]",
                rule["explanation"][:80],
            )
        console.print(rule_table)

    console.print()
    return result.model_dump()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="OpenClaw two-agent pipeline demo")
    parser.add_argument("--query", type=int, default=None, help="Query index (0-9), or all if omitted")
    parser.add_argument("--tier", default="constrained", choices=["raw", "constrained", "constrained_retry"])
    parser.add_argument("--model", default=None, help="Model override")
    args = parser.parse_args()

    model = args.model or os.getenv("PRIMARY_MODEL", PRIMARY_MODEL)

    console.print(Panel(
        "[bold]Agent OS: OpenClaw — Two-Agent Mortgage Compliance Pipeline[/bold]\n\n"
        "This demo runs the full pipeline through the OpenClaw framework:\n"
        "  1. Loads agent configs from [cyan]openclaw/openclaw.json[/cyan]\n"
        "  2. Reads workspace prompts from [cyan]openclaw/workspaces/[/cyan]\n"
        "  3. Validates agent-to-agent routing rules\n"
        "  4. Executes borrower-advisor -> compliance-validator flow\n"
        "  5. Measures end-to-end latency for the full two-agent turn",
        title="OpenClaw Demo",
        border_style="bold green",
    ))
    console.print()

    # Show OpenClaw configuration
    show_openclaw_config()

    # Run queries
    all_results = []
    if args.query is not None:
        result = run_single_query(args.query, args.tier, model)
        all_results.append(result)
    else:
        # Run all 10 standard queries
        for i in range(len(TEST_QUERIES)):
            result = run_single_query(i, args.tier, model)
            all_results.append(result)

    # Summary
    console.print(Panel(
        f"[bold]Completed {len(all_results)} pipeline runs[/bold]\n"
        f"Valid: {sum(1 for r in all_results if r['structured_output_valid'])}/{len(all_results)}\n"
        f"Semantically correct: {sum(1 for r in all_results if r.get('semantic_accuracy'))}/{len(all_results)}\n"
        f"Avg E2E latency: {sum(r['total_e2e_ms'] for r in all_results) / len(all_results):.1f} ms",
        title="Summary",
        border_style="bold cyan",
    ))


if __name__ == "__main__":
    main()
