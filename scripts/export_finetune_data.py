#!/usr/bin/env python3
"""Export failed validation runs as fine-tuning training examples."""

import sys
sys.path.insert(0, ".")

from pathlib import Path
from rich.console import Console
from src.finetune_export import export_finetune_data

console = Console()


def main():
    failure_log = "results/failure_log.jsonl"
    output = "results/finetune_data.jsonl"

    if not Path(failure_log).exists():
        console.print(f"[red]No failure log at {failure_log}[/red]")
        return

    count = export_finetune_data(failure_log, output)
    console.print(f"[green]Exported {count} fine-tuning examples to {output}[/green]")


if __name__ == "__main__":
    main()
