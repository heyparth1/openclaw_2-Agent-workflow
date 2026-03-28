.PHONY: bench bench-prompt bench-throughput report charts test clean

# ── Benchmarks ───────────────────────────────────────────────────────────────

bench:
	python scripts/run_benchmarks.py --runs 60 --prompt detailed

bench-prompt:
	python -m benchmarks.prompt_ablation --runs 30

bench-throughput:
	python -m benchmarks.throughput

bench-all: bench bench-prompt bench-throughput

# ── Results ──────────────────────────────────────────────────────────────────

report:
	python scripts/generate_report.py

charts:
	python -m visualizations.generate_all

rescore:
	python scripts/rescore_semantic.py

finetune:
	python scripts/export_finetune_data.py

# ── Tests ────────────────────────────────────────────────────────────────────

test:
	python -m pytest tests/ -v

# ── Clean ────────────────────────────────────────────────────────────────────

clean:
	rm -f results/raw_timings.jsonl results/failure_log.jsonl results/summary_stats.json
	rm -rf results/charts/*.png results/prompt_ablation/
	@echo "Results cleaned."
