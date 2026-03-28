#!/bin/bash
#SBATCH --job-name=openclaw_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=logs/openclaw_all_%j.out
#SBATCH --error=logs/openclaw_all_%j.err

module load cuda/12.8
module load gcc/11.2
source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate lwlm_fix

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

# Fix 1: flashinfer version mismatch
export FLASHINFER_DISABLE_VERSION_CHECK=1

# Fix 2: Compute nodes have NO glibc-headers (stdlib.h missing).
# Solution: create a gcc wrapper that passes --sysroot to the conda sysroot.
# CPATH alone doesn't work because Triton passes explicit -I flags and gcc
# ignores CPATH when -I is present. --sysroot forces the system include path.
CONDA_SYSROOT="${CONDA_PREFIX}/x86_64-conda-linux-gnu/sysroot"
if [ -f "${CONDA_SYSROOT}/usr/include/stdlib.h" ]; then
    echo "Found stdlib.h in conda sysroot: ${CONDA_SYSROOT}/usr/include/"

    # Create a gcc wrapper that injects --sysroot
    GCC_WRAPPER="/tmp/gcc_wrapper_$$"
    cat > "${GCC_WRAPPER}" << 'WRAPPER_EOF'
#!/bin/bash
exec /home/apps/gcc/11.2/bin/gcc --sysroot=SYSROOT_PLACEHOLDER "$@"
WRAPPER_EOF
    sed -i "s|SYSROOT_PLACEHOLDER|${CONDA_SYSROOT}|g" "${GCC_WRAPPER}"
    chmod +x "${GCC_WRAPPER}"

    # Also create g++ wrapper
    GXX_WRAPPER="/tmp/gxx_wrapper_$$"
    cat > "${GXX_WRAPPER}" << 'WRAPPER_EOF'
#!/bin/bash
exec /home/apps/gcc/11.2/bin/g++ --sysroot=SYSROOT_PLACEHOLDER "$@"
WRAPPER_EOF
    sed -i "s|SYSROOT_PLACEHOLDER|${CONDA_SYSROOT}|g" "${GXX_WRAPPER}"
    chmod +x "${GXX_WRAPPER}"

    export CC="${GCC_WRAPPER}"
    export CXX="${GXX_WRAPPER}"

    # Verify it works
    echo '#include <stdlib.h>' > /tmp/test_stdlib_$$.c
    echo 'int main() { return 0; }' >> /tmp/test_stdlib_$$.c
    if ${CC} /tmp/test_stdlib_$$.c -o /tmp/test_stdlib_$$ 2>/dev/null; then
        echo "GCC wrapper verified: stdlib.h compiles OK"
        rm -f /tmp/test_stdlib_$$.c /tmp/test_stdlib_$$
    else
        echo "WARNING: GCC wrapper still can't find stdlib.h"
        echo "Falling back to CPATH approach..."
        export CC=/home/apps/gcc/11.2/bin/gcc
        export CXX=/home/apps/gcc/11.2/bin/g++
        export CPATH="${CONDA_SYSROOT}/usr/include:${CPATH:-}"
        export C_INCLUDE_PATH="${CONDA_SYSROOT}/usr/include:${C_INCLUDE_PATH:-}"
        rm -f /tmp/test_stdlib_$$.c
    fi
else
    echo ""
    echo "ERROR: stdlib.h not found. Run: conda install -c conda-forge sysroot_linux-64=2.17"
    echo ""
fi

echo "Using CC=${CC}"

# ========================================
# Paths — EDIT THESE TO MATCH YOUR SETUP
# ========================================
PROJECT_DIR="/scratch/${USER}/phase2/agent-os-openclaw"
MODEL_QWEN="/scratch/${USER}/qwen25_7b"
MODEL_LLAMA=""                                  # set to model path if you have Llama downloaded
RESULTS_DIR="/scratch/${USER}/phase2/openclaw_results"
VLLM_PORT=8100   # avoid 8000 — Jupyter Server occupies it on most cluster nodes
BENCH_RUNS=60
PROMPT_ABLATION_RUNS=30

cd ${PROJECT_DIR}
mkdir -p logs
mkdir -p ${RESULTS_DIR}
mkdir -p ${RESULTS_DIR}/charts
mkdir -p results/charts

export VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1"
export VLLM_API_KEY="EMPTY"

echo "========================================"
echo "AGENT OS: OpenClaw Full Pipeline"
echo "Started at: $(date)"
echo "========================================"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo ""
echo "Project:  ${PROJECT_DIR}"
echo "Qwen:     ${MODEL_QWEN}"
echo "Llama:    ${MODEL_LLAMA}"
echo "Results:  ${RESULTS_DIR}"
echo "Runs/tier: ${BENCH_RUNS}"
echo "========================================"

# Pre-flight: ensure port is free
if curl -s --connect-timeout 1 "http://localhost:${VLLM_PORT}/" > /dev/null 2>&1; then
    echo ""
    echo "WARNING: Port ${VLLM_PORT} is already in use (likely Jupyter)."
    echo "Attempting next port..."
    VLLM_PORT=$((VLLM_PORT + 1))
    export VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1"
    echo "Using port: ${VLLM_PORT}"
fi

# ========================================
# Helper: start vLLM, wait until healthy
# ========================================
start_vllm() {
    local MODEL_PATH=$1
    local EXTRA_ARGS="${2:-}"   # optional extra flags (e.g. "--enforce-eager")
    echo ""
    echo "[$(date)] Starting vLLM with ${MODEL_PATH} ${EXTRA_ARGS}..."

    python -m vllm.entrypoints.openai.api_server \
        --model "${MODEL_PATH}" \
        --port "${VLLM_PORT}" \
        --gpu-memory-utilization 0.90 \
        --max-model-len 8192 \
        --dtype auto \
        --host 0.0.0.0 \
        ${EXTRA_ARGS} &
    VLLM_PID=$!

    for i in $(seq 1 300); do
        # Use /v1/models endpoint — only vLLM serves this, not Jupyter
        if curl -sf -H "Authorization: Bearer ${VLLM_API_KEY}" "http://localhost:${VLLM_PORT}/v1/models" > /dev/null 2>&1; then
            echo "[$(date)] vLLM ready after ${i}s (PID: ${VLLM_PID})"
            return 0
        fi
        if ! kill -0 $VLLM_PID 2>/dev/null; then
            echo "[$(date)] ERROR: vLLM process died"
            return 1
        fi
        sleep 1
    done
    echo "[$(date)] ERROR: vLLM failed to start in 300s"
    kill $VLLM_PID 2>/dev/null
    return 1
}

# Try compiled mode first (faster), fall back to eager if it still fails
start_vllm_with_fallback() {
    local MODEL_PATH=$1

    echo ""
    echo "========================================"
    echo "[$(date)] Attempting vLLM (compiled mode, CC=${CC})..."
    echo "========================================"
    start_vllm "${MODEL_PATH}" ""
    if [ $? -eq 0 ]; then
        VLLM_MODE="compiled"
        return 0
    fi

    echo ""
    echo "========================================"
    echo "[$(date)] Compiled mode failed. Retrying with --enforce-eager..."
    echo "========================================"
    start_vllm "${MODEL_PATH}" "--enforce-eager"
    if [ $? -eq 0 ]; then
        VLLM_MODE="eager"
        return 0
    fi

    echo "[$(date)] FATAL: vLLM failed to start in both modes."
    return 1
}

stop_vllm() {
    echo "[$(date)] Stopping vLLM (PID: ${VLLM_PID})..."
    kill $VLLM_PID 2>/dev/null
    wait $VLLM_PID 2>/dev/null
    sleep 5
    echo "[$(date)] vLLM stopped."
}

# ========================================
# INSTALL DEPENDENCIES
# ========================================
echo ""
echo "========================================"
echo "INSTALLING DEPENDENCIES"
echo "========================================"
echo "Installing from: ${PROJECT_DIR}/pyproject.toml"
pip install -e "${PROJECT_DIR}[dev]" 2>&1 | tail -20

INSTALL_EXIT=$?
if [ $INSTALL_EXIT -ne 0 ]; then
    echo "pip install -e failed. Falling back to manual installs..."
    pip install openai pydantic rich numpy matplotlib seaborn 2>&1 | tail -10
fi
echo "Dependencies installed."

# Verify key imports
python -c "import openai, pydantic, rich; print('Core imports OK')"
python -c "from src.config import VLLM_BASE_URL; print(f'Config OK: {VLLM_BASE_URL}')"

# ========================================
# RUN UNIT TESTS (no GPU needed)
# ========================================
echo ""
echo "========================================"
echo "RUNNING UNIT TESTS"
echo "========================================"
python -m pytest tests/ -v --tb=short 2>&1

TEST_EXIT=$?
echo "Tests completed with exit code: $TEST_EXIT"
if [ $TEST_EXIT -ne 0 ]; then
    echo "WARNING: Some tests failed. Continuing anyway."
fi

# ==========================================================
# PHASE 1: QWEN BENCHMARK (Primary Model)
# ==========================================================
echo ""
echo "========================================"
echo "PHASE 1: Qwen2.5-7B Benchmark"
echo "========================================"

start_vllm_with_fallback "${MODEL_QWEN}"
VLLM_EXIT=$?
if [ $VLLM_EXIT -ne 0 ]; then
    echo "Failed to start vLLM for Qwen. Aborting."
    exit 1
fi
echo "vLLM mode: ${VLLM_MODE}"

export PRIMARY_MODEL="${MODEL_QWEN}"

# Phase 1a: Smoke test
echo ""
echo "[$(date)] Running smoke test..."
python scripts/run_pipeline_demo.py --tier constrained --query 0

SMOKE_EXIT=$?
echo "Smoke test exit code: $SMOKE_EXIT"
if [ $SMOKE_EXIT -ne 0 ]; then
    echo "Smoke test failed. Aborting."
    stop_vllm
    exit 1
fi

# Phase 1b: Full benchmark (60 runs × 3 tiers)
echo ""
echo "========================================"
echo "[$(date)] Qwen: Full benchmark (${BENCH_RUNS} runs × 3 tiers)"
echo "========================================"
python scripts/run_benchmarks.py \
    --model "${MODEL_QWEN}" \
    --runs ${BENCH_RUNS} \
    --prompt detailed \
    --output-dir "${RESULTS_DIR}"

BENCH_EXIT=$?
echo ""
echo "Qwen benchmark completed with exit code: $BENCH_EXIT"
echo "Completed at: $(date)"

if [ $BENCH_EXIT -ne 0 ]; then
    echo "Qwen benchmark failed!"
    stop_vllm
    exit 1
fi

# Phase 1c: Prompt ablation (30 runs × 3 prompts × 3 tiers)
echo ""
echo "========================================"
echo "[$(date)] Qwen: Prompt ablation (${PROMPT_ABLATION_RUNS} runs × 3 prompts)"
echo "========================================"
python -m benchmarks.prompt_ablation \
    --model "${MODEL_QWEN}" \
    --runs ${PROMPT_ABLATION_RUNS} \
    --output-dir "${RESULTS_DIR}"

ABLATION_EXIT=$?
echo "Prompt ablation exit code: $ABLATION_EXIT"

# Phase 1d: Throughput test
echo ""
echo "========================================"
echo "[$(date)] Qwen: Throughput test (concurrency 1,2,4,8,16)"
echo "========================================"
python -m benchmarks.throughput \
    --model "${MODEL_QWEN}" \
    --output-dir "${RESULTS_DIR}"

THROUGHPUT_EXIT=$?
echo "Throughput test exit code: $THROUGHPUT_EXIT"

stop_vllm

# ==========================================================
# PHASE 2: LLAMA BENCHMARK (Secondary Model)
# ==========================================================
if [ -n "${MODEL_LLAMA}" ] && [ -d "${MODEL_LLAMA}" ]; then
    echo ""
    echo "========================================"
    echo "PHASE 2: Llama-3.2-8B Benchmark"
    echo "========================================"

    start_vllm_with_fallback "${MODEL_LLAMA}"
    VLLM_EXIT=$?
    if [ $VLLM_EXIT -ne 0 ]; then
        echo "Failed to start vLLM for Llama. Skipping Phase 2."
    else
        export PRIMARY_MODEL="${MODEL_LLAMA}"

        echo ""
        echo "[$(date)] Llama: Full benchmark (${BENCH_RUNS} runs × 3 tiers)"
        python scripts/run_benchmarks.py \
            --model "${MODEL_LLAMA}" \
            --runs ${BENCH_RUNS} \
            --prompt detailed \
            --output-dir "${RESULTS_DIR}"

        LLAMA_EXIT=$?
        echo ""
        echo "Llama benchmark completed with exit code: $LLAMA_EXIT"
        echo "Completed at: $(date)"

        stop_vllm
    fi
else
    echo ""
    echo "========================================"
    echo "PHASE 2: SKIPPED (MODEL_LLAMA not set or not found)"
    echo "========================================"
fi

# ==========================================================
# PHASE 3: GENERATE REPORTS & VISUALIZATIONS
# ==========================================================
echo ""
echo "========================================"
echo "PHASE 3: Generating Reports & Charts"
echo "========================================"

# Symlink results so scripts find them
ln -sfn ${RESULTS_DIR}/raw_timings.jsonl results/raw_timings.jsonl 2>/dev/null
ln -sfn ${RESULTS_DIR}/failure_log.jsonl results/failure_log.jsonl 2>/dev/null
ln -sfn ${RESULTS_DIR}/throughput_results.json results/throughput_results.json 2>/dev/null

echo "[$(date)] Generating summary statistics..."
python scripts/generate_report.py

echo ""
echo "[$(date)] Generating charts..."
python -m visualizations.generate_all

echo ""
echo "[$(date)] Exporting fine-tuning data from failures..."
python scripts/export_finetune_data.py

# Copy charts back to results dir
cp results/charts/*.png ${RESULTS_DIR}/charts/ 2>/dev/null
cp results/summary_stats.json ${RESULTS_DIR}/ 2>/dev/null
cp results/finetune_data.jsonl ${RESULTS_DIR}/ 2>/dev/null

REPORT_EXIT=$?
echo "Report generation exit code: $REPORT_EXIT"

# ==========================================================
# SUMMARY
# ==========================================================
echo ""
echo "========================================"
echo "AGENT OS: PIPELINE COMPLETE"
echo "========================================"
echo ""
echo "Results directory: ${RESULTS_DIR}"
echo ""
ls -lh ${RESULTS_DIR}/
echo ""
echo "Charts:"
ls -lh ${RESULTS_DIR}/charts/ 2>/dev/null
echo ""
echo "Key files:"
echo "  raw_timings.jsonl    - All pipeline run data"
echo "  failure_log.jsonl    - Every structured output failure"
echo "  summary_stats.json   - p50/p95 with bootstrap CIs"
echo "  finetune_data.jsonl  - Training examples from failures"
echo "  charts/*.png         - All visualizations"
echo ""
echo "Next steps:"
echo "  1. Check summary_stats.json for p50/p95 numbers"
echo "  2. Check failure_log.jsonl for failure taxonomy"
echo "  3. Update README.md results tables with actual numbers"
echo "  4. Update docs/WHAT_BROKE.md with issues encountered"
echo "  5. Record Loom walkthrough (see docs/LOOM_SCRIPT.md)"
echo ""
echo "Finished at: $(date)"
echo "========================================"
