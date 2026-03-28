#!/bin/bash
#SBATCH --job-name=openclaw_q4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/openclaw_q4_%j.out
#SBATCH --error=logs/openclaw_q4_%j.err

# ========================================
# Quantized Model Benchmark (AWQ Q4)
# Compares bf16 vs AWQ-Q4 on structured output reliability
# ========================================

module load cuda/12.8
module load gcc/11.2
source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate lwlm_fix

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export FLASHINFER_DISABLE_VERSION_CHECK=1

# gcc wrapper for Triton JIT (stdlib.h fix)
CONDA_SYSROOT="${CONDA_PREFIX}/x86_64-conda-linux-gnu/sysroot"
if [ -f "${CONDA_SYSROOT}/usr/include/stdlib.h" ]; then
    GCC_WRAPPER="/tmp/gcc_wrapper_$$"
    cat > "${GCC_WRAPPER}" << WRAPPER_EOF
#!/bin/bash
exec /home/apps/gcc/11.2/bin/gcc --sysroot=${CONDA_SYSROOT} "\$@"
WRAPPER_EOF
    chmod +x "${GCC_WRAPPER}"
    export CC="${GCC_WRAPPER}"

    GXX_WRAPPER="/tmp/gxx_wrapper_$$"
    cat > "${GXX_WRAPPER}" << WRAPPER_EOF
#!/bin/bash
exec /home/apps/gcc/11.2/bin/g++ --sysroot=${CONDA_SYSROOT} "\$@"
WRAPPER_EOF
    chmod +x "${GXX_WRAPPER}"
    export CXX="${GXX_WRAPPER}"
    echo "GCC wrapper ready with sysroot: ${CONDA_SYSROOT}"
fi

# ========================================
# Paths
# ========================================
PROJECT_DIR="/scratch/${USER}/phase2/agent-os-openclaw"
MODEL_BF16="/scratch/${USER}/qwen25_7b"
MODEL_AWQ="/scratch/${USER}/qwen25_7b_awq"
RESULTS_DIR="/scratch/${USER}/phase2/openclaw_results"
VLLM_PORT=8100
BENCH_RUNS=60

cd ${PROJECT_DIR}
mkdir -p logs
mkdir -p ${RESULTS_DIR}/quantized

export VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1"
export VLLM_API_KEY="EMPTY"

echo "========================================"
echo "QUANTIZED MODEL BENCHMARK"
echo "Started at: $(date)"
echo "========================================"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo ""

# ========================================
# Step 1: Download AWQ model if not present
# ========================================
if [ ! -d "${MODEL_AWQ}" ]; then
    echo "[$(date)] Downloading Qwen2.5-7B-Instruct-AWQ..."
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct-AWQ \
        --local-dir "${MODEL_AWQ}" \
        --local-dir-use-symlinks False
    echo "[$(date)] Download complete."
else
    echo "AWQ model found at: ${MODEL_AWQ}"
fi
echo ""

# ========================================
# Step 2: Start vLLM with AWQ model
# ========================================
echo "[$(date)] Starting vLLM with AWQ model..."
# Use low GPU memory utilization — AWQ model is ~4.4GB, fits in limited free VRAM.
# If running on a shared node, this avoids the "not enough free memory" error.
# On a dedicated node, 0.90 would be fine.
GPU_MEM_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
GPU_MEM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GPU_UTIL=$(python3 -c "print(min(0.90, max(0.07, (${GPU_MEM_FREE} - 2000) / ${GPU_MEM_TOTAL})))")
echo "GPU free: ${GPU_MEM_FREE} MiB / ${GPU_MEM_TOTAL} MiB -> utilization: ${GPU_UTIL}"

python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_AWQ}" \
    --port "${VLLM_PORT}" \
    --gpu-memory-utilization ${GPU_UTIL} \
    --max-model-len 4096 \
    --max-num-seqs 1 \
    --dtype auto \
    --quantization awq \
    --enforce-eager \
    --host 0.0.0.0 &
VLLM_PID=$!

# Wait for ready
for i in $(seq 1 300); do
    if curl -sf -H "Authorization: Bearer ${VLLM_API_KEY}" "http://localhost:${VLLM_PORT}/v1/models" > /dev/null 2>&1; then
        echo "[$(date)] vLLM (AWQ) ready after ${i}s"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM died"
        exit 1
    fi
    sleep 1
done

# ========================================
# Step 3: Run benchmark on AWQ model
# ========================================
echo ""
echo "========================================"
echo "[$(date)] AWQ Benchmark (${BENCH_RUNS} runs x 3 tiers)"
echo "========================================"
export PRIMARY_MODEL="${MODEL_AWQ}"

python scripts/run_benchmarks.py \
    --model "${MODEL_AWQ}" \
    --runs ${BENCH_RUNS} \
    --prompt detailed \
    --output-dir "${RESULTS_DIR}/quantized"

BENCH_EXIT=$?
echo "AWQ benchmark exit code: $BENCH_EXIT"

# Stop vLLM
echo "[$(date)] Stopping vLLM..."
kill $VLLM_PID 2>/dev/null
wait $VLLM_PID 2>/dev/null
sleep 5

# ========================================
# Step 4: Generate comparative report
# ========================================
echo ""
echo "========================================"
echo "[$(date)] Generating reports..."
echo "========================================"

# Generate AWQ-specific report
cd ${PROJECT_DIR}
ln -sfn ${RESULTS_DIR}/quantized/raw_timings.jsonl results/raw_timings_awq.jsonl 2>/dev/null

# Rescore semantic accuracy
python scripts/rescore_semantic.py ${RESULTS_DIR}/quantized/raw_timings.jsonl

# Print comparison
echo ""
echo "========================================"
echo "COMPARISON: bf16 vs AWQ-Q4"
echo "========================================"
echo ""
echo "--- bf16 (from previous run) ---"
python -c "
import json
with open('${RESULTS_DIR}/raw_timings.jsonl') as f:
    runs = [json.loads(l) for l in f if l.strip()]
by_tier = {}
for r in runs:
    t = r['tier']
    by_tier.setdefault(t, {'valid': 0, 'semantic': 0, 'total': 0})
    by_tier[t]['total'] += 1
    if r['structured_output_valid']: by_tier[t]['valid'] += 1
    if r.get('semantic_accuracy'): by_tier[t]['semantic'] += 1
for t, s in sorted(by_tier.items()):
    print(f'  {t:25s} structural={s[\"valid\"]}/{s[\"total\"]} semantic={s[\"semantic\"]}/{s[\"total\"]}')
"
echo ""
echo "--- AWQ Q4 ---"
python -c "
import json
with open('${RESULTS_DIR}/quantized/raw_timings.jsonl') as f:
    runs = [json.loads(l) for l in f if l.strip()]
by_tier = {}
for r in runs:
    t = r['tier']
    by_tier.setdefault(t, {'valid': 0, 'semantic': 0, 'total': 0})
    by_tier[t]['total'] += 1
    if r['structured_output_valid']: by_tier[t]['valid'] += 1
    if r.get('semantic_accuracy'): by_tier[t]['semantic'] += 1
for t, s in sorted(by_tier.items()):
    print(f'  {t:25s} structural={s[\"valid\"]}/{s[\"total\"]} semantic={s[\"semantic\"]}/{s[\"total\"]}')
"

echo ""
echo "========================================"
echo "QUANTIZED BENCHMARK COMPLETE at: $(date)"
echo "Results: ${RESULTS_DIR}/quantized/"
ls -lh ${RESULTS_DIR}/quantized/
echo "========================================"
