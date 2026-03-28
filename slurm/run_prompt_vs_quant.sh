#!/bin/bash
#SBATCH --job-name=openclaw_pq
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/openclaw_pq_%j.out
#SBATCH --error=logs/openclaw_pq_%j.err

module load cuda/12.8
module load gcc/11.2
source /home/apps/MLDL/DL-CondaPy3/etc/profile.d/conda.sh
conda activate lwlm_fix

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export FLASHINFER_DISABLE_VERSION_CHECK=1

# gcc wrapper
CONDA_SYSROOT="${CONDA_PREFIX}/x86_64-conda-linux-gnu/sysroot"
if [ -f "${CONDA_SYSROOT}/usr/include/stdlib.h" ]; then
    GCC_WRAPPER="/tmp/gcc_wrapper_$$"
    echo '#!/bin/bash' > "${GCC_WRAPPER}"
    echo "exec /home/apps/gcc/11.2/bin/gcc --sysroot=${CONDA_SYSROOT} \"\$@\"" >> "${GCC_WRAPPER}"
    chmod +x "${GCC_WRAPPER}"
    export CC="${GCC_WRAPPER}"
fi

PROJECT_DIR="/scratch/${USER}/phase2/agent-os-openclaw"
MODEL_AWQ="/scratch/${USER}/qwen25_7b_awq"
VLLM_PORT=8100

cd ${PROJECT_DIR}
mkdir -p logs

export VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1"
export VLLM_API_KEY="EMPTY"
export PRIMARY_MODEL="${MODEL_AWQ}"

echo "========================================"
echo "PROMPT vs QUANTIZATION INTERACTION TEST"
echo "Started at: $(date)"
echo "Node: $(hostname)"
echo "========================================"

# Start vLLM
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_AWQ}" \
    --port "${VLLM_PORT}" \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096 \
    --max-num-seqs 1 \
    --dtype auto \
    --quantization awq \
    --enforce-eager \
    --host 0.0.0.0 &
VLLM_PID=$!

for i in $(seq 1 300); do
    if curl -sf -H "Authorization: Bearer ${VLLM_API_KEY}" "http://localhost:${VLLM_PORT}/v1/models" > /dev/null 2>&1; then
        echo "[$(date)] vLLM ready after ${i}s"
        break
    fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM died"
        exit 1
    fi
    sleep 1
done

# Run prompt variant comparison on AWQ raw tier
python -c "
import json, sys
sys.path.insert(0, '.')
from src.llm_client import create_client
from src.pipeline import run_pipeline
from src.config import TEST_QUERIES

client = create_client()
model = '${MODEL_AWQ}'

print()
print('PROMPT VARIANT vs AWQ Q4 (raw tier, 10 runs each)')
print('=' * 55)
for prompt in ['minimal', 'detailed', 'cot']:
    valid = 0
    semantic = 0
    for i in range(10):
        q = TEST_QUERIES[i % len(TEST_QUERIES)]
        r = run_pipeline(client, model, q, 'raw', i, prompt)
        if r.structured_output_valid:
            valid += 1
        if r.semantic_accuracy:
            semantic += 1
    print(f'  {prompt:10s}: structural={valid}/10  semantic={semantic}/10')
print()

print('PROMPT VARIANT vs AWQ Q4 (constrained tier, 10 runs each)')
print('=' * 55)
for prompt in ['minimal', 'detailed', 'cot']:
    valid = 0
    semantic = 0
    for i in range(10):
        q = TEST_QUERIES[i % len(TEST_QUERIES)]
        r = run_pipeline(client, model, q, 'constrained', i, prompt)
        if r.structured_output_valid:
            valid += 1
        if r.semantic_accuracy:
            semantic += 1
    print(f'  {prompt:10s}: structural={valid}/10  semantic={semantic}/10')
print()
print('Done!')
"

# Cleanup
kill $VLLM_PID 2>/dev/null
wait $VLLM_PID 2>/dev/null

echo ""
echo "========================================"
echo "COMPLETE at: $(date)"
echo "========================================"
