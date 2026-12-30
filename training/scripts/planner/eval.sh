#!/bin/bash
# Planner Evaluation Script with Local Judge
# Uses GPU 0,1 for planner inference, GPU 2,3 for judge server
#
# Usage:
#   ./scripts/planner/eval.sh                    # Default evaluation
#   ./scripts/planner/eval.sh --config planner/eval_base   # Use specific config
#
# Runs evaluation in background with nohup. Monitor with: tail -f logs/planner_eval.log

export OMP_NUM_THREADS=4
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

case "$#" in
    0) preset=planner/eval ;;
    1)
        case "$1" in
            -h|--help) exec python src/planner/run_eval.py --help ;;
            --config=*) preset="${1#*=}" ;;
            *) echo "Usage: $0 [--config PRESET]" >&2; exit 2 ;;
        esac ;;
    2) [[ $1 == --config ]] || { echo "Expected --config PRESET" >&2; exit 2; }
       preset=$2 ;;
    *) echo "Usage: $0 [--config PRESET]" >&2; exit 2 ;;
esac
CONFIG_FILE="$PROJECT_ROOT/cfg/$preset.yaml"
if [[ ! -s $CONFIG_FILE ]]; then
    echo "Unknown preset: $preset" >&2
    exit 2
fi

mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Disable ModelScope connection attempts (force HuggingFace/local only)
export USE_HF=1
export HF_HUB_OFFLINE=1

# Read judge_model from config
if grep -Eq '^use_judge:[[:space:]]*false([[:space:]]|$)' "$CONFIG_FILE"; then
    exec python -u src/planner/run_eval.py --config "$preset"
fi
JUDGE_MODEL=$(grep "^judge_model:" "$CONFIG_FILE" | cut -d':' -f2 | tr -d ' ')
if [ -z "$JUDGE_MODEL" ]; then
    echo "ERROR: judge_model not found in $CONFIG_FILE"
    exit 1
fi
echo "Judge model from config: $JUDGE_MODEL"

# Check if judge server is running, start if not
if curl -fsS --max-time 5 http://localhost:8000/v1/models > /dev/null 2>&1; then
    echo "Local judge server already running at http://localhost:8000"
else
    echo "Starting local judge server ($JUDGE_MODEL) on GPU 2,3..."
    CUDA_VISIBLE_DEVICES=2,3 nohup swift deploy \
        --model "Qwen/${JUDGE_MODEL}" \
        --infer_backend vllm \
        --vllm_tensor_parallel_size 2 \
        --vllm_max_model_len 8192 \
        --port 8000 \
        > logs/judge_server.log 2>&1 &
    JUDGE_PID=$!
    echo "Judge server starting with PID: $JUDGE_PID"
    echo "Waiting for judge server to be ready..."

    # Wait up to 120 seconds for server to start
    for i in {1..60}; do
        if curl -fsS --max-time 5 http://localhost:8000/v1/models > /dev/null 2>&1; then
            echo "Judge server is ready!"
            break
        fi
        if [ $i -eq 60 ]; then
            echo "ERROR: Judge server failed to start within 120 seconds"
            echo "Check logs/judge_server.log for details"
            exit 1
        fi
        sleep 2
    done
fi

# Use GPU 0,1 for planner inference (GPU 2,3 reserved for local judge)
export CUDA_VISIBLE_DEVICES=0,1

# Local judge configuration
export USE_LOCAL_JUDGE=true
export LOCAL_JUDGE_URL=http://localhost:8000/v1

echo ""
echo "=========================================="
echo "Planner Evaluation with Local Judge"
echo "=========================================="
echo "Inference GPUs: 0,1"
echo "Judge Server: http://localhost:8000 ($JUDGE_MODEL on GPU 2,3)"
echo "=========================================="

echo ""
echo "Starting planner evaluation in background..."
echo "Monitor evaluation with: tail -f logs/planner_eval.log"
echo ""

nohup python -u src/planner/run_eval.py "$@" \
    > logs/planner_eval.log 2>&1 &
echo "Evaluation process started with PID: $!"

echo ""
echo "Evaluation logs: logs/planner_eval.log"
