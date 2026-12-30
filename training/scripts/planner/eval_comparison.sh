#!/bin/bash
# Planner Evaluation Script - Base and fine-tuned Planner comparison
#
# Evaluates both models on musique/planner_test.jsonl:
#   1. Base model: Qwen3-4B-Instruct-2507
#   2. Model directory from cfg/planner/eval_ckpt133.yaml
#
# Usage:
#   ./scripts/planner/eval_comparison.sh           # Run both evaluations
#   ./scripts/planner/eval_comparison.sh base      # Run base model only
#   ./scripts/planner/eval_comparison.sh ckpt133   # Run the comparison model only
#
# GPU Layout:
#   - GPU 0,1: Planner inference
#   - GPU 2,3: Judge server (Qwen3-30B-A3B-Instruct-2507)

set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMP_NUM_THREADS=4
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Disable ModelScope
export USE_HF=1
export HF_HUB_OFFLINE=1

mkdir -p logs

# Parse argument
MODE="${1:-both}"

# ========================================
# Start Judge Server (shared by both evals)
# ========================================
start_judge_server() {
    CONFIG_FILE="${PROJECT_ROOT}/cfg/planner/eval_base.yaml"
    JUDGE_MODEL=$(grep "^judge_model:" "$CONFIG_FILE" | cut -d':' -f2 | tr -d ' ')

    if curl -fsS --max-time 5 http://localhost:8000/v1/models > /dev/null 2>&1; then
        echo "Judge server already running at http://localhost:8000"
    else
        echo "Starting judge server ($JUDGE_MODEL) on GPU 2,3..."
        CUDA_VISIBLE_DEVICES=2,3 nohup swift deploy \
            --model "Qwen/${JUDGE_MODEL}" \
            --infer_backend vllm \
            --vllm_tensor_parallel_size 2 \
            --vllm_max_model_len 8192 \
            --port 8000 \
            > logs/judge_server.log 2>&1 &

        echo "Waiting for judge server..."
        for i in {1..60}; do
            if curl -fsS --max-time 5 http://localhost:8000/v1/models > /dev/null 2>&1; then
                echo "Judge server ready!"
                break
            fi
            if [ $i -eq 60 ]; then
                echo "ERROR: Judge server failed to start"
                exit 1
            fi
            sleep 2
        done
    fi
}

# ========================================
# Run Evaluation
# ========================================
run_eval() {
    local CONFIG_NAME="$1"
    local LOG_NAME="$2"

    echo ""
    echo "=========================================="
    echo "Running: ${CONFIG_NAME}"
    echo "Log: logs/${LOG_NAME}.log"
    echo "=========================================="

    export CUDA_VISIBLE_DEVICES=0,1
    export USE_LOCAL_JUDGE=true
    export LOCAL_JUDGE_URL=http://localhost:8000/v1

    python -u src/planner/run_eval.py --config "${CONFIG_NAME}" 2>&1 | tee "logs/${LOG_NAME}.log"

    echo ""
    echo "Completed: ${CONFIG_NAME}"
}

# ========================================
# Main
# ========================================
echo "=========================================="
echo "Planner Evaluation Comparison"
echo "Dataset: musique/planner_test.jsonl"
echo "Mode: ${MODE}"
echo "=========================================="

case "$MODE" in
    base|ckpt133|both) ;;
    *) echo "Usage: $0 [base|ckpt133|both]" >&2; exit 2 ;;
esac
start_judge_server

case "$MODE" in
    base)
        run_eval "planner/eval_base" "planner_eval_base"
        ;;
    ckpt133)
        run_eval "planner/eval_ckpt133" "planner_eval_ckpt133"
        ;;
    both)
        run_eval "planner/eval_base" "planner_eval_base"
        run_eval "planner/eval_ckpt133" "planner_eval_ckpt133"
        ;;
esac

echo ""
echo "=========================================="
echo "All evaluations complete!"
echo "=========================================="
echo "Results:"
echo "  - Base model: logs/planner_eval_base.log"
echo "  - Fine-tuned: logs/planner_eval_ckpt133.log"
