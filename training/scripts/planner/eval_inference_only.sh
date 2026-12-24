#!/bin/bash
# Planner Inference-Only Evaluation
# Dataset: MuSiQue development questions
# No judge model - just raw inference output
#
# Usage: ./scripts/planner/eval_inference_only.sh

export OMP_NUM_THREADS=4
set -eo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"
if (( $# > 0 )); then
    case "$1" in
        -h|--help) echo "Usage: $0"; exit 0 ;;
        *) echo "Usage: $0" >&2; exit 2 ;;
    esac
fi

# Ensure logs directory exists
mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Disable ModelScope connection attempts (force HuggingFace/local only)
export USE_HF=1
export HF_HUB_OFFLINE=1

# Use single GPU for inference
export CUDA_VISIBLE_DEVICES=0

echo ""
echo "=========================================="
echo "Planner Inference-Only Evaluation"
echo "=========================================="
echo "Configuration: cfg/planner/eval_inference_only.yaml"
echo "Dataset: MuSiQue development questions"
echo "Inference GPU: 0"
echo "No judge model (inference only)"
echo "=========================================="

echo ""
echo "Starting inference in background..."
echo "Monitor progress with: tail -f logs/planner_inference_only.log"
echo ""

nohup python -u src/planner/run_eval.py --config planner/eval_inference_only \
    > logs/planner_inference_only.log 2>&1 &
echo "Inference process started with PID: $!"

echo ""
echo "Inference logs: logs/planner_inference_only.log"
echo ""
echo "Look for predictions.jsonl under data/output/."
