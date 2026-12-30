#!/bin/bash
# Planner SFT Training Script
# Usage: ./scripts/planner/sft.sh
# Runs training in background with nohup. Monitor with: tail -f logs/planner_sft_training.log

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

# Handle previews and invalid options before probing GPUs or starting jobs.
if (( $# > 0 )); then
    if (( $# != 1 )) || [[ $1 != --dry-run && $1 != --help && $1 != -h ]]; then
        echo "Usage: $0 [--dry-run | --help]" >&2
        exit 2
    fi
    exec python src/planner/run_sft.py "$1"
fi

mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS=${#devices[@]}
MASTER_PORT=${MASTER_PORT:-29503}


echo "Starting Planner SFT training in background..."
echo "Monitor training with: tail -f logs/planner_sft_training.log"

nohup torchrun --nproc_per_node=${NUM_GPUS} \
        --master_port=${MASTER_PORT} \
        src/planner/run_sft.py "$@" \
        > logs/planner_sft_training.log 2>&1 &
echo "Training process started with PID: $!"

echo ""
echo "Training logs: logs/planner_sft_training.log"
