#!/bin/bash
# SFT Training Script
# Usage: ./scripts/solver/sft.sh
# Runs training in background with nohup. Monitor with: tail -f logs/solver_sft_training.log

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

# Handle previews and invalid options before probing GPUs or starting jobs.
if (( $# > 0 )); then
    if (( $# != 1 )) || [[ $1 != --dry-run && $1 != --help && $1 != -h ]]; then
        echo "Usage: $0 [--dry-run | --help]" >&2
        exit 2
    fi
    exec python src/solver/run_sft.py "$1"
fi

mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Get number of available GPUs for distributed training
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    NUM_GPUS=${#devices[@]}
else
    NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
if [[ $NUM_GPUS -lt 1 ]]; then
    echo "No GPUs detected." >&2
    exit 1
fi
MASTER_PORT=${MASTER_PORT:-29500}

echo "Starting SFT training in background..."
echo "Monitor training with: tail -f logs/solver_sft_training.log"

if [ "$NUM_GPUS" -gt 1 ]; then
    echo "Detected ${NUM_GPUS} GPUs, launching distributed training with torchrun..."
    nohup torchrun --nproc_per_node=${NUM_GPUS} \
        --master_port=${MASTER_PORT} \
        src/solver/run_sft.py "$@" \
        > logs/solver_sft_training.log 2>&1 &
    echo "Training process started with PID: $!"
else
    echo "Single GPU detected, launching standard training..."
    nohup python src/solver/run_sft.py "$@" \
        > logs/solver_sft_training.log 2>&1 &
    echo "Training process started with PID: $!"
fi

echo ""
echo "Training logs: logs/solver_sft_training.log"
