#!/bin/bash
# Optional ms-swift Inspector SFT
# Usage: ./scripts/inspector/sft_swift.sh
# Runs training in background with nohup. Monitor with: tail -f logs/inspector_sft_training.log

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

# Handle previews and invalid options before probing GPUs or starting jobs.
if (( $# > 0 )); then
    if (( $# != 1 )) || [[ $1 != --dry-run && $1 != --help && $1 != -h ]]; then
        echo "Usage: $0 [--dry-run | --help]" >&2
        exit 2
    fi
    exec python src/inspector/run_sft.py "$1"
fi

mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Disable ModelScope connection attempts (force HuggingFace/local only)
export USE_HF=1
export HF_HUB_OFFLINE=1

# Dynamically detect available GPUs
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    # No CUDA_VISIBLE_DEVICES set, use all available GPUs
    NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$NUM_GPUS" -eq 0 ]; then
        echo "ERROR: No GPUs detected!"
        exit 1
    fi
    GPU_LIST=$(seq -s ',' 0 $((NUM_GPUS-1)))
    export CUDA_VISIBLE_DEVICES=$GPU_LIST
else
    # CUDA_VISIBLE_DEVICES already set, count the GPUs in it
    NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
    GPU_LIST=$CUDA_VISIBLE_DEVICES
fi

MASTER_PORT=${MASTER_PORT:-29504}

echo ""
echo "=========================================="
echo "Inspector SFT Training (Cold Start)"
echo "=========================================="
echo "Detected ${NUM_GPUS} GPU(s): ${GPU_LIST}"
echo "=========================================="
echo ""
echo "Monitor training with: tail -f logs/inspector_sft_training.log"
echo ""

# Launch training
if [ "$NUM_GPUS" -gt 1 ]; then
    echo "Launching distributed training with ${NUM_GPUS} GPUs using torchrun..."
    nohup torchrun --nproc_per_node=${NUM_GPUS} \
        --master_port=${MASTER_PORT} \
        src/inspector/run_sft.py "$@" \
        > logs/inspector_sft_training.log 2>&1 &
else
    echo "Single GPU detected, launching standard training..."
    nohup python src/inspector/run_sft.py "$@" \
        > logs/inspector_sft_training.log 2>&1 &
fi
echo "Training process started with PID: $!"

echo ""
echo "Training logs: logs/inspector_sft_training.log"
