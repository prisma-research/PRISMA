#!/bin/bash
# Evaluation Script
# Usage: ./scripts/solver/eval.sh
# Runs evaluation in background with nohup. Monitor with: tail -f logs/solver_eval.log
export OMP_NUM_THREADS=4
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

case "$#" in
    0) preset=solver/eval ;;
    1)
        case "$1" in
            -h|--help) exec python src/solver/run_eval.py --help ;;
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

echo "Starting evaluation in background..."
echo "Monitor evaluation with: tail -f logs/solver_eval.log"

nohup python -u src/solver/run_eval.py "$@" \
    > logs/solver_eval.log 2>&1 &
echo "Evaluation process started with PID: $!"

echo ""
echo "Evaluation logs: logs/solver_eval.log"
