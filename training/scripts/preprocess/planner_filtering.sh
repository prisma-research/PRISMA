#!/bin/bash
# Planner Question Filtering Script
# Uses GPU 0,1 for base model inference, GPU 2,3 for judge server
#
# Usage:
#   ./scripts/preprocess/planner_filtering.sh                    # Default config
#   ./scripts/preprocess/planner_filtering.sh --config custom    # Custom config
#
# Runs in background with nohup. Monitor with: tail -f logs/planner_filtering.log

export OMP_NUM_THREADS=4
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

# Ensure logs directory exists
mkdir -p logs

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
unset PYTORCH_CUDA_ALLOC_CONF

# Disable ModelScope connection attempts (force HuggingFace/local only)
export USE_HF=1
export HF_HUB_OFFLINE=1

# Read the same configuration as the Python process before starting any server.
config_name=planner/filtering
case "${1:-}" in
    -h|--help) exec python -m src.preprocess.dataset.planner_question_filtering --help ;;
    --config) config_name="${2:?Missing --config name}" ;;
    --config=*) config_name="${1#*=}" ;;
    "") ;;
    *) echo "Usage: $0 [--config planner/filtering]" >&2; exit 2 ;;
esac
JUDGE_MODEL=$(python - "$config_name" <<'PYTHON'
import sys
from pathlib import Path
import yaml

for extension in (".yaml", ".yml"):
    path = Path("cfg") / (sys.argv[1] + extension)
    if path.is_file():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        print(cfg["judge_model"])
        break
else:
    raise SystemExit(f"Missing configuration cfg/{sys.argv[1]}.yaml")
PYTHON
)
model_id="$JUDGE_MODEL"
[[ "$model_id" == */* ]] || model_id="Qwen/$model_id"
echo "Judge model from config: $JUDGE_MODEL"

# Check if judge server is running, start if not
if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
    echo "Local judge server already running at http://localhost:8000"
else
    echo "Starting local judge server ($JUDGE_MODEL) on GPU 2,3..."
    CUDA_VISIBLE_DEVICES=2,3 nohup swift deploy \
        --model "$model_id" \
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
        if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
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

# Use GPU 0,1 for base model inference (GPU 2,3 reserved for local judge)
export CUDA_VISIBLE_DEVICES=0,1

# Local judge configuration
export USE_LOCAL_JUDGE=true
export LOCAL_JUDGE_URL=http://localhost:8000/v1

echo ""
echo "=========================================="
echo "Planner Question Filtering"
echo "=========================================="
echo "Inference GPUs: 0,1"
echo "Judge Server: http://localhost:8000 ($JUDGE_MODEL on GPU 2,3)"
echo "=========================================="

echo ""
echo "Starting planner filtering in background..."
echo "Monitor with: tail -f logs/planner_filtering.log"
echo ""


nohup python -u -m src.preprocess.dataset.planner_question_filtering "$@" \
    > logs/planner_filtering.log 2>&1 &
echo "Filtering process started with PID: $!"

echo ""
echo "Logs: logs/planner_filtering.log"
