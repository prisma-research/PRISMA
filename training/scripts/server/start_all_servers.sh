#!/bin/bash
# Launch Planner, Solver, Inspector and Retriever for the training utilities.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
export USE_HF=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

case "${1:-}" in
    --force-restart|"") ;;
    *) echo "Usage: $0 [--force-restart]" >&2; exit 1 ;;
esac

PLANNER_MODEL="${PLANNER_MODEL:-$WEIGHTS_DIR/PRISMA-Planner-Qwen3-4B}"
SOLVER_MODEL="${SOLVER_MODEL:-$WEIGHTS_DIR/PRISMA-Solver-Qwen3-4B}"
INSPECTOR_MODEL="${INSPECTOR_MODEL:-$WEIGHTS_DIR/PRISMA-Inspector-Qwen3-4B}"

if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t devices < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
NUM_GPUS=${#devices[@]}
if [[ $NUM_GPUS -eq 0 ]]; then
    echo "No GPUs detected." >&2
    exit 1
fi

if [[ ${1:-} == --force-restart ]]; then
    bash scripts/server/stop_all_servers.sh
fi

# GPU assignment strategy
if [ "$NUM_GPUS" -ge 4 ]; then
    PLANNER_GPU=0
    SOLVER_GPU=1
    INSPECTOR_GPU=2
    RETRIEVER_GPU=3
    PLANNER_MEM=0.90
    SOLVER_MEM=0.90
    INSPECTOR_MEM=0.90
    echo "Using 4-GPU setup (dedicated GPU per model)"
elif [ "$NUM_GPUS" -ge 3 ]; then
    PLANNER_GPU=0
    SOLVER_GPU=0
    INSPECTOR_GPU=1
    RETRIEVER_GPU=2
    PLANNER_MEM=0.45
    SOLVER_MEM=0.45
    INSPECTOR_MEM=0.90
    echo "Using 3-GPU setup (Planner+Solver share GPU0)"
elif [ "$NUM_GPUS" -ge 2 ]; then
    PLANNER_GPU=0
    SOLVER_GPU=0
    INSPECTOR_GPU=0
    RETRIEVER_GPU=1
    PLANNER_MEM=0.30
    SOLVER_MEM=0.30
    INSPECTOR_MEM=0.30
    echo "Using 2-GPU setup (all LLMs share GPU0)"
else
    PLANNER_GPU=0
    SOLVER_GPU=0
    INSPECTOR_GPU=0
    RETRIEVER_GPU="cpu"
    PLANNER_MEM=0.30
    SOLVER_MEM=0.30
    INSPECTOR_MEM=0.30
    echo "Using 1-GPU setup (all LLMs share GPU0, Retriever on CPU)"
fi

# Each LLM sees its assigned physical device. The retriever keeps the
# caller's CUDA mask and uses a device index relative to that mask.
if [[ $RETRIEVER_GPU == cpu ]]; then
    RETRIEVER_DEVICE=cpu
else
    RETRIEVER_DEVICE="cuda:$RETRIEVER_GPU"
fi

start_language_model() {
    local role=$1 port=$2 model=$3 gpu=$4 memory=$5 context=$6 sequences=$7
    CUDA_VISIBLE_DEVICES="${devices[$gpu]}" prisma_start \
        "$role" "logs/${role}_server.log" "$port" v1/models 360 \
        swift deploy --model "$model" --host 127.0.0.1 --port "$port" \
        --infer_backend vllm --use_hf True --torch_dtype bfloat16 \
        --vllm_max_model_len "$context" --vllm_max_num_seqs "$sequences" \
        --vllm_gpu_memory_utilization "$memory" --vllm_enable_prefix_caching True
}

bash scripts/server/retriever.sh --device "$RETRIEVER_DEVICE" --preload-reranker &
jobs=("$!")
start_language_model planner 8001 "$PLANNER_MODEL" "$PLANNER_GPU" "$PLANNER_MEM" 4096 128 &
jobs+=("$!")
start_language_model solver 8002 "$SOLVER_MODEL" "$SOLVER_GPU" "$SOLVER_MEM" 8192 64 &
jobs+=("$!")
start_language_model inspector 8003 "$INSPECTOR_MODEL" "$INSPECTOR_GPU" "$INSPECTOR_MEM" 4096 128 &
jobs+=("$!")

failed=0
for job in "${jobs[@]}"; do
    wait "$job" || failed=1
done
if ((failed)); then
    echo "One or more services failed to start. Check logs/." >&2
    exit 1
fi
bash scripts/server/check_servers.sh
