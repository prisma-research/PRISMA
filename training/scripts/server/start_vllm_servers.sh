#!/bin/bash
# Optional single-device vLLM setup for the three agents.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

start_agent() {
    local role=$1 port=$2 model=$3
    prisma_start "$role" "logs/vllm_${role}.log" "$port" v1/models 300 \
        python -m vllm.entrypoints.openai.api_server \
        --host 127.0.0.1 --port "$port" --model "$model" \
        --gpu-memory-utilization 0.25 --max-model-len 8192 --dtype bfloat16
}

start_agent planner 8001 "${PLANNER_MODEL:-$WEIGHTS_DIR/PRISMA-Planner-Qwen3-4B}"
start_agent solver 8002 "${SOLVER_MODEL:-$WEIGHTS_DIR/PRISMA-Solver-Qwen3-4B}"
start_agent inspector 8003 "${INSPECTOR_MODEL:-$WEIGHTS_DIR/PRISMA-Inspector-Qwen3-4B}"
