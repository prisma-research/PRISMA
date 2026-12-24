#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

args=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    args+=(--cuda-devices "$CUDA_VISIBLE_DEVICES")
fi
args+=(--model "${PLANNER_MODEL:-$WEIGHTS_DIR/PRISMA-Planner-Qwen3-4B}")
PORT=$(prisma_port 8001 "$@")
prisma_start planner logs/planner_server.log "$PORT" v1/models 180 \
    python -u src/planner/server.py "${args[@]}" "$@"
