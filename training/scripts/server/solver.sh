#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

args=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    args+=(--cuda-devices "$CUDA_VISIBLE_DEVICES")
fi
args+=(--model "${SOLVER_MODEL:-$WEIGHTS_DIR/PRISMA-Solver-Qwen3-4B}")
PORT=$(prisma_port 8002 "$@")
prisma_start solver logs/solver_server.log "$PORT" v1/models 180 \
    python -u src/solver/server.py "${args[@]}" "$@"
