#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

args=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    args+=(--cuda-devices "$CUDA_VISIBLE_DEVICES")
fi
PORT=$(prisma_port 8003 "$@")
prisma_start planner_base logs/planner_base_server.log "$PORT" v1/models 180 \
    python -u src/planner/server.py --config planner/server_base "${args[@]}" "$@"
