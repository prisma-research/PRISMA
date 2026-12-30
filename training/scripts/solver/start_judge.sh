#!/bin/bash
# Optional Solver judge for scripts/solver/grpo_with_judge.sh.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../server/service.sh"

PORT=$(prisma_port 8000 "$@")
devices=()
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    devices=(--cuda-devices "$CUDA_VISIBLE_DEVICES")
fi
prisma_start solver_judge logs/solver_judge_server.log "$PORT" v1/models 300 \
    python -u src/solver/judge/server.py "${devices[@]}" "$@"
