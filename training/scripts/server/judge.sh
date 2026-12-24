#!/bin/bash
# Planner GRPO reward judge. Use --cuda-devices or JUDGE_GPU to change GPUs.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

if [[ ${1:-} == --stop ]]; then
    prisma_stop planner_judge
    exit
fi
if [[ ${1:-} == --help ]]; then
    exec python src/planner/judge/server.py --help
fi
PORT=$(prisma_port 8000 "$@")
prisma_start planner_judge logs/judge_server.log "$PORT" v1/models 300 \
    python -u src/planner/judge/server.py "$@"
