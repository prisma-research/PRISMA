#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

# Optional Planner comparison. Port 8003 serves a base Planner in this mode.
case "${1:-}" in
    --skip-judge) ;;
    "") bash scripts/server/judge.sh ;;
    *) echo "Usage: $0 [--skip-judge]" >&2; exit 1 ;;
esac
bash scripts/server/retriever.sh --device cpu
bash scripts/server/pipeline.sh
bash scripts/server/planner_base.sh --cuda-devices "${PLANNER_BASE_GPUS:-2,3}"
