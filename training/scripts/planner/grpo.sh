#!/usr/bin/env bash
# Set CUDA_VISIBLE_DEVICES to select the training devices.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python src/planner/run_grpo.py "$@"
