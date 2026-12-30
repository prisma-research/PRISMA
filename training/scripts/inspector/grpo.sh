#!/usr/bin/env bash
# Runs the released 200-step Inspector GRPO procedure (from a local SFT checkpoint).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python src/inspector/run_grpo.py "$@"
