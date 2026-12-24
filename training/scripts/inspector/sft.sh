#!/usr/bin/env bash
# Supervised warm start for the released Inspector.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python scripts/inspector/sft_released.py "$@"
