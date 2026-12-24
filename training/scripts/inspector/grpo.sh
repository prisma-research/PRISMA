#!/usr/bin/env bash
# The default uses the released Inspector training procedure. Pass --paper for v3.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python src/inspector/run_grpo.py "$@"
