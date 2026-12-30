#!/usr/bin/env bash
# Optional training preset. The main Solver recipe is in grpo.sh.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/grpo.sh" --config solver/grpo_with_judge "$@"
