#!/usr/bin/env bash
# Fetch/reformat question sets. The DPR passage corpus is a separate input.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if (( $# == 0 )); then
    set -- src/preprocess/pikerag/data_process/config/datasets.yaml
fi
exec python src/preprocess/pikerag/main.py "$@"
