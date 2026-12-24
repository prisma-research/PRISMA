#!/bin/bash
# Download and Preprocess Natural Questions Dataset
#
# This script:
# 1. Downloads Natural Questions dev set from Hugging Face (7,830 samples)
# 2. Converts it to the pipeline format (JSONL with id, question, answers, supporting_ids)
#
# The Natural Questions dataset contains real user questions from Google search with
# Wikipedia-based answers.
#
# Usage:
#   ./scripts/preprocess/download_naturalquestions.sh
#   ./scripts/preprocess/download_naturalquestions.sh --output data/naturalquestions/dev.jsonl
#   ./scripts/preprocess/download_naturalquestions.sh --max-samples 1000

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if (( $# )) && [[ $1 != -* ]]; then
    set -- --output "$@"
fi
exec python scripts/preprocess/download_naturalquestions.py "$@"
