#!/bin/bash
# Download and Preprocess Bamboogle Dataset
#
# This script:
# 1. Downloads Bamboogle dataset from Hugging Face (chiayewken/bamboogle)
# 2. Converts it to the pipeline format (JSONL with id, question, answers, supporting_ids)
#
# The Bamboogle dataset contains 125 questions testing compositional reasoning.
# It doesn't include supporting documents, so retrieval will use the corpus.
#
# Usage:
#   ./scripts/preprocess/download_bamboogle.sh
#   ./scripts/preprocess/download_bamboogle.sh --output data/bamboogle/custom.jsonl

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if (( $# )) && [[ $1 != -* ]]; then
    set -- --output "$@"
fi
exec python scripts/preprocess/download_bamboogle.py "$@"
