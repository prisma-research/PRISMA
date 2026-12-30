#!/usr/bin/env bash
# Prepare the measured EM=1 dataset consumed by cfg/inspector/sft.yaml.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python scripts/inspector/prepare_sft_data.py \
    --context_inspector-filtered "${1:-data/data_train/inspection/context_inspector_filtered_2500.jsonl}" \
    --reasoning_inspector-filtered "${2:-data/data_train/inspection/reasoning_inspector_filtered_2500.jsonl}" \
    --output "${3:-data/data_train/inspector/em1_inspector_sft_train.jsonl}" \
    --require-em1
