#!/usr/bin/env bash
# Stratify successful, good inspections by their recorded stage.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python scripts/inspector/filter_top_quality.py \
    --annotated "${1:-data/data_train/inspection/reasoning_inspector_annotated.jsonl}" \
    --output "${2:-data/data_train/inspection/reasoning_inspector_filtered_2500.jsonl}" \
    --target-count "${3:-2500}" --require-em1
