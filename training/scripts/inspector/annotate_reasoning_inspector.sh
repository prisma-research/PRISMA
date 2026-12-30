#!/usr/bin/env bash
# Pass raw inspections, the annotation destination and measured outcomes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python scripts/inspector/annotate_with_judge.py \
    --inspection-type reasoning_inspector \
    --inspections "${1:-data/data_train/inspection/reasoning_inspector_raw.jsonl}" \
    --output "${2:-data/data_train/inspection/reasoning_inspector_annotated.jsonl}" \
    --outcomes "${3:-data/data_train/inspection/reasoning_inspector_outcomes.json}"
