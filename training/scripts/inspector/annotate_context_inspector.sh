#!/usr/bin/env bash
# Pass raw inspections, the annotation destination and measured outcomes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec python scripts/inspector/annotate_with_judge.py \
    --inspection-type context_inspector \
    --inspections "${1:-data/data_train/inspection/context_inspector_raw.jsonl}" \
    --output "${2:-data/data_train/inspection/context_inspector_annotated.jsonl}" \
    --outcomes "${3:-data/data_train/inspection/context_inspector_outcomes.json}"
