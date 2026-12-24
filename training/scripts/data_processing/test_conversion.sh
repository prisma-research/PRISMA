#!/bin/bash

# Test conversion on a small sample before running full conversion

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

INPUT_FILE="${REPO_ROOT}/data/data_train/grpo/grpo_25000.jsonl"
OUTPUT_DIR="$(mktemp -d)"
OUTPUT_NAME="grpo_test"

echo "=============================================================================="
echo "Testing conversion on first 10 samples"
echo "=============================================================================="

# Create test input with first 10 lines
mkdir -p "$OUTPUT_DIR"
TEST_INPUT="${OUTPUT_DIR}/test_input.jsonl"
head -n 10 "$INPUT_FILE" > "$TEST_INPUT"

echo "Test input: $TEST_INPUT (10 samples)"
echo ""

# Run conversion for v1 only
cd "$REPO_ROOT"
python scripts/data_processing/convert_to_messages_format.py \
    --input "$TEST_INPUT" \
    --output-dir "$OUTPUT_DIR" \
    --output-name "$OUTPUT_NAME" \
    --versions v1

echo ""
echo "=============================================================================="
echo "Comparing original vs converted format"
echo "=============================================================================="

# Show first sample from original
echo ""
echo "--- ORIGINAL FORMAT (v1 with 'prompt' field) ---"
head -n 1 "$INPUT_FILE" | python3 -m json.tool | head -50

# Show first sample from converted
echo ""
echo "--- CONVERTED FORMAT (v1 with 'messages' field) ---"
head -n 1 "${OUTPUT_DIR}/${OUTPUT_NAME}_v1_messages.jsonl" | python3 -m json.tool | head -50

echo ""
echo "=============================================================================="
echo "Test complete! Check the output above."
echo "If it looks correct, run:"
echo "  ./scripts/data_processing/convert_all_versions.sh"
echo "=============================================================================="
