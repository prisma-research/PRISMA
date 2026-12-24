#!/bin/bash

# Convert GRPO training data from single 'prompt' field to 2-turn 'messages' format
# for all v1-v5 prompt templates

set -e  # Exit on error

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Default paths
INPUT_FILE="${REPO_ROOT}/data/data_train/grpo/grpo_25000.jsonl"
OUTPUT_DIR="${REPO_ROOT}/data/data_train/grpo"
OUTPUT_NAME="grpo_25000"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --input)
            INPUT_FILE="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --output-name)
            OUTPUT_NAME="$2"
            shift 2
            ;;
        --versions)
            shift
            VERSIONS=()
            while [[ $# -gt 0 ]] && [[ ! $1 =~ ^-- ]]; do
                VERSIONS+=("$1")
                shift
            done
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Set default versions if not specified
if [ -z "${VERSIONS}" ]; then
    VERSIONS=(v1 v2 v3 v4 v5)
fi

echo "=============================================================================="
echo "Converting GRPO data to 2-turn messages format"
echo "=============================================================================="
echo "Input file:    $INPUT_FILE"
echo "Output dir:    $OUTPUT_DIR"
echo "Output name:   $OUTPUT_NAME"
echo "Versions:      ${VERSIONS[@]}"
echo ""

# Check if input file exists
if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file not found: $INPUT_FILE"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run conversion
cd "$REPO_ROOT"
python scripts/data_processing/convert_to_messages_format.py \
    --input "$INPUT_FILE" \
    --output-dir "$OUTPUT_DIR" \
    --output-name "$OUTPUT_NAME" \
    --versions "${VERSIONS[@]}"

echo ""
echo "=============================================================================="
echo "Conversion complete! Files generated:"
echo "=============================================================================="
for version in "${VERSIONS[@]}"; do
    output_file="${OUTPUT_DIR}/${OUTPUT_NAME}_${version}_messages.jsonl"
    if [ -f "$output_file" ]; then
        size=$(du -h "$output_file" | cut -f1)
        lines=$(wc -l < "$output_file")
        echo "  - ${OUTPUT_NAME}_${version}_messages.jsonl (${size}, ${lines} lines)"
    fi
done
echo ""
