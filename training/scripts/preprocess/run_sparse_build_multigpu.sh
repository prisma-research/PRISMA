#!/usr/bin/env bash
# Run BGE-M3's multi-GPU encoder in the background.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VECTOR_DIR=${VECTOR_DIR:-data/vector}
METADATA_PATH="${METADATA_PATH:-$VECTOR_DIR/passages_metadata.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-$VECTOR_DIR/sparse_weights.npz}"
SHARD_DIR="${SHARD_DIR:-$VECTOR_DIR/sparse_shards}"
LOG_DIR=${LOG_DIR:-logs}
export TOKENIZERS_PARALLELISM=false
[[ -s "$METADATA_PATH" ]] || { echo "Missing $METADATA_PATH" >&2; exit 1; }
mkdir -p "$LOG_DIR" "$SHARD_DIR"

log="$LOG_DIR/sparse_build_multigpu.log"
nohup python -u scripts/preprocess/build_sparse_multigpu.py \
    --metadata-path "$METADATA_PATH" --output-path "$OUTPUT_PATH" \
    --shard-dir "$SHARD_DIR" --batch-size "${BATCH_SIZE:-1024}" \
    --shard-size "${SHARD_SIZE:-5000000}" \
    --gpus "${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}" "$@" > "$log" 2>&1 &
echo "Started sparse builder (PID $!). Follow with tail -f $log"
