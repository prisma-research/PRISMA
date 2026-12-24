#!/usr/bin/env bash
# Test the same multi-GPU builder on the first 1,000 documents.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VECTOR_DIR=${VECTOR_DIR:-data/vector}
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
export TOKENIZERS_PARALLELISM=false
# --test appends _test to the output name and shard directory.
python scripts/preprocess/build_sparse_multigpu.py \
    --metadata-path "$VECTOR_DIR/passages_metadata.jsonl" \
    --output-path "$VECTOR_DIR/sparse_weights.npz" \
    --shard-dir "$VECTOR_DIR/sparse_shards" \
    --batch-size "${BATCH_SIZE:-1024}" \
    --gpus "${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}" \
    --test 2>&1 | tee "$LOG_DIR/sparse_build_test.log"
test -s "$VECTOR_DIR/sparse_weights_test.npz"
