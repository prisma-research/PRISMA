#!/usr/bin/env bash
# Build disjoint shard ranges with one model process per visible GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VECTOR_DIR=${VECTOR_DIR:-data/vector}
METADATA_PATH="${METADATA_PATH:-$VECTOR_DIR/passages_metadata.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-$VECTOR_DIR/sparse_weights.npz}"
SHARD_DIR="${SHARD_DIR:-$VECTOR_DIR/sparse_shards}"
BATCH_SIZE=${BATCH_SIZE:-128}
SHARD_SIZE=${SHARD_SIZE:-5000000}
IFS=, read -r -a devices <<< "${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}"
[[ -s "$METADATA_PATH" ]] || { echo "Missing $METADATA_PATH" >&2; exit 1; }
[[ "$SHARD_SIZE" =~ ^[1-9][0-9]*$ ]] || exit 1

mkdir -p "$SHARD_DIR" logs
if compgen -G "$SHARD_DIR/shard_*.npz" >/dev/null; then
    echo "Set SHARD_DIR to an empty directory for a fresh parallel build." >&2
    exit 1
fi
total_docs=$(awk 'END {print NR}' "$METADATA_PATH")
num_shards=$(((total_docs + SHARD_SIZE - 1) / SHARD_SIZE))
per_gpu=$(((num_shards + ${#devices[@]} - 1) / ${#devices[@]}))

python scripts/preprocess/build_sparse_index.py --init-only \
    --metadata-path "$METADATA_PATH" --shard-dir "$SHARD_DIR" --shard-size "$SHARD_SIZE"
pids=()
for idx in "${!devices[@]}"; do
    start=$((idx * per_gpu))
    (( start < num_shards )) || break
    CUDA_VISIBLE_DEVICES="${devices[idx]}" python - "$METADATA_PATH" "$SHARD_DIR" \
        "$start" "$per_gpu" "$SHARD_SIZE" "$total_docs" "$BATCH_SIZE" \
        >"logs/sparse_build_worker${idx}.log" 2>&1 <<'PY' &
from pathlib import Path
import sys
from FlagEmbedding import BGEM3FlagModel
from scripts.preprocess.build_sparse_index import build_shard

metadata, directory = sys.argv[1:3]
start, count, size, total, batch = map(int, sys.argv[3:])
model = BGEM3FlagModel("BAAI/bge-m3", devices=["cuda:0"], use_fp16=True)
for shard in range(start, start + count):
    if shard * size >= total:
        break
    build_shard(
        metadata, str(Path(directory) / f"shard_{shard}.npz"),
        shard * size, min(total, (shard + 1) * size), batch, model,
    )
PY
    pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "A sparse-index worker failed. See logs/sparse_build_worker*.log." >&2
    exit 1
fi
python scripts/preprocess/build_sparse_index.py \
    --metadata-path "$METADATA_PATH" --output-path "$OUTPUT_PATH" \
    --shard-dir "$SHARD_DIR" --shard-size "$SHARD_SIZE" --merge-only
