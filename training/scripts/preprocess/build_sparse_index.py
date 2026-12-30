#!/usr/bin/env python3
"""Build and resume sharded BGE-M3 lexical indexes."""

import argparse
import gc
import json
import os
import sys
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
from scipy import sparse as sp
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocess.corpus.passages import (
    document_text as get_document_text,
    fingerprint,
    save_sparse,
)

MODEL = "BAAI/bge-m3"
MAX_LENGTH = 512


def stream_metadata(metadata_path: str, skip: int = 0, limit: Optional[int] = None) -> Iterator[Dict]:
    """Stream document metadata without loading all into memory"""
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if limit and i >= skip + limit:
                break
            yield json.loads(line)


def count_lines(filepath: str) -> int:
    """Fast line counting"""
    count = 0
    with open(filepath, 'rb') as f:
        for _ in f:
            count += 1
    return count


def build_shard(
    metadata_path: str,
    shard_path: str,
    start_idx: int,
    end_idx: int,
    batch_size: int,
    model,
    vocab_size: int = 250002,
) -> int:
    """Encode a contiguous document range on the selected devices"""
    num_docs = end_idx - start_idx
    rows, cols, data = [], [], []

    # Stream documents
    doc_iter = stream_metadata(metadata_path, skip=start_idx, limit=num_docs)

    local_doc_id = 0
    with tqdm(total=num_docs, desc=f"Rows {start_idx}:{end_idx}", unit="docs") as bar:
        while batch := list(islice(doc_iter, batch_size)):
            texts = [get_document_text(doc) for doc in batch]
            embeddings = model.encode(
                texts,
                batch_size=batch_size,
                max_length=MAX_LENGTH,
                return_dense=False,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            vectors = embeddings["lexical_weights"]
            if len(vectors) != len(batch):
                raise ValueError("Expected one lexical weight vector per passage")
            for weights in vectors:
                for token_id, weight in weights.items():
                    rows.append(local_doc_id)
                    cols.append(int(token_id))
                    data.append(float(weight))
                local_doc_id += 1
            bar.update(len(batch))

    if local_doc_id != num_docs:
        raise ValueError(f"Read {local_doc_id} of {num_docs} requested passages")

    # Build and save shard matrix
    if rows:
        actual_vocab = max(cols) + 1
        vocab_size = max(vocab_size, actual_vocab)

    shard_matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(local_doc_id, vocab_size)
    )

    sp.save_npz(shard_path, shard_matrix)
    print(f"  Saved: {shard_path} ({shard_matrix.nnz:,} entries, {os.path.getsize(shard_path)/1e6:.1f} MB)")

    del rows, cols, data, shard_matrix
    gc.collect()

    return local_doc_id


def shard_plan(metadata_path, shard_dir, shard_size, num_docs=None, resume=False):
    """Refuse to combine old shards, changed metadata or different boundaries."""
    total = num_docs if num_docs is not None else count_lines(metadata_path)
    if total < 1 or shard_size < 1:
        raise ValueError("Document count and shard size must be positive")
    directory = Path(shard_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "progress.json"
    plan = {
        "metadata_sha256": fingerprint(metadata_path),
        "total_docs": total,
        "shard_size": shard_size,
        "total_shards": (total + shard_size - 1) // shard_size,
        "model": MODEL,
        "max_length": MAX_LENGTH,
        "text_format": "title. text",
    }
    if resume:
        if not manifest.is_file():
            raise ValueError("Missing sparse progress manifest. Start in a fresh directory.")
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in plan.items()):
            raise ValueError("Sparse inputs or shard configuration changed")
        plan["completed_shards"] = saved["completed_shards"]
        if not 0 <= plan["completed_shards"] <= plan["total_shards"]:
            raise ValueError("Invalid sparse progress")
    else:
        if manifest.exists() or any(directory.glob("shard_*.npz")):
            raise FileExistsError("Use --resume or select a fresh sparse shard directory")
        plan["completed_shards"] = 0
        with manifest.open("x", encoding="utf-8") as out:
            json.dump(plan, out)
    return plan


def merge_shards(shard_dir, output_path, plan):
    """Validate shard boundaries before publishing the complete index."""
    directory = Path(shard_dir)
    matrices = []
    for i in range(plan["total_shards"]):
        path = directory / f"shard_{i}.npz"
        matrix = sp.load_npz(path)
        size = plan["shard_size"]
        if matrix.shape[0] != min(size, plan["total_docs"] - i * size):
            raise ValueError(f"Wrong number of rows in {path}")
        matrices.append(matrix)
    width = max(m.shape[1] for m in matrices)
    for matrix in matrices:
        matrix.resize(matrix.shape[0], width)
    merged = sp.vstack(matrices, format="csr")
    save_sparse(output_path, merged, plan["metadata_sha256"])
    for i in range(plan["total_shards"]):
        (directory / f"shard_{i}.npz").unlink()
    (directory / "progress.json").unlink()
    return merged


def build_sparse_index_sharded(
    metadata_path: str,
    output_path: str,
    shard_dir: str,
    batch_size: int = 64,
    device: str | List[str] = "cuda",
    shard_size: int = 5_000_000,
    resume: bool = False,
    num_docs: Optional[int] = None,
) -> sp.csr_matrix:
    """Encode only uncommitted shards, then merge in source order."""
    plan = shard_plan(metadata_path, shard_dir, shard_size, num_docs, resume)
    directory = Path(shard_dir)
    progress = directory / "progress.json"
    if plan["completed_shards"] < plan["total_shards"]:
        from FlagEmbedding import BGEM3FlagModel

        devices = [device] if isinstance(device, str) else device
        model = BGEM3FlagModel(MODEL, devices=devices, use_fp16=True)
        for i in range(plan["completed_shards"], plan["total_shards"]):
            build_shard(
                metadata_path,
                str(directory / f"shard_{i}.npz"),
                i * shard_size,
                min((i + 1) * shard_size, plan["total_docs"]),
                batch_size,
                model,
            )
            plan["completed_shards"] = i + 1
            temporary = progress.with_suffix(".tmp")
            temporary.write_text(json.dumps(plan), encoding="utf-8")
            temporary.replace(progress)
        del model
    if fingerprint(metadata_path) != plan["metadata_sha256"]:
        raise ValueError("Passage metadata changed during indexing")
    return merge_shards(directory, output_path, plan)


def verify_sparse_index(sparse_path: str, num_samples: int = 5):
    """Report dimensions and sample nonzero counts for a saved index."""
    matrix = sp.load_npz(sparse_path).tocsr()
    if not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("Empty sparse matrix")
    print(f"Sparse matrix: {matrix.shape}, {matrix.nnz} entries")
    print("Nonzero entries per row (sample):", np.diff(matrix.indptr[:num_samples + 1]))


def main():
    parser = argparse.ArgumentParser(description="Build sparse index (sharded)")
    parser.add_argument(
        "--metadata-path",
        type=str,
        default="data/vector/passages_metadata.jsonl",
        help="Path to passages metadata file",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="data/vector/sparse_weights.npz",
        help="Output path for sparse matrix",
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="data/vector/sparse_shards",
        help="Directory for temporary shards",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=5_000_000,
        help="Documents per shard (default: 5M)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode",
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=None,
        help="Limit number of documents",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing index",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge existing shards",
    )

    parser.add_argument("--init-only", action="store_true", help="Prepare parallel build")
    args = parser.parse_args()

    # Test mode
    if args.test:
        args.num_docs = args.num_docs or 1000
        args.shard_size = 500
        args.output_path = args.output_path.replace(".npz", "_test.npz")
        args.shard_dir = args.shard_dir + "_test"
        print(f"TEST MODE: {args.num_docs} docs, shard_size={args.shard_size}")

    print("="*60)
    print("Sparse Index Builder (Sharded)")
    print("="*60)
    print(f"Metadata: {args.metadata_path}")
    print(f"Output: {args.output_path}")
    print(f"Shard dir: {args.shard_dir}")
    print(f"Shard size: {args.shard_size:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device}")
    print("="*60)

    if args.verify_only:
        verify_sparse_index(args.output_path)
        return

    if args.init_only or args.merge_only:
        plan = shard_plan(
            args.metadata_path, args.shard_dir, args.shard_size, args.num_docs,
            resume=args.merge_only,
        )
        if args.merge_only:
            merge_shards(args.shard_dir, args.output_path, plan)
            verify_sparse_index(args.output_path)
        return

    start_time = datetime.now()

    build_sparse_index_sharded(
        metadata_path=args.metadata_path,
        output_path=args.output_path,
        shard_dir=args.shard_dir,
        batch_size=args.batch_size,
        device=args.device,
        shard_size=args.shard_size,
        resume=args.resume,
        num_docs=args.num_docs,
    )

    end_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"Completed in {end_time - start_time}")
    print(f"{'='*60}")

    verify_sparse_index(args.output_path)


if __name__ == "__main__":
    main()
