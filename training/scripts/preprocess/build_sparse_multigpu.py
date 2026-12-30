#!/usr/bin/env python3
"""Build a lexical index with the BGE-M3 multi-device encoder."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.preprocess.build_sparse_index import (
    build_shard as build_shard_multigpu,
    build_sparse_index_sharded,
    get_document_text,
)


def build_sparse_index_multigpu(
    metadata_path: str,
    output_path: str,
    shard_dir: str,
    batch_size: int = 256,
    devices: list[str] | None = None,
    shard_size: int = 5_000_000,
    resume: bool = False,
    num_docs: int | None = None,
):
    """Use the same shard format, input validation and ordering on all devices."""
    return build_sparse_index_sharded(
        metadata_path, output_path, shard_dir,
        batch_size=batch_size,
        device=devices or [f"cuda:{i}" for i in range(4)],
        shard_size=shard_size,
        resume=resume,
        num_docs=num_docs,
    )


def main():
    parser = argparse.ArgumentParser(description="Build sparse index (Multi-GPU)")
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
        default=1024,
        help="Batch size for encoding (optimized for 4x 96GB GPUs = 256 per GPU)",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
        help="Comma-separated GPU IDs (e.g., '0,1,2,3')",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode (1000 docs)",
    )

    args = parser.parse_args()

    # Parse GPU list
    gpu_ids = [gpu_id.strip() for gpu_id in args.gpus.split(",")]
    if not all(gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("--gpus must contain distinct GPU IDs")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    devices = [f"cuda:{i}" for i in range(len(gpu_ids))]

    # Test mode
    if args.test:
        args.num_docs = 1000
        args.shard_size = 500
        args.output_path = args.output_path.replace(".npz", "_test.npz")
        args.shard_dir = args.shard_dir + "_test"
        print(f"TEST MODE: 1000 docs, shard_size={args.shard_size}")
    else:
        args.num_docs = None

    print("="*60)
    print("Multi-GPU Sparse Index Builder")
    print("="*60)
    print(f"Metadata: {args.metadata_path}")
    print(f"Output: {args.output_path}")
    print(f"GPUs: {devices}")
    print(f"Batch size: {args.batch_size}")
    print(f"Shard size: {args.shard_size:,}")
    print("="*60)

    start_time = datetime.now()

    build_sparse_index_multigpu(
        metadata_path=args.metadata_path,
        output_path=args.output_path,
        shard_dir=args.shard_dir,
        batch_size=args.batch_size,
        devices=devices,
        shard_size=args.shard_size,
        resume=args.resume,
        num_docs=args.num_docs,
    )

    end_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"✓ Completed in {end_time - start_time}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
