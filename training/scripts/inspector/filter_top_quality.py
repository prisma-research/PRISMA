#!/usr/bin/env python3
"""Select up to N good decisions with proportional quotas per predicted stage.

Use --require-em1 with measured annotations to select successful trajectories
before stratifying the decisions. Use --stats-only to inspect the input.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inspector.prepare_sft_data import measured_success
from src.qa_scoring import unique_keys


def load_jsonl(file_path: str) -> list[dict]:
    """Load JSONL file."""
    with open(file_path) as f:
        return [json.loads(line, object_pairs_hook=unique_keys) for line in f]


def save_jsonl(data: list[dict], file_path: str):
    """Save data to JSONL file."""
    with open(file_path, "w") as f:
        f.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in data)


def print_distribution(samples: list[dict], title: str):
    """Print error_stage distribution statistics."""
    by_stage = defaultdict(int)
    for sample in samples:
        error_stage = sample["metadata"]["model_error_stage"]
        by_stage[error_stage] += 1

    print(f"\n{title}")
    print("-" * 60)
    total = len(samples)
    for stage in sorted(by_stage.keys()):
        count = by_stage[stage]
        pct = count / total * 100 if total > 0 else 0
        print(f"  {stage:15s}: {count:5d} ({pct:5.1f}%)")
    print(f"  {'TOTAL':15s}: {total:5d}")
    print("-" * 60)


def stratified_sample_by_error_stage(
    samples: list[dict], target_count: int, seed: int = 42
) -> list[dict]:
    """Stratify good decisions with deterministic largest-remainder quotas."""
    if target_count < 1:
        raise ValueError("target_count must be positive")
    by_stage = defaultdict(list)
    for sample in samples:
        if sample.get("judge_annotation", {}).get("quality") == "good":
            by_stage[sample["metadata"]["model_error_stage"]].append(sample)

    total = sum(map(len, by_stage.values()))
    if total <= target_count:
        return [
            s for s in samples if s.get("judge_annotation", {}).get("quality") == "good"
        ]
    quotas = {}
    remainders = {}
    for stage, group in by_stage.items():
        quotas[stage], remainders[stage] = divmod(len(group) * target_count, total)
    ordered = sorted(quotas, key=lambda stage: (-remainders[stage], stage))
    for stage in ordered[: target_count - sum(quotas.values())]:
        quotas[stage] += 1

    rng = random.Random(seed)
    selected = []
    for stage in sorted(by_stage):
        group = by_stage[stage]
        rng.shuffle(group)
        selected.extend(group[: quotas[stage]])
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(
        description="Select up to N good inspections by stage"
    )
    parser.add_argument(
        "--annotated", required=True, help="Path to annotated inspections JSONL"
    )
    parser.add_argument("--output", help="Path to output filtered JSONL")
    parser.add_argument(
        "--target-count",
        type=int,
        default=2500,
        help="Target number of samples to keep (default: 2500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--stats-only", action="store_true", help="Only show statistics, don't filter"
    )
    parser.add_argument(
        "--require-em1",
        action="store_true",
        help="Filter measured EM=1 trajectories before stratified sampling",
    )
    args = parser.parse_args()
    if args.target_count < 1:
        parser.error("--target-count must be positive")

    if not args.stats_only and not args.output:
        parser.error("--output is required unless --stats-only is specified")

    print("=" * 60)
    print("Inspection Quality Filtering")
    print("=" * 60)

    # Load annotated data
    print(f"\nLoading annotated data from {args.annotated}...")
    samples = load_jsonl(args.annotated)
    print(f"Loaded {len(samples)} samples")

    if not samples:
        parser.error("empty annotation file")
    if args.require_em1:
        try:
            samples = [s for s in samples if measured_success(s)]
        except (KeyError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Retained {len(samples)} decisions with measured EM=1")

    print_distribution(samples, "Eligible Stage Distribution")

    # Print good samples distribution
    good_samples = [
        s for s in samples if s.get("judge_annotation", {}).get("quality") == "good"
    ]
    print_distribution(good_samples, "Good Quality Samples Only")

    if args.stats_only:
        print("\n✓ Statistics displayed (--stats-only mode)")
        return

    if not good_samples:
        parser.error("no eligible good inspections")

    print(f"\n{'=' * 60}")
    print(f"Filtering to {args.target_count} samples (stratified by error_stage)")
    print(f"{'=' * 60}")

    filtered = stratified_sample_by_error_stage(
        samples, args.target_count, seed=args.seed
    )

    # Save filtered data
    print(f"\nSaving {len(filtered)} samples to {args.output}...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(filtered, args.output)

    # Print final distribution
    print_distribution(filtered, "Final Filtered Distribution")

    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    print(f"  Eligible samples:  {len(samples)}")
    print(
        f"  Good samples:      {len(good_samples)} ({len(good_samples) / len(samples) * 100:.1f}%)"
    )
    print(f"  Filtered samples:  {len(filtered)}")
    print(f"  Output file:       {args.output}")
    print("=" * 60)
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
