#!/usr/bin/env python3
"""Judge individual Inspector decisions, retaining the trajectory outcome separately.

Use --outcomes with the JSON produced by compute_trajectory_outcomes.py.
Use --heuristic only for stage-based estimates.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.inspection_outcomes import estimate_outcomes
from src.inspector.judge.client import (
    DEFAULT_URL,
    call_inspection_judge_batch,
    get_judge_stats,
)
from src.qa_scoring import score_answer, unique_keys


def load_jsonl(file_path: str) -> list[dict]:
    """Load JSONL file."""
    with open(file_path) as f:
        return [json.loads(line, object_pairs_hook=unique_keys) for line in f]


def save_jsonl(data: list[dict], file_path: str):
    """Save data to JSONL file."""
    with open(file_path, "w") as f:
        f.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in data)


def load_outcomes(outcomes_file: str) -> dict[str, dict]:
    """Load outcomes from JSON file."""
    with open(outcomes_file) as f:
        return json.load(f, object_pairs_hook=unique_keys)


compute_outcomes_heuristic = estimate_outcomes


def determine_inspection_type(inspections_file: str) -> str:
    """
    Determine inspection type from filename.

    Args:
        inspections_file: Path to inspections file

    Returns:
        "context_inspector" or "reasoning_inspector"
    """
    filename = Path(inspections_file).name.lower()
    if "context_inspector" in filename and "reasoning_inspector" in filename:
        raise ValueError("Ambiguous filename, specify --inspection-type")
    if "context_inspector" in filename:
        return "context_inspector"
    elif "reasoning_inspector" in filename:
        return "reasoning_inspector"
    else:
        raise ValueError(
            f"Cannot determine inspection type from filename: {filename}\n"
            "Expected 'context_inspector' or 'reasoning_inspector' in filename"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Annotate inspection samples with judge model"
    )
    parser.add_argument(
        "--inspections", required=True, help="Path to inspections JSONL file"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--outcomes", default=None, help="Path to measured outcomes JSON file"
    )
    mode.add_argument(
        "--heuristic",
        action="store_true",
        help="Use heuristic mode for outcomes (no outcomes file required)",
    )
    parser.add_argument(
        "--output", required=True, help="Path to output annotated JSONL file"
    )
    parser.add_argument(
        "--judge-url",
        default=os.environ.get("LOCAL_JUDGE_URL") or DEFAULT_URL,
        help="Judge server URL (default: %(default)s)",
    )
    parser.add_argument(
        "--inspection-type",
        choices=["context_inspector", "reasoning_inspector"],
        default=None,
        help="Inspection type (auto-detected from filename if not specified)",
    )
    args = parser.parse_args()

    # Determine inspection type
    if args.inspection_type:
        inspection_type = args.inspection_type
    else:
        inspection_type = determine_inspection_type(args.inspections)

    print("=" * 60)
    print(f"Inspection Quality Annotation ({inspection_type.upper()})")
    print("=" * 60)

    # Load inspections
    print(f"\nLoading inspections from {args.inspections}...")
    inspections = load_jsonl(args.inspections)
    print(f"Loaded {len(inspections)} inspection samples")

    # Load or compute outcomes
    if not inspections:
        parser.error("no inspections to annotate")
    ids = [sample["id"] for sample in inspections]
    if any(type(sid) not in (str, int) or not str(sid).strip() for sid in ids):
        parser.error("expected a nonempty string or integer inspection id")
    if len(ids) != len(set(map(str, ids))):
        parser.error("duplicate inspection id")
    if args.heuristic:
        outcomes = compute_outcomes_heuristic(inspections)
        field, label = "estimated_match", "Stage-based estimates"
    else:
        records = load_outcomes(args.outcomes)
        try:
            outcomes = {sid: records[str(sid)] for sid in ids}
        except KeyError as exc:
            parser.error(f"missing outcome for {exc}")
        field, label = "exact_match", "EM outcomes"
        for sample in inspections:
            sid = sample["id"]
            result = outcomes[sid]
            if "estimated_match" in result or not isinstance(result.get(field), bool):
                parser.error(f"expected a measured outcome for {sid!r}")
            try:
                score = score_answer(
                    result["final_answer"], sample["metadata"]["ground_truths"]
                )
            except (KeyError, ValueError) as exc:
                parser.error(f"invalid outcome for {sid!r}: {exc}")
            if result[field] != bool(score["em"]):
                parser.error(f"outcome disagrees with the offline scorer for {sid!r}")

    positives = sum(v[field] for v in outcomes.values())
    print(f"{label}: {positives} ({positives / len(outcomes):.1%})")

    # Batch annotate with judge
    print(f"\n{'=' * 60}")
    print("Annotating with judge model (batch processing)...")
    print(f"  Inspection type: {inspection_type}")
    print(f"  Samples: {len(inspections)}")
    print(f"{'=' * 60}\n")

    try:
        judgments = call_inspection_judge_batch(
            samples=inspections,
            outcomes=outcomes,
            inspection_type=inspection_type,
            judge_url=args.judge_url,
        )
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    # Add annotations to inspections
    annotated = []
    for sample, judgment in zip(inspections, judgments, strict=True):
        sample["outcome_source"] = field
        sample["outcome"] = outcomes[sample["id"]]
        sample["judge_annotation"] = judgment
        annotated.append(sample)

    # Save annotated data
    print(f"\nSaving annotated data to {args.output}...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(annotated, args.output)

    # Print statistics
    good_count = sum(1 for s in annotated if s["judge_annotation"]["quality"] == "good")
    bad_count = len(annotated) - good_count

    print("\n" + "=" * 60)
    print("Annotation Statistics:")
    print("=" * 60)
    print(f"  Total samples:     {len(annotated)}")
    print(
        f"  Good quality:      {good_count} ({good_count / len(annotated) * 100:.1f}%)"
    )
    print(f"  Bad quality:       {bad_count} ({bad_count / len(annotated) * 100:.1f}%)")
    print("=" * 60)

    # Judge cache stats
    stats = get_judge_stats()
    print("\nJudge Cache Statistics:")
    print(f"  Cache size:        {stats['cache_size']}")
    print(f"  Cached good:       {stats['good_count']}")
    print(f"  Cached bad:        {stats['bad_count']}")

    print(f"\nDone! Annotated data saved to {args.output}")


if __name__ == "__main__":
    main()
