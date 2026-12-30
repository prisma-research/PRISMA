#!/usr/bin/env python3
"""Map Inspector decisions to measured final answers or explicit stage estimates.

From training/, set RUN_DIR to the timestamped collector output directory.
For example, run this command with the context inspection file.

    python scripts/inspector/compute_trajectory_outcomes.py \\
        --inspections "$RUN_DIR/context_inspector_raw.jsonl" \\
        --traces "$RUN_DIR/full_traces.jsonl" \\
        --output "$RUN_DIR/context_inspector_outcomes.json"

Omit --traces and use --heuristic to write stage estimates to a separate file.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.inspection_outcomes import estimate_outcomes
from src.qa_scoring import exact_match_score, unique_keys


def load_jsonl(file_path: str):
    """Load JSONL file."""
    with open(file_path, encoding="utf-8-sig") as f:
        return [json.loads(line, object_pairs_hook=unique_keys) for line in f]


def compute_outcomes_from_traces(
    traces_file: str, inspections_file: str
) -> dict[str, dict]:
    """
    Compute outcomes from full traces file.

    Args:
        traces_file: Path to full_traces.jsonl
        inspections_file: Path to inspections JSONL

    Returns:
        Dict mapping {inspection_id: {"final_answer": str, "exact_match": bool}}
    """
    print(f"Loading traces from {traces_file}...")
    traces = load_jsonl(traces_file)

    # Build trace_id -> outcome mapping
    trace_outcomes = {}
    questions = {}
    for trace in traces:
        trace_id = trace["id"]
        if "error" in trace:
            raise ValueError(f"Failed trace {trace_id!r} has no measured outcome")
        if trace_id in trace_outcomes:
            raise ValueError(f"duplicate trace id {trace_id!r}")
        try:
            final_answer = trace["final_answer"]
            em = exact_match_score(final_answer, trace["ground_truths"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid trace {trace_id!r}: {exc}") from exc
        questions[trace_id] = trace.get("question")
        trace_outcomes[trace_id] = {
            "final_answer": final_answer,
            "exact_match": bool(em),
        }

    print(f"Loaded {len(trace_outcomes)} trace outcomes")

    # Load inspections and map to outcomes
    print(f"Loading inspections from {inspections_file}...")
    inspections = load_jsonl(inspections_file)

    inspection_outcomes = {}
    seen_ids = set()
    for ref in inspections:
        ref_id = ref["id"]
        trace_id = ref["metadata"]["trace_id"]
        if str(ref_id) in seen_ids:
            raise ValueError(f"duplicate inspection id {ref_id!r}")
        seen_ids.add(str(ref_id))
        if trace_id not in trace_outcomes:
            raise ValueError(f"inspection {ref_id!r} has no trace {trace_id!r}")
        question = ref["metadata"].get("original_question")
        if question and questions[trace_id] and question != questions[trace_id]:
            raise ValueError(
                f"inspection {ref_id!r} and trace {trace_id!r} disagree on question"
            )
        inspection_outcomes[ref_id] = trace_outcomes[trace_id]

    return inspection_outcomes


def compute_outcomes_heuristic(inspections_file: str) -> dict[str, dict]:
    """Return explicitly labeled estimates for inspections without traces."""
    return estimate_outcomes(load_jsonl(inspections_file))


def main():
    parser = argparse.ArgumentParser(
        description="Compute trajectory outcomes for inspection samples"
    )
    parser.add_argument(
        "--inspections", required=True, help="Path to inspections JSONL file"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--traces", default=None, help="Path to full_traces.jsonl")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    mode.add_argument(
        "--heuristic",
        action="store_true",
        help="Use heuristic mode (no traces file required)",
    )
    args = parser.parse_args()

    # Compute outcomes
    try:
        if args.heuristic:
            outcomes = compute_outcomes_heuristic(args.inspections)
        else:
            outcomes = compute_outcomes_from_traces(args.traces, args.inspections)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if not outcomes:
        parser.error("no inspections to score")

    # Save outcomes
    print(f"\nSaving {len(outcomes)} outcomes to {args.output}...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(outcomes, f, indent=2)

    # Print statistics
    field = "estimated_match" if args.heuristic else "exact_match"
    positives = sum(v[field] for v in outcomes.values())
    negatives = len(outcomes) - positives

    print("\n" + "=" * 60)
    print("Outcome Statistics:")
    print("=" * 60)
    print(f"  Total inspections: {len(outcomes)}")
    label = "Heuristic positives" if args.heuristic else "Exact Match (EM)"
    print(f"  {label}: {positives} ({positives / len(outcomes):.1%})")
    print(f"  Other: {negatives} ({negatives / len(outcomes):.1%})")
    print("=" * 60)


if __name__ == "__main__":
    main()
