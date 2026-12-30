#!/usr/bin/env python3
"""Combine filtered Inspector decisions into shuffled ms-swift SFT conversations."""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inspector.verify_data_format import TARGET, verify_sample
from src.qa_scoring import score_answer, unique_keys


def to_sft_format(sample: dict, include_metadata: bool = False) -> dict:
    """Keep the collected turns and optionally record their provenance."""
    result = {"messages": sample["messages"]}
    if include_metadata:
        result["metadata"] = {
            "id": sample["id"],
            "type": sample["type"],
            "trace_id": sample["metadata"]["trace_id"],
            "error_stage": sample["metadata"]["model_error_stage"],
            "quality": sample["judge_annotation"]["quality"],
            "outcome_source": sample.get("outcome_source"),
        }
    return result


def measured_success(sample: dict) -> bool:
    """Require measured outcomes and recheck them against the offline scorer."""
    outcome = sample.get("outcome", {})
    if (
        not isinstance(outcome, dict)
        or sample.get("outcome_source") != "exact_match"
        or "estimated_match" in outcome
        or not isinstance(outcome.get("exact_match"), bool)
    ):
        raise ValueError("expected a measured exact_match outcome")
    em = score_answer(outcome["final_answer"], sample["metadata"]["ground_truths"])[
        "em"
    ]
    if bool(em) != outcome["exact_match"]:
        raise ValueError("outcome disagrees with the offline scorer")
    return bool(em)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context_inspector-filtered", type=Path, required=True)
    parser.add_argument("--reasoning_inspector-filtered", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-metadata", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require-em1",
        action="store_true",
        help="Require measured outcomes and keep only good decisions with final EM=1",
    )
    args = parser.parse_args()
    rows = []
    seen = set()
    for path, allowed in (
        (args.context_inspector_filtered, {"none", "subquestion", "retrieval"}),
        (args.reasoning_inspector_filtered, {"none", "reasoning", "extraction"}),
    ):
        with path.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                try:
                    sample = json.loads(line, object_pairs_hook=unique_keys)
                    errors = verify_sample(sample, n)
                    if errors:
                        raise ValueError(errors[0])
                    stage = TARGET.fullmatch(sample["messages"][-1]["content"])[1]
                    if stage not in allowed or stage != sample.get("metadata", {}).get(
                        "model_error_stage", stage
                    ):
                        raise ValueError("inconsistent inspection stage")
                    if "id" in sample:
                        sid = str(sample["id"])
                        if sid in seen:
                            raise ValueError(f"duplicate inspection id {sid!r}")
                        seen.add(sid)
                    if args.require_em1 and (
                        not measured_success(sample)
                        or sample["judge_annotation"]["quality"] != "good"
                    ):
                        continue
                    rows.append(to_sft_format(sample, args.include_metadata))
                except (KeyError, ValueError) as exc:
                    parser.error(f"{path}:{n} {exc}")
    if not rows:
        parser.error("no eligible SFT conversations")
    random.Random(args.seed).shuffle(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print(f"Saved {len(rows)} SFT conversations to {args.output}")


if __name__ == "__main__":
    main()
