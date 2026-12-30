"""Convert audited Inspector decisions into GRPO training JSONL records.

Each converted record includes `messages` (system and user turns),
`gold_has_error`, and `gold_error_stage`. When `id` and `phase` are supplied
(or inferred in CLI mode), the output is directly compatible with the released
Inspector GRPO launcher (`scripts/inspector/grpo.sh`). Supply
`original_question` for held-out overlap checks.
"""

import argparse
import json
from pathlib import Path
from typing import Optional

VALID_BY_PHASE = {
    "ref1": {"none", "subquestion", "retrieval"},
    "plan_retrieval": {"none", "subquestion", "retrieval"},
    "ref2": {"none", "reasoning", "extraction"},
    "execution": {"none", "reasoning", "extraction"},
}

PHASE_ALIASES = {
    "ref1": "ref1",
    "plan_retrieval": "plan_retrieval",
    "context_inspector": "ref1",
    "context": "ref1",
    "ref2": "ref2",
    "execution": "execution",
    "reasoning_inspector": "ref2",
    "reasoning": "ref2",
}

STAGE_TO_PHASE = {
    "subquestion": "ref1",
    "retrieval": "ref1",
    "reasoning": "ref2",
    "extraction": "ref2",
}


def resolve_phase(
    sample: dict,
    error_stage: str,
    default_phase: Optional[str] = None,
) -> Optional[str]:
    """Resolve and validate the inspection phase against `error_stage`."""
    raw = (
        sample.get("phase")
        or sample.get("reflection_type")
        or sample.get("type")
        or default_phase
    )
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Invalid phase value: {raw!r}")
        normalized = PHASE_ALIASES.get(raw.strip().lower())
        if normalized is None:
            raise ValueError(f"Unknown inspection phase: {raw!r}")
        if error_stage not in VALID_BY_PHASE[normalized]:
            raise ValueError(
                f"Stage {error_stage!r} is incompatible with phase {normalized!r}"
            )
        return normalized
    return STAGE_TO_PHASE.get(error_stage)


def convert_sample(
    sample: dict,
    *,
    default_id: Optional[str] = None,
    default_phase: Optional[str] = None,
    require_grpo_fields: bool = False,
) -> dict:
    """Convert a single audited sample to GRPO format."""
    prompt = sample["prompt"]
    context = sample["context"]
    error_stage = sample["error_stage"]

    if error_stage not in {
        "none",
        "subquestion",
        "retrieval",
        "reasoning",
        "extraction",
    }:
        raise ValueError(f"Invalid teacher stage: {error_stage!r}")

    raw_id = sample.get("id")
    if raw_id is not None:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"Invalid sample id: {raw_id!r}")
        sample_id: Optional[str] = raw_id.strip()
    else:
        sample_id = default_id

    phase = resolve_phase(sample, error_stage, default_phase=default_phase)
    if require_grpo_fields:
        if not sample_id:
            raise ValueError("Missing nonempty string id required for GRPO training")
        if not phase:
            raise ValueError(
                "Missing phase for error_stage='none'; supply `phase` in input "
                "or pass --default-phase"
            )

    gold_has_error = error_stage != "none"

    record = {
        **({"id": sample_id} if sample_id is not None else {}),
        **({"phase": phase} if phase is not None else {}),
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": context},
        ],
        **(
            {"original_question": sample["original_question"]}
            if sample.get("original_question")
            else {}
        ),
        "gold_has_error": gold_has_error,
        "gold_error_stage": error_stage,
    }
    return record


def main():
    parser = argparse.ArgumentParser(
        description="Convert inspector data to GRPO format"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/data_train/inspector/audited.jsonl",
        help="Input JSONL file path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/data_train/inspector/inspector_grpo_train.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--default-phase",
        type=str,
        choices=sorted(PHASE_ALIASES),
        default=None,
        help="Fallback phase when an input record omits phase/type",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Converting: {input_path} -> {output_path}")

    samples_converted = 0
    has_error_count = 0
    seen_ids: set[str] = set()

    with (
        open(input_path, "r", encoding="utf-8") as fin,
        open(output_path, "w", encoding="utf-8") as fout,
    ):
        for line_num, line in enumerate(fin, 1):
            try:
                sample = json.loads(line)
                converted = convert_sample(
                    sample,
                    default_id=f"sample_{line_num:06d}",
                    default_phase=args.default_phase,
                    require_grpo_fields=True,
                )
                sample_id = converted["id"]
                if sample_id in seen_ids:
                    raise ValueError(f"Duplicate sample id: {sample_id!r}")
                seen_ids.add(sample_id)
                fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
                samples_converted += 1

                if converted["gold_has_error"]:
                    has_error_count += 1

            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                raise

    print("\nConversion complete.")
    print(f"   Total samples: {samples_converted}")
    print(f"   Has error: {has_error_count}")
    print(f"   No error: {samples_converted - has_error_count}")
    print(f"   Output: {output_path}")


if __name__ == "__main__":
    main()
