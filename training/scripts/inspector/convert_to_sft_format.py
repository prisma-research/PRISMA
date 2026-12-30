"""Convert audited prompt, context, error_stage and reason to SFT turns.

The output contains decisions without any trajectory filtering. To prepare
the measured EM=1 preset, use run_full_pipeline.sh on collected traces.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inspector.verify_data_format import verify_sample
from src.qa_scoring import unique_keys


def construct_assistant_response(error_stage: str, reason: str) -> str:
    """Construct simplified XML assistant response."""
    if error_stage not in {
        "none",
        "subquestion",
        "retrieval",
        "reasoning",
        "extraction",
    }:
        raise ValueError(f"Invalid teacher stage: {error_stage!r}")
    if error_stage == "none":
        explanation = "OK"
    elif not isinstance(reason, str) or not reason.strip():
        raise ValueError("An error decision needs an explanation")
    else:
        explanation = reason.strip()

    return f"""<error_stage>{error_stage}</error_stage>
<explanation>{explanation}</explanation>"""


def convert_sample(sample: dict) -> dict:
    """Convert a single sample to SFT format."""
    prompt = sample["prompt"]
    context = sample["context"]
    error_stage = sample["error_stage"]
    reason = sample.get("reason", "")

    assistant_response = construct_assistant_response(error_stage, reason)

    return {
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": context},
            {"role": "assistant", "content": assistant_response},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Convert inspector data to SFT format")
    parser.add_argument(
        "--input",
        type=str,
        default="data/data_train/inspector/audited.jsonl",
        help="Input JSONL file path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/data_train/inspector/inspector_sft_train.jsonl",
        help="Output JSONL file path",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    rows = []
    with input_path.open(encoding="utf-8-sig") as source:
        for n, line in enumerate(source, 1):
            try:
                row = convert_sample(json.loads(line, object_pairs_hook=unique_keys))
                errors = verify_sample(row, n)
                if errors:
                    raise ValueError(errors[0])
                rows.append(row)
            except (KeyError, ValueError) as exc:
                parser.error(f"{input_path}:{n} {exc}")
    if not rows:
        parser.error("empty input")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as dest:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=dest)
    print(f"Saved {len(rows)} SFT conversations to {output_path}")


if __name__ == "__main__":
    main()
