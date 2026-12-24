"""Convert audited prompt, context and error_stage to ms-swift GRPO input.

Each output row contains system and user turns, gold_has_error and
gold_error_stage. Supply original_question for held-out overlap checks.
"""

import argparse
import json
from pathlib import Path


def convert_sample(sample: dict) -> dict:
    """Convert a single sample to GRPO format."""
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
    # Derive gold_has_error from error_stage
    gold_has_error = error_stage != "none"

    return {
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
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Converting: {input_path} -> {output_path}")

    # Read, convert, and write
    samples_converted = 0
    has_error_count = 0

    with (
        open(input_path, "r", encoding="utf-8") as fin,
        open(output_path, "w", encoding="utf-8") as fout,
    ):
        for line_num, line in enumerate(fin, 1):
            try:
                sample = json.loads(line)
                converted = convert_sample(sample)
                fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
                samples_converted += 1

                # Track error counts
                if converted["gold_has_error"]:
                    has_error_count += 1

            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                raise

    print("\n✅ Conversion complete!")
    print(f"   Total samples: {samples_converted}")
    print(f"   Has error: {has_error_count}")
    print(f"   No error: {samples_converted - has_error_count}")
    print(f"   Output: {output_path}")


if __name__ == "__main__":
    main()
