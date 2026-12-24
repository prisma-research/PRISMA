#!/usr/bin/env python3
"""
Regenerate GRPO training data files with new system prompts.

This script reads existing GRPO training data for v1 and v3, and creates
new versions with system prompts read from the supplied UTF-8 text files.
"""

import argparse
import json
from pathlib import Path


def regenerate_grpo_file(input_path: Path, output_path: Path, new_system_prompt: str, version: str):
    """
    Regenerate a GRPO file with a new system prompt.

    Args:
        input_path: Path to the existing GRPO file
        output_path: Path to write the new GRPO file
        new_system_prompt: The new system prompt to use
        version: Version identifier (v1, v3, etc.)
    """
    print(f"\n{'='*80}")
    print(f"Regenerating {version} GRPO data")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"{'='*80}\n")

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples_processed = 0

    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line_num, line in enumerate(fin, 1):
            try:
                sample = json.loads(line)

                if sample.get("template_version", version) != version:
                    raise ValueError(f"Unexpected template version at line {line_num}")
                if sample["messages"][0]["role"] != "system":
                    raise ValueError(f"Missing system message at line {line_num}")
                sample["messages"][0]["content"] = new_system_prompt

                # Write the updated sample
                fout.write(json.dumps(sample, ensure_ascii=False) + '\n')
                samples_processed += 1

                if samples_processed % 1000 == 0:
                    print(f"Processed {samples_processed} samples...")

            except Exception as e:
                print(f"ERROR processing line {line_num}: {e}")
                raise

    print(f"\n✅ Complete! Processed {samples_processed} samples")
    print(f"   Output: {output_path}\n")

    return samples_processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-prompt", type=Path, required=True)
    parser.add_argument("--v3-prompt", type=Path, required=True)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/data_train/grpo",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    for version, source in [("v1", args.v1_prompt), ("v3", args.v3_prompt)]:
        prompt = source.read_text(encoding="utf-8").strip()
        if not prompt:
            parser.error(f"Empty prompt in {source}")
        stem = f"grpo_25000_{version}_messages"
        regenerate_grpo_file(
            args.input_dir / f"{stem}.jsonl",
            (args.output_dir or args.input_dir) / f"{stem}_new_prompt.jsonl",
            prompt,
            version,
        )


if __name__ == "__main__":
    main()
