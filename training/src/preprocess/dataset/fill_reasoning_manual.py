#!/usr/bin/env python3
"""
Fill in reasoning for planner SFT dataset using manual annotations.

This script reads manually written reasoning annotations from a text file
and applies them to the SFT dataset with blank reasoning fields.
"""

import json
import re
from pathlib import Path


def load_annotations(annotations_path: Path) -> dict:
    """Load manual annotations from file."""
    annotations = {}
    with open(annotations_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: "index: reasoning text"
            match = re.match(r'^(\d+):\s*(.+)$', line)
            if match:
                idx = int(match.group(1))
                reasoning = match.group(2)
                annotations[idx] = reasoning
    return annotations

def fill_reasoning_in_entry(entry: dict, reasoning: str) -> dict:
    """Fill reasoning in a single entry."""
    messages = entry['messages']

    # Find assistant message
    for msg in messages:
        if msg['role'] == 'assistant':
            content = msg['content']

            # Replace empty reasoning with provided one
            new_content = re.sub(
                r'<reasoning></reasoning>',
                f'<reasoning>{reasoning}</reasoning>',
                content
            )
            msg['content'] = new_content
            break

    return entry


def main():
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    input_path = project_root / "data/data_train/planner_sft/planner_sft_annotated.jsonl"
    annotations_path = project_root / "data/data_train/planner_sft/reasoning_annotations.txt"
    output_path = project_root / "data/data_train/planner_sft/planner_sft_with_reasoning.jsonl"

    print(f"Reading annotations from: {annotations_path}")
    annotations = load_annotations(annotations_path)
    print(f"Loaded {len(annotations)} annotations")

    print(f"Reading data from: {input_path}")
    entries = []
    with open(input_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            entries.append(entry)

    print(f"Processing {len(entries)} entries...")

    # Fill reasoning for each entry
    processed = []
    missing = []
    for i, entry in enumerate(entries):
        if i in annotations:
            filled = fill_reasoning_in_entry(entry, annotations[i])
            processed.append(filled)
        else:
            missing.append(i)
            processed.append(entry)  # Keep original if no annotation

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(entries)}")

    if missing:
        print(f"Warning: Missing annotations for indices: {missing[:10]}...")

    # Write output
    print(f"Writing to: {output_path}")
    with open(output_path, 'w') as f:
        for entry in processed:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print("Done!")

    # Show sample outputs
    print("\n=== Sample outputs ===")
    samples = [0, 1, 2, 50, 100, 500, 900, 999]
    for i in samples:
        if i < len(processed):
            entry = processed[i]
            print(f"\n[{i}] Q: {entry['question']}")
            for msg in entry['messages']:
                if msg['role'] == 'assistant':
                    reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', msg['content'])
                    if reasoning_match:
                        print(f"    R: {reasoning_match.group(1)}")


if __name__ == "__main__":
    main()
