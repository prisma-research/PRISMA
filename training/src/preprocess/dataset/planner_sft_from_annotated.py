#!/usr/bin/env python3
"""
Convert annotated subquestions dataset to planner SFT format.

This script transforms the annotated dataset with gold subquestions into
MS-Swift SFT training format. The <reasoning> tags are left blank for
manual annotation.

Input format (from annotation):
{
    "id": "2hop__269805_135710",
    "question": "What is the country where Nissedal is located named after?",
    "subquestions": [
        {"question": "In which country is Nissedal located?", "answer": "Norway"},
        {"question": "What was Norway named after?", "answer": "north"}
    ],
    ...
}

Output format (MS-Swift SFT):
{
    "messages": [
        {"role": "system", "content": "<planner system prompt>"},
        {"role": "user", "content": "<question>...</question>"},
        {"role": "assistant", "content": "<reasoning></reasoning>\n<subquestions>...</subquestions>"}
    ],
    "id": "...",
    "question": "..."
}

Usage:
    python src/preprocess/dataset/planner_sft_from_annotated.py
"""

import json
import re
import os
import sys
from pathlib import Path

# Add project root to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.preprocess.prompts.planner import PlannerPrompt


def inject_answer_placeholders(subquestions: list) -> list:
    """
    Transform subquestions to use [ANSWER_X] placeholders.

    For each subquestion (after first), check if previous answers
    appear in the text and replace with [ANSWER_N].

    Args:
        subquestions: List of {"question": str, "answer": str} dicts

    Returns:
        List of transformed question strings with [ANSWER_X] placeholders
    """
    result = []
    answers = []  # Track answers from previous subquestions

    for i, sq in enumerate(subquestions):
        question_text = sq["question"]

        # For subquestions after the first, inject placeholders
        if i > 0:
            for j, prev_answer in enumerate(answers):
                # Skip very short answers that might cause false matches
                if len(prev_answer) < 2:
                    continue
                # Case-insensitive replacement
                if prev_answer.lower() in question_text.lower():
                    # Find and replace (case-insensitive)
                    pattern = re.compile(re.escape(prev_answer), re.IGNORECASE)
                    question_text = pattern.sub(f"[ANSWER_{j+1}]", question_text)

        result.append(question_text)
        answers.append(sq["answer"])

    return result


def convert_to_sft_format(entry: dict, system_prompt: str) -> dict:
    """
    Convert single annotated entry to SFT format.

    Args:
        entry: Annotated entry with question and subquestions
        system_prompt: Planner system prompt

    Returns:
        MS-Swift SFT format dict
    """
    # Inject [ANSWER_X] placeholders
    transformed_subquestions = inject_answer_placeholders(entry["subquestions"])

    # Build assistant response with blank reasoning
    subq_xml = "\n".join(f"<subquestion>{sq}</subquestion>" for sq in transformed_subquestions)
    assistant_content = f"<reasoning></reasoning>\n<subquestions>\n{subq_xml}\n</subquestions>"

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<question>{entry['question']}</question>"},
            {"role": "assistant", "content": assistant_content}
        ],
        "id": entry["id"],
        "question": entry["question"]
    }


def main():
    # Paths
    input_path = project_root / "data/data_conversation/single_hop_musique/subquestions_annotated_1_1000_complete.jsonl"
    output_dir = project_root / "data/data_train/planner_sft"
    output_path = output_dir / "planner_sft_annotated.jsonl"

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get planner system prompt
    planner_prompt = PlannerPrompt()
    system_prompt = planner_prompt.get_system_prompt()

    # Load and convert
    print(f"Loading annotated dataset from: {input_path}")
    converted = []

    with open(input_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            sft_entry = convert_to_sft_format(entry, system_prompt)
            converted.append(sft_entry)

    # Save output
    print(f"Writing {len(converted)} entries to: {output_path}")
    with open(output_path, 'w') as f:
        for entry in converted:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"Done! Dataset saved to: {output_path}")
    print(f"\nNext steps:")
    print(f"1. Open {output_path} and fill in the <reasoning></reasoning> sections")
    print(f"2. Keep reasoning concise (~0.6-1.0x question word count)")
    print(f"3. Update cfg/planner/sft.yaml dataset path")
    print(f"4. Run ./scripts/planner/sft.sh to train")


if __name__ == "__main__":
    main()
