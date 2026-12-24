#!/usr/bin/env python3
"""
Fill in reasoning for planner SFT dataset.

This script reads the dataset with blank reasoning and fills in concise
reasoning based on the question structure and subquestions.

The reasoning describes the decomposition strategy concisely.
"""

import json
import re
from pathlib import Path


def get_verb_phrase(subq: str) -> str:
    """Extract a verb phrase describing what the subquestion asks."""
    subq_lower = subq.lower().strip()
    subq_clean = re.sub(r'\[answer_\d+\]', 'X', subq_lower)

    # Specific patterns with custom verb phrases
    patterns = [
        # Location - be specific about what location
        (r'(in )?which country', 'identify the country'),
        (r'(in )?which state', 'identify the state'),
        (r'(in )?which city', 'identify the city'),
        (r'where .* located', 'find the location'),
        (r'where .* born', 'find the birthplace'),
        (r'where .* die', 'find the death place'),
        (r'where .* live', 'find the residence'),

        # People - be specific about role
        (r'who (directed|was the director)', 'identify the director'),
        (r'who (wrote|was the author|is the author)', 'identify the author'),
        (r'who (created|was the creator|is the creator)', 'identify the creator'),
        (r'who (performed|was the performer|is the performer)', 'identify the performer'),
        (r'who (composed|was the composer)', 'identify the composer'),
        (r'who (founded|was the founder)', 'identify the founder'),
        (r'who (invented|was the inventor)', 'identify the inventor'),
        (r'who (produced|was the producer)', 'identify the producer'),
        (r'who (painted|was the painter)', 'identify the painter'),
        (r'who (designed|was the designer)', 'identify the designer'),
        (r'who (signed|was a signer)', 'identify the signer'),
        (r'who (won|was the winner)', 'identify the winner'),
        (r'who (played|was the player)', 'identify the player'),
        (r'who is the spouse', 'find the spouse'),
        (r'who is the (wife|husband)', 'find the spouse'),
        (r'who (are|is) the (child|children|son|daughter)', 'find the children'),
        (r'who (are|is) the (parent|mother|father)', 'find the parent'),
        (r'who (is|was|are|were) ', 'identify the person'),

        # Time
        (r'when .* born', 'find the birth date'),
        (r'when .* die', 'find the death date'),
        (r'when .* (release|publish|open|start|begin|found|establish)', 'find the date'),
        (r'when did', 'find the time'),
        (r'what year', 'find the year'),
        (r'what date', 'find the date'),

        # Attributes
        (r'what is the capital', 'find the capital'),
        (r'what is the population', 'find the population'),
        (r'what is the (highest|lowest|largest|smallest)', 'find the superlative'),
        (r'what language', 'identify the language'),
        (r'what currency', 'identify the currency'),
        (r'what nationality', 'identify the nationality'),
        (r'what genre', 'identify the genre'),

        # Naming/etymology
        (r'named after', 'find what it was named after'),
        (r'what .* called', 'find the name'),

        # Membership/affiliation
        (r'(part|member) of', 'find the affiliation'),
        (r'what (team|group|band|organization|company)', 'identify the organization'),
        (r'what (school|university|college)', 'identify the institution'),

        # Works
        (r'what (film|movie|book|song|album)', 'identify the work'),

        # General fallbacks
        (r'^what', 'find the answer'),
        (r'^how', 'determine the answer'),
    ]

    for pattern, phrase in patterns:
        if re.search(pattern, subq_clean):
            return phrase

    return 'answer'


def generate_reasoning(question: str, subquestions: list) -> str:
    """
    Generate concise reasoning based on question and subquestions.

    The reasoning should be ~0.6-1.0x the question word count.
    """
    num_subqs = len(subquestions)

    if num_subqs == 0:
        return "Decompose into steps."

    # Get verb phrases for each subquestion
    verbs = [get_verb_phrase(sq) for sq in subquestions]

    # Build reasoning - keep it concise
    if num_subqs == 1:
        return f"Directly {verbs[0]}."
    elif num_subqs == 2:
        return f"First {verbs[0]}, then {verbs[1]}."
    elif num_subqs == 3:
        return f"First {verbs[0]}, then {verbs[1]}, finally {verbs[2]}."
    elif num_subqs == 4:
        return f"First {verbs[0]}, then {verbs[1]}, next {verbs[2]}, finally {verbs[3]}."
    else:
        return f"Decompose into {num_subqs} sequential steps building on each answer."


def extract_subquestions_from_content(content: str) -> list:
    """Extract subquestions from assistant content."""
    matches = re.findall(r'<subquestion>(.*?)</subquestion>', content, re.DOTALL)
    return [m.strip() for m in matches]


def fill_reasoning_in_entry(entry: dict) -> dict:
    """Fill reasoning in a single entry."""
    messages = entry['messages']
    question = entry['question']

    # Find assistant message
    for msg in messages:
        if msg['role'] == 'assistant':
            content = msg['content']

            # Extract subquestions
            subquestions = extract_subquestions_from_content(content)

            # Generate reasoning
            reasoning = generate_reasoning(question, subquestions)

            # Replace empty reasoning with generated one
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
    output_path = project_root / "data/data_train/planner_sft/planner_sft_with_reasoning.jsonl"

    print(f"Reading from: {input_path}")

    entries = []
    with open(input_path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            entries.append(entry)

    print(f"Processing {len(entries)} entries...")

    # Fill reasoning for each entry
    processed = []
    for i, entry in enumerate(entries):
        filled = fill_reasoning_in_entry(entry)
        processed.append(filled)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(entries)}")

    # Write output
    print(f"Writing to: {output_path}")
    with open(output_path, 'w') as f:
        for entry in processed:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print("Done!")

    # Show sample outputs
    print("\n=== Sample outputs (showing variety) ===")
    samples = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 100, 200, 500]
    for i in samples:
        if i < len(processed):
            entry = processed[i]
            print(f"\n[{i}] Q: {entry['question']}")
            for msg in entry['messages']:
                if msg['role'] == 'assistant':
                    reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', msg['content'])
                    subqs = extract_subquestions_from_content(msg['content'])
                    if reasoning_match:
                        print(f"    R: {reasoning_match.group(1)}")
                    print(f"    Subqs: {subqs}")


if __name__ == "__main__":
    main()
