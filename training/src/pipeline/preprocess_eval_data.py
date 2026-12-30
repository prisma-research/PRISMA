#!/usr/bin/env python3
"""
Preprocess evaluation data for pipeline evaluation.

Extracts only the fields needed for pipeline evaluation:
- id: unique identifier
- question: the original question
- answers: list of acceptable answers
- supporting_ids: ground truth document IDs (for retrieval evaluation)

Usage:
    python src/pipeline/preprocess_eval_data.py
    python src/pipeline/preprocess_eval_data.py --config pipeline/eval
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.utils import load_config


def extract_question_from_messages(messages: list) -> str:
    """
    Extract question from the messages list.

    The question is typically in the user message wrapped in <question> tags.
    """
    for msg in messages:
        if msg.get('role') == 'user':
            content = msg.get('content', '')
            # Try to extract from XML tags
            match = re.search(r'<question>(.*?)</question>', content, re.DOTALL)
            if match:
                return match.group(1).strip()
            # Fallback: return the content before <documents>
            if '<documents>' in content:
                return content.split('<documents>')[0].strip()
            return content.strip()
    return ''


def process_file(input_path: str, output_path: str) -> dict:
    """
    Process the input file and create a simplified output for pipeline evaluation.

    Returns:
        Statistics dictionary
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = []
    stats = {
        'total': 0,
        'with_question': 0,
        'with_answers': 0,
        'with_supporting_ids': 0,
    }

    with open(input_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue

            item = json.loads(line)
            stats['total'] += 1

            # Extract question
            question = ''
            if 'question' in item:
                question = item['question']
            elif 'messages' in item:
                question = extract_question_from_messages(item['messages'])

            if question:
                stats['with_question'] += 1

            # Get answers
            answers = item.get('answers', item.get('answer_labels', []))
            if answers:
                stats['with_answers'] += 1

            # Get supporting IDs for retrieval evaluation
            supporting_ids = item.get('supporting_ids', [])
            if supporting_ids:
                stats['with_supporting_ids'] += 1

            # Create simplified record
            processed.append({
                'id': idx,
                'question': question,
                'answers': answers,
                'supporting_ids': supporting_ids,
                'supporting_facts': item.get('supporting_facts', []),
            })

    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in processed:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    return stats


def main():
    parser = argparse.ArgumentParser(description='Preprocess evaluation data for pipeline')
    parser.add_argument('--config', '-c', type=str, default='pipeline/eval',
                        help='Config file name (without .yaml extension)')
    parser.add_argument('--input', '-i', type=str, default=None,
                        help='Override input file path')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Override output file path')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if not config:
        print(f"Error: Could not load config '{args.config}'")
        sys.exit(1)

    # Get paths from config or args
    input_path = args.input or config.get('source_dataset')
    output_path = args.output or config.get('eval_dataset')

    if not input_path:
        print("Error: No input path specified (use --input or set source_dataset in config)")
        sys.exit(1)
    if not output_path:
        print("Error: No output path specified (use --output or set eval_dataset in config)")
        sys.exit(1)

    # Make paths absolute
    if not os.path.isabs(input_path):
        input_path = os.path.join(project_root, input_path)
    if not os.path.isabs(output_path):
        output_path = os.path.join(project_root, output_path)

    print(f"Processing: {input_path}")
    print(f"Output: {output_path}")

    stats = process_file(input_path, output_path)

    print(f"\nStatistics:")
    print(f"  Total samples: {stats['total']}")
    print(f"  With question: {stats['with_question']}")
    print(f"  With answers: {stats['with_answers']}")
    print(f"  With supporting_ids: {stats['with_supporting_ids']}")
    print(f"\nOutput written to: {output_path}")


if __name__ == '__main__':
    main()
