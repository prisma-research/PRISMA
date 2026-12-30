"""
Pipeline Dataset Generator

Converts solver test.jsonl files to pipeline evaluation format.

The pipeline format includes:
- id: Sample ID
- question: The question text
- answers: List of valid answers
- supporting_facts: List of supporting fact dicts with 'title' and 'contents'

Usage:
    python src/preprocess/dataset/pipeline_dataset_generator.py
    python src/preprocess/dataset/pipeline_dataset_generator.py --datasets musique hotpotqa two_wiki
"""

import json
import os
import re
import argparse
import sys


def convert_to_pipeline_format(input_path: str, output_path: str, dataset_name: str) -> int:
    """
    Convert solver test.jsonl to pipeline format.

    Args:
        input_path: Path to solver test.jsonl
        output_path: Path to output pipeline test.jsonl
        dataset_name: Name of the dataset

    Returns:
        Number of samples converted
    """
    samples = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue

            data = json.loads(line)

            # Extract question from user message
            user_msg = data['messages'][1]['content']
            match = re.search(r'<question>(.*?)</question>', user_msg, re.DOTALL)
            if not match or not match.group(1).strip():
                raise ValueError(f"Missing question in {dataset_name}, row {idx+1}")
            question = match.group(1).strip()

            # Create pipeline format entry
            sample = {
                'id': idx,
                'question': question,
                'answers': data.get('answers', []),
                'supporting_facts': data.get('supporting_facts', []),
            }

            samples.append(sample)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    return len(samples)


def main():
    parser = argparse.ArgumentParser(description='Convert solver test data to pipeline format')
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['musique', 'hotpotqa', 'two_wiki'],
        help='List of dataset names to convert'
    )
    args = parser.parse_args()

    # Get project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, '../../..')

    # Output directory
    pipeline_dir = os.path.join(project_root, 'data/data_conversation/pipeline')
    os.makedirs(pipeline_dir, exist_ok=True)

    print(f"{'='*60}")
    print("Converting Solver Test Data to Pipeline Format")
    print(f"{'='*60}")

    total_converted = 0

    for dataset_name in args.datasets:
        print(f"\nProcessing: {dataset_name}")

        # Input path
        input_path = os.path.join(
            project_root,
            f'data/data_conversation/{dataset_name}/test.jsonl'
        )

        if not os.path.exists(input_path):
            print(f"  Warning: {input_path} not found, skipping...")
            continue

        # Output path
        output_path = os.path.join(pipeline_dir, f'{dataset_name}_test.jsonl')

        # Convert
        count = convert_to_pipeline_format(input_path, output_path, dataset_name)
        total_converted += count

        print(f"  Converted {count} samples")
        print(f"  Output: {output_path}")

    print(f"\n{'='*60}")
    print("Conversion Complete")
    print(f"{'='*60}")
    print(f"Total samples converted: {total_converted}")
    print(f"Output directory: {pipeline_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
