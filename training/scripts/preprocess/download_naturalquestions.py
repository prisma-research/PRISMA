#!/usr/bin/env python3
"""
Download and preprocess Natural Questions dataset from Hugging Face.

The Natural Questions (NQ) dataset contains real user questions from Google search
paired with Wikipedia-based answers. This script downloads the dev split and converts
it to the format expected by the Prisma pipeline.

Dataset info:
- Source: google-research-datasets/natural_questions
- Dev split: 7,830 examples
- Questions with extractive short answers from Wikipedia

Output format (JSONL):
- id: unique identifier
- question: the question text
- answers: list of short answer texts (may be empty if no short answer)
- supporting_ids: empty list (no document IDs available in NQ)

Usage:
    python scripts/preprocess/download_naturalquestions.py
    python scripts/preprocess/download_naturalquestions.py --output data/naturalquestions/dev.jsonl
    python scripts/preprocess/download_naturalquestions.py --split validation --max-samples 1000
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)


def extract_short_answers(annotations: List[Dict[str, Any]]) -> List[str]:
    """
    Extract short answer texts from NQ annotations.

    Args:
        annotations: List of annotation dicts

    Returns:
        List of unique short answer texts
    """
    answers = []
    for ann in annotations:
        short_answers = ann.get('short_answers', [])
        for sa in short_answers:
            text = sa.get('text', '').strip()
            if text and text not in answers:
                answers.append(text)
    return answers


def download_and_preprocess(
    output_path: str = None,
    split: str = "validation",
    max_samples: int = None,
):
    """
    Download Natural Questions dataset and convert to pipeline format.

    Args:
        output_path: Path to save the preprocessed data
        split: Dataset split to download ('validation' for dev set)
        max_samples: Maximum number of samples to process (None = all)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library not found. Install with: pip install datasets")
        sys.exit(1)

    # Set default output path
    if output_path is None:
        output_path = os.path.join(project_root, "data/naturalquestions/dev.jsonl")
    elif not os.path.isabs(output_path):
        output_path = os.path.join(project_root, output_path)

    # Create output directory
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    print("Downloading Natural Questions dataset from Hugging Face...")
    print("Dataset: google-research-datasets/natural_questions")
    print(f"Split: {split}")
    if max_samples:
        print(f"Max samples: {max_samples}")
    print("\nNote: This is a large dataset (7,830 dev examples). Download may take time.")

    # Load dataset
    try:
        dataset = load_dataset(
            "google-research-datasets/natural_questions",
            split=split,
            trust_remote_code=True
        )
        print(f"Downloaded {len(dataset)} samples")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

    # Convert to pipeline format
    print(f"\nConverting to pipeline format...")
    processed = []
    stats = {
        'total': 0,
        'with_short_answer': 0,
        'with_long_answer_only': 0,
        'no_answer': 0,
    }

    # Determine how many samples to process
    num_samples = min(len(dataset), max_samples) if max_samples else len(dataset)

    for idx, item in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break

        stats['total'] += 1

        # Extract question text
        question_obj = item.get('question', {})
        question = question_obj.get('text', '') if isinstance(question_obj, dict) else str(question_obj)

        if not question:
            print(f"Warning: Empty question at index {idx}")
            continue

        # Extract short answers from annotations
        annotations = item.get('annotations', [])
        short_answers = extract_short_answers(annotations)

        # Check if we have long answer but no short answer
        has_long_answer = False
        if annotations:
            for ann in annotations:
                long_answer = ann.get('long_answer', {})
                if long_answer and long_answer.get('start_token', -1) >= 0:
                    has_long_answer = True
                    break

        # Track statistics
        if short_answers:
            stats['with_short_answer'] += 1
        elif has_long_answer:
            stats['with_long_answer_only'] += 1
        else:
            stats['no_answer'] += 1

        # Create record in pipeline format
        # Note: NQ ID is a string like "4851448476946069946"
        nq_id = item.get('id', str(idx))
        record = {
            'id': idx,  # Use sequential ID for consistency
            'nq_id': nq_id,  # Keep original ID for reference
            'question': question,
            'answers': short_answers,  # May be empty
            'supporting_ids': [],  # NQ doesn't have document IDs
        }
        processed.append(record)

        # Progress indicator
        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{num_samples} samples...")

    # Write output
    print(f"\nWriting {len(processed)} records to: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in processed:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    print("\nDataset statistics:")
    print(f"  Total samples: {stats['total']}")
    print(f"  With short answers: {stats['with_short_answer']} ({stats['with_short_answer']/stats['total']*100:.1f}%)")
    print(f"  With long answer only: {stats['with_long_answer_only']} ({stats['with_long_answer_only']/stats['total']*100:.1f}%)")
    print(f"  No answer: {stats['no_answer']} ({stats['no_answer']/stats['total']*100:.1f}%)")
    print(f"\nSample record:")
    if processed:
        sample = processed[0]
        print(json.dumps(sample, indent=2, ensure_ascii=False))

    print(f"\nDataset successfully saved to: {output_path}")
    print("\nNote: Natural Questions doesn't include document IDs, so supporting_ids is empty.")
    print("You'll need to use the corpus retrieval system to find relevant documents.")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Download and preprocess Natural Questions dataset"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for preprocessed data (default: data/naturalquestions/dev.jsonl)",
    )
    parser.add_argument(
        "--split",
        "-s",
        type=str,
        default="validation",
        choices=["train", "validation"],
        help="Dataset split to download (default: validation = dev set)",
    )
    parser.add_argument(
        "--max-samples",
        "-m",
        type=int,
        default=None,
        help="Maximum number of samples to process (default: all)",
    )
    args = parser.parse_args()

    download_and_preprocess(args.output, args.split, args.max_samples)


if __name__ == "__main__":
    main()
