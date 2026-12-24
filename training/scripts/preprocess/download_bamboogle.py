#!/usr/bin/env python3
"""
Download and preprocess Bamboogle dataset from Hugging Face.

The Bamboogle dataset is a small QA dataset (125 questions) designed for measuring
compositionality in language models. This script downloads the dataset and converts
it to the format expected by the Prisma pipeline.

Dataset fields:
- Question: The question text
- Answer: The correct answer

Output format (JSONL):
- id: unique identifier (0-124)
- question: the question text
- answers: list containing the answer (lowercased, normalized)
- supporting_ids: empty list (no document IDs available in Bamboogle)

Usage:
    python scripts/preprocess/download_bamboogle.py
    python scripts/preprocess/download_bamboogle.py --output data/bamboogle/test.jsonl
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)


def download_and_preprocess(output_path: str = None):
    """
    Download Bamboogle dataset and convert to pipeline format.

    Args:
        output_path: Path to save the preprocessed data
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: datasets library not found. Install with: pip install datasets")
        sys.exit(1)

    # Set default output path
    if output_path is None:
        output_path = os.path.join(project_root, "data/bamboogle/test.jsonl")
    elif not os.path.isabs(output_path):
        output_path = os.path.join(project_root, output_path)

    # Create output directory
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    print("Downloading Bamboogle dataset from Hugging Face...")
    print("Dataset: chiayewken/bamboogle")

    # Load dataset
    try:
        dataset = load_dataset("chiayewken/bamboogle", split="test")
        print(f"Downloaded {len(dataset)} samples")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        sys.exit(1)

    # Convert to pipeline format
    print(f"\nConverting to pipeline format...")
    processed = []

    for idx, item in enumerate(dataset):
        # Extract fields (handle both capitalized and lowercase field names)
        question = item.get("Question", item.get("question", ""))
        answer = item.get("Answer", item.get("answer", ""))

        if not question:
            print(f"Warning: Empty question at index {idx}")
            continue

        # Normalize answer (lowercase, strip whitespace)
        answer = answer.lower().strip()

        # Create record in pipeline format
        record = {
            "id": idx,
            "question": question,
            "answers": [answer] if answer else [],
            "supporting_ids": [],  # Bamboogle doesn't have document IDs
        }
        processed.append(record)

    # Write to file
    print(f"\nWriting {len(processed)} records to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        for record in processed:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nDataset statistics:")
    print(f"  Total samples: {len(processed)}")
    print(f"  With answers: {sum(1 for r in processed if r['answers'])}")
    print(f"  Without answers: {sum(1 for r in processed if not r['answers'])}")
    print(f"\nSample record:")
    if processed:
        print(json.dumps(processed[0], indent=2, ensure_ascii=False))

    print(f"\nDataset successfully saved to: {output_path}")
    print("\nNote: Bamboogle doesn't include supporting documents, so supporting_ids is empty.")
    print("You'll need to use the corpus retrieval system to find relevant documents.")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Download and preprocess Bamboogle dataset"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path for preprocessed data (default: data/bamboogle/test.jsonl)",
    )
    args = parser.parse_args()

    download_and_preprocess(args.output)


if __name__ == "__main__":
    main()
