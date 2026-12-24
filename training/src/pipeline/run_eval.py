#!/usr/bin/env python3
"""
Pipeline Evaluation: Evaluate pipeline results

Evaluates pipeline output from run_pipeline.py:
- Planner quality (format + 4-dimension LLM judge)
- Final answer accuracy (EM + F1)

Usage:
    python src/pipeline/run_eval.py
    python src/pipeline/run_eval.py --input "$RUN_DIR"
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

from src.eval.pipeline_eval import PipelineEvaluator


def find_latest_pipeline_output(base_dir: str = None) -> str:
    """
    Find the most recent pipeline output directory.

    Args:
        base_dir: Base directory for pipeline outputs

    Returns:
        Path to the latest output directory
    """
    if base_dir is None:
        base_dir = os.path.join(project_root, "data/output/pipeline")

    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Pipeline output directory not found: {base_dir}")

    # List all timestamp directories
    dirs = []
    for name in os.listdir(base_dir):
        dir_path = os.path.join(base_dir, name)
        if os.path.isdir(dir_path):
            results_file = os.path.join(dir_path, "results.jsonl")
            if os.path.exists(results_file):
                dirs.append((name, dir_path))

    if not dirs:
        raise FileNotFoundError(f"No pipeline results found in {base_dir}")

    # Sort by timestamp (directory name) and return the latest
    dirs.sort(key=lambda x: x[0], reverse=True)
    return dirs[0][1]


def load_results(input_dir: str) -> list:
    """
    Load pipeline results from JSONL file.

    Args:
        input_dir: Directory containing results.jsonl

    Returns:
        List of result dictionaries
    """
    results_path = os.path.join(input_dir, "results.jsonl")
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")

    results = []
    with open(results_path, 'r') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    return results


def main():
    parser = argparse.ArgumentParser(description="Pipeline Evaluation")
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to pipeline output directory (defaults to latest)"
    )
    parser.add_argument(
        "--use-batch-judge",
        action="store_true",
        default=True,
        help="Use batch judge evaluation (default: True)"
    )
    parser.add_argument(
        "--no-batch-judge",
        action="store_true",
        help="Disable batch judge evaluation"
    )
    args = parser.parse_args()

    # Find input directory
    if args.input:
        input_dir = args.input
        if not os.path.isabs(input_dir):
            input_dir = os.path.join(project_root, input_dir)
    else:
        print("No input directory specified, finding latest pipeline output...")
        input_dir = find_latest_pipeline_output()

    print(f"Evaluating pipeline results from: {input_dir}")

    # Load results
    results = load_results(input_dir)
    print(f"Loaded {len(results)} samples")

    # Create evaluator and run evaluation
    evaluator = PipelineEvaluator()

    config = {
        'use_batch_judge': not args.no_batch_judge
    }

    print(f"\n{'='*60}")
    print("Running evaluation...")
    print(f"{'='*60}")

    eval_results = evaluator.evaluate_predictions(results, config=config)

    # Print and save results
    evaluator.print_summary(eval_results['summary'])
    evaluator.save_evaluation(eval_results, input_dir)

    print(f"\nEvaluation complete!")
    print(f"Output directory: {input_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
