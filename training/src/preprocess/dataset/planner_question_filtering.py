#!/usr/bin/env python3
"""
Planner Question Filtering Script

Evaluates base model on planner GRPO training dataset and filters questions
based on judge evaluation results.

Filtering Logic:
- Failure cases (KEEP ~80%): 3 or 4 dimensions with score=0
- Success cases (KEEP ~20%): 0 or 1 dimensions with score=0
- Middle cases (REMOVE): exactly 2 dimensions failed

Usage:
    python src/preprocess/dataset/planner_question_filtering.py                    # Uses default config
    python src/preprocess/dataset/planner_question_filtering.py --config custom    # Uses custom config
"""

import os
import sys
import json
import re
import argparse
import random
from pathlib import Path
from typing import List, Dict, Tuple, Any

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, project_root)

from src.utils import load_config, setup_training_env

# V2 judge dimensions
V2_DIMENSIONS = ['qualifiers_preservation', 'entity_boxing', 'disambiguation', 'decomposition_logic']


def parse_args():
    parser = argparse.ArgumentParser(description="Planner Question Filtering")
    parser.add_argument(
        "--config",
        type=str,
        default="planner/filtering",
        help="Config file name (without .yaml extension). Default: planner/filtering"
    )
    return parser.parse_args()


def extract_question_from_item(item: Dict) -> str:
    """Extract question text from dataset item."""
    question = item.get('question', '')
    if not question and 'messages' in item and len(item['messages']) > 1:
        user_content = item['messages'][1].get('content', '')
        q_match = re.search(r'<question>(.*?)</question>', user_content, re.DOTALL)
        if q_match:
            question = q_match.group(1).strip()
    return question


def load_dataset(dataset_path: str) -> List[Dict]:
    """Load JSONL dataset."""
    data = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def count_failed_dimensions(scores: Dict) -> int:
    """
    Count how many dimensions have score=0.

    Args:
        scores: Dictionary with dimension scores

    Returns:
        Number of failed dimensions (0-4)
    """
    failed = 0
    for dim in V2_DIMENSIONS:
        score = scores.get(dim, 0)
        if score == 0:
            failed += 1
    return failed


def categorize_sample(failed_count: int) -> str:
    """
    Categorize sample based on number of failed dimensions.

    Args:
        failed_count: Number of dimensions with score=0

    Returns:
        Category: 'failure', 'success', or 'middle'
    """
    if failed_count >= 3:
        return 'failure'
    elif failed_count <= 1:
        return 'success'
    else:
        return 'middle'


class QuestionFilter:
    """Handles evaluation and filtering of planner GRPO training data."""

    def __init__(self, config_name: str):
        self.config_name = config_name
        self.config = None
        self.project_root = project_root

    def setup(self):
        """Setup environment and load config."""
        setup_training_env(self.project_root)

        # Disable HuggingFace datasets caching
        from datasets import disable_caching
        disable_caching()

        # Load config
        self.config = load_config(self.config_name)
        if not self.config:
            raise ValueError(f"Failed to load config: {self.config_name}")

        print(f"\n{'='*80}")
        print("Configuration Loaded")
        print(f"{'='*80}")
        print(f"Model: {self.config.get('model')}")
        print(f"Dataset: {self.config.get('val_dataset')}")
        print(f"Output dir: {self.config.get('output_dir')}")
        print(f"Filtered output: {self.config.get('filtered_output')}")
        print(f"Judge model: {self.config.get('judge_model')}")
        print(f"Failure ratio: {self.config.get('failure_ratio', 0.8)}")
        print(f"{'='*80}\n")

    def run_inference(self) -> str:
        """
        Run inference using swift.llm.infer_main().

        Returns:
            Path to predictions file
        """
        from swift.llm import infer_main, InferArguments

        # Prepare config for InferArguments
        infer_config = dict(self.config)

        # Create output directory
        output_dir = os.path.join(self.project_root, infer_config.get('output_dir', 'data/output/planner_filtering'))
        os.makedirs(output_dir, exist_ok=True)

        # Set result path
        result_path = os.path.join(output_dir, 'predictions.jsonl')
        infer_config['result_path'] = result_path

        # Make dataset path absolute
        val_dataset = infer_config.get('val_dataset')
        if val_dataset and not os.path.isabs(val_dataset):
            infer_config['val_dataset'] = os.path.join(self.project_root, val_dataset)

        # Handle tensor parallelism auto-detection
        if infer_config.get('vllm_tensor_parallel_size') == -1:
            import torch
            if torch.cuda.is_available():
                num_gpus = torch.cuda.device_count()
                infer_config['vllm_tensor_parallel_size'] = num_gpus
                print(f"Auto-detected {num_gpus} GPUs for tensor parallelism")

        # Remove custom parameters not in InferArguments
        custom_params = ['output_dir', 'filtered_output', 'judge_model', 'use_batch_judge',
                        'batch_eval_workers', 'failure_ratio']
        for param in custom_params:
            infer_config.pop(param, None)

        # Disable cache
        infer_config['load_from_cache_file'] = False

        print(f"\n{'='*80}")
        print("Starting Inference")
        print(f"{'='*80}")
        print(f"Result path: {result_path}")
        print(f"{'='*80}\n")

        # Create InferArguments and run
        args = InferArguments(**infer_config)
        infer_main(args)

        return result_path

    def evaluate_with_judge(self, predictions: List[str], questions: List[str]) -> List[Dict]:
        """
        Evaluate predictions using the LLM judge.

        Args:
            predictions: List of model predictions
            questions: List of original questions

        Returns:
            List of score dictionaries with all dimension scores
        """
        from src.eval.rewards.planner_rewards import (
            _call_llm_judge_batch,
            set_judge_model,
            set_batch_reward_workers
        )

        # Configure judge
        judge_model = self.config.get('judge_model', 'Qwen3-30B-A3B-Instruct-2507')
        set_judge_model(judge_model)

        batch_workers = self.config.get('batch_eval_workers', 16)
        set_batch_reward_workers(batch_workers)

        print(f"\n{'='*80}")
        print("Starting Judge Evaluation")
        print(f"{'='*80}")
        print(f"Judge model: {judge_model}")
        print(f"Batch workers: {batch_workers}")
        print(f"Total samples: {len(predictions)}")
        print(f"{'='*80}\n")

        # Batch evaluate
        items = list(zip(questions, predictions))
        results = _call_llm_judge_batch(items, dimension=None)

        print(f"Judge evaluation completed for {len(results)} samples")

        return results

    def categorize_samples(self, eval_results: List[Dict]) -> Dict[str, List[int]]:
        """
        Categorize samples based on evaluation results.

        Args:
            eval_results: List of evaluation score dictionaries

        Returns:
            Dictionary mapping category to list of indices
        """
        categories = {
            'failure': [],
            'success': [],
            'middle': []
        }

        for i, scores in enumerate(eval_results):
            failed_count = count_failed_dimensions(scores)
            category = categorize_sample(failed_count)
            categories[category].append(i)

        print(f"\n{'='*80}")
        print("Sample Categorization")
        print(f"{'='*80}")
        print(f"Failure cases (3-4 dims failed): {len(categories['failure'])}")
        print(f"Success cases (0-1 dims failed): {len(categories['success'])}")
        print(f"Middle cases (2 dims failed): {len(categories['middle'])} (to be removed)")
        print(f"{'='*80}\n")

        return categories

    def filter_and_balance(self, dataset: List[Dict], categories: Dict[str, List[int]],
                          eval_results: List[Dict]) -> Tuple[List[Dict], List[int]]:
        """
        Filter and balance the dataset.

        Args:
            dataset: Original dataset
            categories: Dictionary mapping category to indices
            eval_results: Evaluation results for all samples

        Returns:
            Tuple of (filtered dataset items, kept indices)
        """
        target_ratio = self.config.get('failure_ratio', 0.8)

        failures = categories['failure']
        successes = categories['success']

        # Calculate how many successes to keep for target ratio
        # If ratio is 0.8, then successes = failures * (1-0.8) / 0.8 = failures * 0.25
        if target_ratio >= 1.0:
            target_successes = 0
        else:
            target_successes = int(len(failures) * (1 - target_ratio) / target_ratio)

        # Sample successes if we have more than needed
        if len(successes) > target_successes:
            random.seed(self.config.get('seed', 42))
            sampled_successes = random.sample(successes, target_successes)
        else:
            sampled_successes = successes

        # Combine and get final dataset
        kept_indices = sorted(set(failures) | set(sampled_successes))
        filtered_data = [dataset[i] for i in kept_indices]

        actual_failures = len([i for i in kept_indices if i in failures])
        actual_successes = len([i for i in kept_indices if i in set(sampled_successes)])
        actual_ratio = actual_failures / len(kept_indices) if kept_indices else 0

        print(f"\n{'='*80}")
        print("Filtering Results")
        print(f"{'='*80}")
        print(f"Target ratio (failures): {target_ratio:.1%}")
        print(f"Target successes: {target_successes}")
        print(f"Actual failures kept: {actual_failures}")
        print(f"Actual successes kept: {actual_successes}")
        print(f"Actual ratio: {actual_ratio:.1%}")
        print(f"Total kept: {len(filtered_data)}")
        print(f"Total removed: {len(dataset) - len(filtered_data)}")
        print(f"{'='*80}\n")

        return filtered_data, kept_indices

    def save_all_results(self, dataset: List[Dict], predictions: List[Dict],
                        eval_results: List[Dict], categories: Dict[str, List[int]]):
        """
        Save all evaluation results to output directory.

        Args:
            dataset: Original dataset
            predictions: Prediction results
            eval_results: Judge evaluation results
            categories: Sample categories
        """
        output_dir = os.path.join(self.project_root, self.config.get('output_dir', 'data/output/planner_filtering'))
        os.makedirs(output_dir, exist_ok=True)

        # Create results file with all information
        all_results_path = os.path.join(output_dir, 'all_results.jsonl')

        # Build category lookup
        category_lookup = {}
        for cat, indices in categories.items():
            for idx in indices:
                category_lookup[idx] = cat

        with open(all_results_path, 'w', encoding='utf-8') as f:
            for i, (data_item, pred_item, scores) in enumerate(zip(dataset, predictions, eval_results)):
                question = extract_question_from_item(data_item)
                prediction = pred_item.get('response', '')
                failed_count = count_failed_dimensions(scores)

                result = {
                    'id': i,
                    'question': question,
                    'prediction': prediction,
                    'scores': {
                        'qualifiers_preservation': scores.get('qualifiers_preservation', 0),
                        'entity_boxing': scores.get('entity_boxing', 0),
                        'disambiguation': scores.get('disambiguation', 0),
                        'decomposition_logic': scores.get('decomposition_logic', 0),
                        'subquestion_quality': scores.get('subquestion_quality', 0),
                    },
                    'failed_dimensions': failed_count,
                    'category': category_lookup.get(i, 'unknown'),
                    'original_data': data_item
                }
                f.write(json.dumps(result, ensure_ascii=False) + '\n')

        print(f"All results saved to: {all_results_path}")

        # Save summary
        summary = {
            'total_samples': len(dataset),
            'failure_count': len(categories['failure']),
            'success_count': len(categories['success']),
            'middle_count': len(categories['middle']),
            'failure_ratio': len(categories['failure']) / len(dataset) if dataset else 0,
            'avg_scores': {
                dim: sum(r.get(dim, 0) for r in eval_results) / len(eval_results) if eval_results else 0
                for dim in V2_DIMENSIONS
            }
        }

        summary_path = os.path.join(output_dir, 'evaluation_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)

        print(f"Summary saved to: {summary_path}")

    def save_filtered_dataset(self, filtered_data: List[Dict]):
        """
        Save filtered dataset in original format.

        Args:
            filtered_data: Filtered dataset items
        """
        filtered_output = self.config.get(
            'filtered_output',
            'data/data_train/planner_grpo/planner_grpo_train_filtered.jsonl'
        )
        if not os.path.isabs(filtered_output):
            filtered_output = os.path.join(self.project_root, filtered_output)

        # Ensure directory exists
        os.makedirs(os.path.dirname(filtered_output), exist_ok=True)

        with open(filtered_output, 'w', encoding='utf-8') as f:
            for item in filtered_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"\nFiltered dataset saved to: {filtered_output}")
        print(f"Total samples: {len(filtered_data)}")

    def run(self):
        """Main entry point."""
        # Setup
        self.setup()

        # Load original dataset
        val_dataset = self.config.get('val_dataset')
        if not os.path.isabs(val_dataset):
            val_dataset = os.path.join(self.project_root, val_dataset)
        dataset = load_dataset(val_dataset)
        print(f"Loaded {len(dataset)} samples from dataset")

        # Extract questions
        questions = [extract_question_from_item(item) for item in dataset]

        # Run inference
        result_path = self.run_inference()

        # Load predictions
        predictions = load_dataset(result_path)
        print(f"Loaded {len(predictions)} predictions")

        if len(predictions) != len(dataset):
            raise ValueError(
                f"Expected {len(dataset)} predictions, received {len(predictions)}. "
                f"Check {result_path} for incomplete or appended output."
            )

        # Extract prediction texts
        prediction_texts = [p.get('response', '') for p in predictions]

        # Evaluate with judge
        eval_results = self.evaluate_with_judge(prediction_texts, questions)

        # Categorize samples
        categories = self.categorize_samples(eval_results)

        # Save all results
        self.save_all_results(dataset, predictions, eval_results, categories)

        # Filter and balance
        filtered_data, kept_indices = self.filter_and_balance(dataset, categories, eval_results)

        # Save filtered dataset
        self.save_filtered_dataset(filtered_data)

        print(f"\n{'='*80}")
        print("Filtering Complete!")
        print(f"{'='*80}")


def main():
    args = parse_args()

    filter_runner = QuestionFilter(config_name=args.config)
    filter_runner.run()


if __name__ == '__main__':
    main()
