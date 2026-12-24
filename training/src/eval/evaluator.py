"""
General evaluator for PRISMA.

This module provides a base evaluator class that handles environment setup,
config loading, inference, and evaluation. Component-specific evaluators
(SolverEvaluator, PlannerEvaluator) inherit from this class.
"""

import os
import re
import sys
import json
import csv
from abc import ABC, abstractmethod
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any


class Evaluator(ABC):
    """
    Abstract base evaluator class that handles environment setup, config loading,
    inference, and evaluation.

    Component-specific evaluators (SolverEvaluator, PlannerEvaluator) inherit from
    this class and implement the abstract methods for scoring and output formatting.
    """

    def __init__(self, config_name: str = None, project_root: str = None):
        """
        Initialize Evaluator.

        Args:
            config_name: Name of the config file (without .yaml extension)
            project_root: Path to project root (auto-detected if not provided)
        """
        self.config_name = config_name

        # Auto-detect project root if not provided
        if project_root is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.project_root = os.path.dirname(os.path.dirname(script_dir))
        else:
            self.project_root = project_root

    @property
    @abstractmethod
    def component_type(self) -> str:
        """Return the component type ('solver', 'planner', etc.)."""
        raise NotImplementedError

    @abstractmethod
    def get_all_scores(self, prediction: str, answers: List = None,
                       supporting_ids: List = None, question: str = None) -> Dict:
        """
        Calculate all evaluation scores for a single prediction.

        Args:
            prediction: Model output string
            answers: List of ground truth answers (optional, component-dependent)
            supporting_ids: List of supporting document IDs (optional, component-dependent)
            question: Original question (optional, needed for some evaluations)

        Returns:
            Dictionary containing all evaluation scores
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate_predictions(self, results: List[Dict], dataset: List[Dict],
                             config: Dict = None) -> Dict[str, Any]:
        """
        Evaluate all predictions against the dataset.

        Args:
            results: List of result dictionaries containing 'response' key
            dataset: List of dataset items with ground truth
            config: Optional config dict with evaluation settings

        Returns:
            Dictionary with 'summary', 'detailed_scores', 'dataset', 'predictions'
        """
        raise NotImplementedError

    @abstractmethod
    def compute_summary(self, all_scores: List[Dict]) -> Dict[str, Any]:
        """
        Compute aggregate summary statistics from individual scores.

        Args:
            all_scores: List of score dictionaries from get_all_scores()

        Returns:
            Summary dictionary with aggregate metrics
        """
        raise NotImplementedError

    @abstractmethod
    def print_summary(self, summary: Dict[str, Any]) -> None:
        """
        Print formatted evaluation summary to console.

        Args:
            summary: Summary dictionary from compute_summary()
        """
        raise NotImplementedError

    @abstractmethod
    def get_csv_fieldnames(self, detailed_scores: List[Dict] = None) -> List[str]:
        """
        Get CSV column names for evaluation results.

        Args:
            detailed_scores: List of detailed score dictionaries (optional)

        Returns:
            List of field names for CSV header
        """
        raise NotImplementedError

    @abstractmethod
    def get_csv_row(self, score: Dict, data_item: Dict) -> Dict[str, Any]:
        """
        Format a single score entry as a CSV row.

        Args:
            score: Score dictionary for one prediction
            data_item: Original dataset item

        Returns:
            Dictionary with CSV row data
        """
        raise NotImplementedError

    def setup_environment(self):
        """Set up evaluation environment variables and paths."""
        from src.utils import setup_training_env
        setup_training_env(self.project_root)

        # Disable HuggingFace datasets caching to avoid disk quota issues
        from datasets import disable_caching
        disable_caching()

    def load_config(self):
        """Load evaluation configuration from YAML file."""
        from src.utils import load_config
        config = load_config(self.config_name)
        if not config:
            raise ValueError(f"Failed to load config: {self.config_name}")
        return config

    @staticmethod
    def get_dataset_name(val_dataset: str) -> str:
        """
        Extract dataset name from val_dataset path.

        Examples:
            data/data_conversation/musique/test.jsonl -> musique
            data/data_conversation/single_hop_musique/subquestions_test.jsonl -> single_hop_musique
        """
        if not val_dataset:
            return "unknown_dataset"

        # Get the parent directory name (the directory containing the JSONL file)
        dataset_path = Path(val_dataset)
        dataset_name = dataset_path.parent.name

        return dataset_name

    @staticmethod
    def get_output_path(model_or_ckpt: str, dataset_name: str) -> str:
        """
        Get output path based on checkpoint directory or model name, with dataset name appended.
        Auto-detects whether input is a checkpoint path or model name.

        Examples:
            Checkpoint path with dataset:
                checkpoints/Solver-SFT, musique
                -> data/output/checkpoints/Solver-SFT/musique

            Model name with dataset:
                Qwen/Qwen3-4B-Instruct-2507, single_hop_musique
                -> data/output/Qwen/Qwen3-4B-Instruct-2507/single_hop_musique
        """
        # Strip leading/trailing slashes and whitespace
        path = model_or_ckpt.strip().strip('/')

        # Append dataset name to the path
        return os.path.join(path, dataset_name)

    def _load_jsonl(self, file_path: str) -> List[Dict]:
        """Load a JSONL file into a list of dictionaries."""
        data = []
        with open(file_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data

    def _extract_question(self, data_item: Dict) -> str:
        """Extract question from dataset item."""
        question = data_item.get('question', '')
        if not question and 'messages' in data_item and len(data_item['messages']) > 1:
            user_content = data_item['messages'][1].get('content', '')
            q_match = re.search(r'<question>(.*?)</question>', user_content, re.DOTALL)
            if q_match:
                question = q_match.group(1).strip()
        return question

    def save_results_with_evaluation(self, result_path: str, dataset_path: str,
                                     output_dir: str, config: dict = None):
        """
        Save evaluation results with evaluation metrics in organized format.

        Args:
            result_path: Path to the evaluation results JSONL file
            dataset_path: Path to the original dataset JSONL file
            output_dir: Directory to save organized results
            config: Optional config dict with batch evaluation settings
        """
        if not os.path.isfile(result_path):
            raise FileNotFoundError(f"Result file not found: {result_path}")
        if not os.path.isfile(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Load results and dataset
        results = self._load_jsonl(result_path)
        dataset = self._load_jsonl(dataset_path)

        # Evaluate predictions
        print(f"\n{'='*80}")
        print("Evaluating predictions...")
        print(f"{'='*80}")

        eval_results = self.evaluate_predictions(results, dataset, config)

        if not eval_results:
            raise RuntimeError("Could not evaluate predictions")

        summary = eval_results['summary']
        detailed_scores = eval_results['detailed_scores']
        dataset = eval_results['dataset']
        predictions = eval_results['predictions']

        # Print summary
        self.print_summary(summary)

        # Save summary as JSON
        summary_path = os.path.join(output_dir, 'evaluation_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        # Save detailed results as CSV
        csv_path = os.path.join(output_dir, 'evaluation_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = self.get_csv_fieldnames(detailed_scores)

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for score, data_item, _ in zip(
                detailed_scores, dataset, predictions, strict=True
            ):
                row = self.get_csv_row(score, data_item)
                writer.writerow(row)

        print(f"\n{'='*80}")
        print("Results saved:")
        print(f"  Summary: {summary_path}")
        print(f"  CSV results: {csv_path}")
        print(f"  Output directory: {output_dir}")
        print(f"{'='*80}\n")

        return output_dir

    def run(self):
        """
        Run evaluation.

        Returns:
            Evaluation result from infer_main
        """
        # Setup environment
        self.setup_environment()

        # Load config
        config = self.load_config()

        val_dataset = config.get("val_dataset")
        if not val_dataset:
            raise ValueError("Set val_dataset to the evaluation JSONL file")
        if not os.path.isabs(val_dataset):
            val_dataset = os.path.join(self.project_root, val_dataset)
        if not os.path.isfile(val_dataset):
            raise FileNotFoundError(f"Dataset file not found: {val_dataset}")
        config["val_dataset"] = val_dataset

        from swift.llm import infer_main, InferArguments

        # Get model path from either 'model' or 'ckpt_dir' parameter
        model_path_value = config.get('model') or config.get('ckpt_dir', '')

        # Extract dataset name from val_dataset path
        dataset_name = self.get_dataset_name(val_dataset)

        # Create output directory preserving the full checkpoint/model path structure with dataset name
        model_path = self.get_output_path(model_path_value, dataset_name)
        output_dir = os.path.join(self.project_root, 'data', 'output', model_path)

        # Append component_type to output_dir if provided
        if self.component_type:
            output_dir = os.path.join(output_dir, self.component_type)

        # Update result path to be in the organized output directory
        result_path = os.path.join(output_dir, 'predictions.jsonl')

        # Update result path in config
        config['result_path'] = result_path

        # Handle tensor parallelism for auto-detection
        if 'vllm_tensor_parallel_size' in config and config['vllm_tensor_parallel_size'] == -1:
            import torch
            if torch.cuda.is_available():
                num_gpus = torch.cuda.device_count()
                config['vllm_tensor_parallel_size'] = num_gpus
                print(f"Auto-detected {num_gpus} GPUs for tensor parallelism")

        # Evaluation controls belong to the scorers, outside Swift's InferArguments.
        eval_keys = (
            "verbose", "stream", "use_judge", "use_batch_judge", "batch_eval_workers",
            "judge_model", "template_version",
        )
        eval_config = {k: config.pop(k) for k in eval_keys if k in config}
        use_judge = self.component_type == "planner" and eval_config.get("use_judge", True)
        if use_judge and "judge_model" in eval_config:
            from src.eval.rewards.planner_rewards import set_judge_model

            set_judge_model(eval_config["judge_model"])

        # Force disable dataset caching to avoid disk quota issues
        config['load_from_cache_file'] = False

        print(f"\n{'='*80}")
        print("Evaluation Configuration")
        print(f"{'='*80}")
        print(f"Model: {config.get('model') or config.get('ckpt_dir')}")
        print(f"Dataset: {config.get('val_dataset')}")
        print(f"Dataset name: {dataset_name}")
        print(f"Result path: {result_path}")
        print(f"Output directory: {output_dir}")
        print(f"Max new tokens: {config.get('max_new_tokens')}")
        print(f"Temperature: {config.get('temperature')}")
        print(f"vLLM tensor parallel: {config.get('vllm_tensor_parallel_size', 1)}")
        print(f"vLLM GPU memory: {config.get('vllm_gpu_memory_utilization', 0.9)}")
        if self.component_type == "planner":
            print(f"Judge evaluation: {use_judge}")
            if use_judge:
                print(f"Batch judge evaluation: {eval_config.get('use_batch_judge', False)}")
        print(f"{'='*80}\n")

        # Create InferArguments directly from filtered config
        try:
            args = InferArguments(**config)
        except TypeError as e:
            print(f"Error creating InferArguments: {e}")
            print(f"Config keys: {list(config.keys())}")
            raise

        # Run evaluation
        try:
            print("Starting evaluation...")
            result = infer_main(args)

            self.save_results_with_evaluation(
                result_path=result_path,
                dataset_path=val_dataset,
                output_dir=output_dir,
                config=eval_config,
            )
            return result
        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user")
            sys.exit(130)
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise
