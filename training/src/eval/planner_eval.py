"""
Planner-specific evaluation implementation.

Provides PlannerEvaluator class that implements all evaluation logic for
the planner component, including format scoring, judge evaluation, and CSV output.
"""

from typing import Dict, Any, List

from src.eval.evaluator import Evaluator
from src.eval.rewards.planner_rewards import (
    _call_llm_judge_batch,
    format_score,
    get_judge_evaluation,
    get_judge_model,
)
from src.planner.extracts import extract_reasoning, extract_subquestions


# Judge dimensions for 4-dimension evaluation
JUDGE_DIMENSIONS = ['qualifiers_preservation', 'entity_boxing', 'disambiguation', 'decomposition_logic']


# ========================================
# Batch Judge Evaluation Function
# ========================================

def get_judge_scores_batch(predictions: List[str], questions: List[str]) -> List[Dict]:
    """
    Get judge scores for multiple predictions concurrently.

    Uses ThreadPoolExecutor to parallelize LLM judge API calls for improved
    performance during batch evaluation.

    Returns 4 dimensions: qualifiers_preservation, entity_boxing, disambiguation, decomposition_logic

    Args:
        predictions: List of planner outputs
        questions: List of original questions

    Returns:
        List of judge evaluation dicts, each containing:
        - overall_score: float (0-1 normalized)
        - raw_response: str (raw output from judge model)
        - parsed_scores: dict (parsed individual scores)
        - model: str (judge model name)
        - error: str or None
    """
    # Use concurrent batch processing without dimension parameter (returns full dicts)
    items = list(zip(questions, predictions, strict=True))
    batch_results = _call_llm_judge_batch(items, dimension=None)

    results = []
    for parsed_scores in batch_results:
        if not isinstance(parsed_scores, dict) or parsed_scores.get("parse_error"):
            raise ValueError("Invalid Planner judge response")
        results.append(
            {
                "overall_score": parsed_scores["subquestion_quality"],
                "raw_response": None,
                "parsed_scores": parsed_scores,
                "model": get_judge_model(),
                "error": None,
            }
        )
    return results


# ========================================
# PlannerEvaluator Class
# ========================================

class PlannerEvaluator(Evaluator):
    """
    Planner-specific evaluator implementation.

    Evaluates planner model outputs using metrics:
    - Format score (XML structure)
    - Judge evaluation (LLM-based quality assessment)
      - Four dimensions: qualifiers_preservation, entity_boxing, disambiguation, decomposition_logic
    """

    @property
    def component_type(self) -> str:
        """Return the component type."""
        return 'planner'

    def get_all_scores(self, prediction: str, answers: List = None,
                       supporting_ids: List = None, question: str = None) -> Dict[str, Any]:
        """
        Calculate all evaluation scores for a planner prediction.

        Args:
            prediction: Planner model output
            answers: Not used for planner (compatibility with evaluator interface)
            supporting_ids: Not used for planner (compatibility with evaluator interface)
            question: Original question (optional, needed for judge evaluation)

        Returns:
            Dictionary with all scores
        """
        # Basic format score (only local score)
        format_score_val = format_score(prediction)

        # Extract components for inspection
        reasoning = extract_reasoning(prediction)
        subquestions = extract_subquestions(prediction)

        scores = {
            'format_score': format_score_val,
            # Extracted content (for CSV output)
            'extracted': {
                'reasoning': reasoning,
                'subquestions': subquestions
            }
        }

        # Add judge evaluation if question is provided
        if question:
            judge_result = get_judge_evaluation(question, prediction)
            if judge_result.get("error") is not None:
                raise RuntimeError(f"Planner judge failed: {judge_result['error']}")
            if (judge_result.get("parsed_scores") or {}).get("parse_error"):
                raise ValueError("Invalid Planner judge response")
            scores["judge"] = judge_result

        return scores

    def evaluate_predictions(self, results: List[Dict], dataset: List[Dict],
                             config: Dict = None) -> Dict[str, Any]:
        """
        Evaluate all planner predictions against the dataset.

        Args:
            results: List of result dictionaries containing 'response' key
            dataset: List of dataset items with ground truth
            config: Optional config dict with batch evaluation settings

        Returns:
            Dictionary with 'summary', 'detailed_scores', 'dataset', 'predictions'
        """
        if not dataset or len(dataset) != len(results):
            raise ValueError(
                "Expected one prediction per example in a nonempty dataset, "
                f"got {len(results)} predictions for {len(dataset)} examples"
            )

        # Swift output may omit IDs. Check them when available before any judge call.
        questions, predictions, ids = [], [], []
        seen_ids = set()
        for i, (item, result) in enumerate(zip(dataset, results, strict=True)):
            sample_id = item.get("id", result.get("id", i))
            if "id" in result and result["id"] != sample_id:
                raise ValueError(f"Planner ID mismatch at row {i + 1}")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate Planner ID at row {i + 1}")
            seen_ids.add(sample_id)
            ids.append(sample_id)
            question = self._extract_question(item)
            if "question" in result and result["question"] != question:
                raise ValueError(f"Planner question mismatch at row {i + 1}")
            if not isinstance(result.get("response"), str):
                raise ValueError(f"Missing Planner response at row {i + 1}")
            questions.append(question)
            predictions.append(result["response"])

        config = config or {}
        use_judge = config.get("use_judge", True)
        judge_results = None
        if use_judge and config.get("use_batch_judge", False):
            judge_results = get_judge_scores_batch(predictions, questions)
            if len(judge_results) != len(dataset):
                raise ValueError("Expected one Planner judge result per prediction")

        all_scores = []
        for i, prediction in enumerate(predictions):
            individual = use_judge and judge_results is None
            scores = self.get_all_scores(
                prediction, question=questions[i] if individual else None
            )
            if judge_results is not None:
                scores["judge"] = judge_results[i]
            scores["id"] = ids[i]
            scores["prediction"] = prediction
            all_scores.append(scores)

        summary = self.compute_summary(all_scores)

        return {
            'summary': summary,
            'detailed_scores': all_scores,
            'dataset': dataset,
            'predictions': results
        }

    def compute_summary(self, all_scores: List[Dict]) -> Dict[str, Any]:
        """
        Compute aggregate summary statistics for planner evaluation.

        Uses 4-dimension judge scoring: qualifiers_preservation, entity_boxing,
        disambiguation, decomposition_logic.

        Args:
            all_scores: List of score dictionaries from get_all_scores()

        Returns:
            Summary dictionary with aggregate metrics
        """
        total = len(all_scores)

        # Check if judge scores are available
        has_judge = any('judge' in s and s['judge'].get('overall_score') is not None for s in all_scores)

        summary = {
            'total_samples': total,
            'format_accuracy': sum(s['format_score'] for s in all_scores) / total if total > 0 else 0,
        }

        # Add judge metrics if available
        if has_judge:
            judge_scores = [s['judge'] for s in all_scores if 'judge' in s and s['judge'].get('overall_score') is not None]
            if judge_scores:
                summary['judge_avg_overall_score'] = sum(j['overall_score'] for j in judge_scores) / len(judge_scores)
                # Add judge model name
                summary['judge_model'] = judge_scores[0].get('model', 'unknown')

                # Add individual judge metrics if parsed_scores is available
                parsed_scores = [j['parsed_scores'] for j in judge_scores if j.get('parsed_scores')]
                if parsed_scores:
                    # Extract 4 dimension scores
                    for dim in JUDGE_DIMENSIONS:
                        dim_scores = []
                        for p in parsed_scores:
                            if dim in p:
                                if isinstance(p[dim], dict):
                                    dim_scores.append(p[dim].get('score', 0))
                                else:
                                    dim_scores.append(p[dim])
                        if dim_scores:
                            summary[f'judge_avg_{dim}'] = sum(dim_scores) / len(dim_scores)

                    # Also include subquestion_quality (computed average) for compatibility
                    if any('subquestion_quality' in p for p in parsed_scores):
                        sq_scores = [p.get('subquestion_quality', 0) for p in parsed_scores if 'subquestion_quality' in p]
                        if sq_scores:
                            summary['judge_avg_subquestion_quality'] = sum(sq_scores) / len(sq_scores)

        return summary

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """
        Print formatted evaluation summary to console.

        Args:
            summary: Summary dictionary from compute_summary()
        """
        print(f"\nEvaluation Summary:")
        print(f"  Total samples: {summary['total_samples']}")
        print(f"  Format accuracy: {summary['format_accuracy']:.2%}")

        # Print judge metrics if available
        if 'judge_avg_overall_score' in summary:
            print(f"\nJudge evaluation metrics (model: {summary.get('judge_model', 'unknown')}):")
            print(f"  Overall score: {summary['judge_avg_overall_score']:.2%}")

            # Print 4 dimensions
            for dim in JUDGE_DIMENSIONS:
                key = f'judge_avg_{dim}'
                if key in summary:
                    # Format dimension name nicely
                    dim_name = dim.replace('_', ' ').title()
                    print(f"  {dim_name}: {summary[key]:.2%}")

    def get_csv_fieldnames(self, detailed_scores: List[Dict] = None) -> List[str]:
        """
        Get CSV fieldnames for planner evaluation results.

        Args:
            detailed_scores: List of detailed score dictionaries

        Returns:
            List of CSV column names
        """
        return [
            'id', 'question', 'response', 'format_score',
            'reasoning', 'subquestions',
            'judge_overall_score',
            'judge_qualifiers_preservation', 'judge_entity_boxing',
            'judge_disambiguation', 'judge_decomposition_logic',
            'judge_raw_response'
        ]

    def get_csv_row(self, score: Dict, data_item: Dict) -> Dict[str, Any]:
        """
        Format a single score entry as a CSV row.

        Args:
            score: Score dictionary for one prediction
            data_item: Original dataset item

        Returns:
            Dictionary with CSV row data
        """
        # Extract question from messages
        question = self._extract_question(data_item)

        extracted = score.get('extracted', {})
        subqs = extracted.get('subquestions', [])
        judge = score.get('judge', {})
        parsed_scores = judge.get('parsed_scores', {}) or {}

        row = {
            'id': score['id'],
            'question': question,
            'response': score['prediction'],
            'format_score': score['format_score'],
            'reasoning': extracted.get('reasoning', ''),
            'subquestions': ' | '.join(subqs) if subqs else '',
            'judge_overall_score': judge.get('overall_score', ''),
            'judge_raw_response': judge.get('raw_response', '')
        }

        # Extract 4 dimension scores
        for dim in JUDGE_DIMENSIONS:
            if dim in parsed_scores:
                if isinstance(parsed_scores[dim], dict):
                    row[f'judge_{dim}'] = parsed_scores[dim].get('score', '')
                else:
                    row[f'judge_{dim}'] = parsed_scores[dim]
            else:
                row[f'judge_{dim}'] = ''

        return row
