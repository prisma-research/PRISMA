"""
Solver-specific evaluation implementation.

Provides SolverEvaluator class that implements all evaluation logic for
the solver component, including scoring, summary computation, and CSV output.
"""

from typing import Any, Dict, List

from src import qa_scoring
from src.eval.evaluator import Evaluator
from src.eval.rewards.solver_rewards import accuracy_score, format_score, relevance_score
from src.solver.extracts import extract_answer

# These names are also imported by the pipeline evaluator and Solver rewards.
normalize_answer = qa_scoring.normalize_answer
exact_match_score = qa_scoring.exact_match_score
f1_score = qa_scoring.f1_score


# ========================================
# SolverEvaluator Class
# ========================================

class SolverEvaluator(Evaluator):
    """
    Solver-specific evaluator implementation.

    Evaluates solver model outputs using metrics:
    - EM score (exact match)
    - F1 score (token overlap)
    - Format score (XML structure)
    - Accuracy score (answer correctness)
    - Relevance score (source citation quality)
    - Bonus score (all components perfect)
    """

    @property
    def component_type(self) -> str:
        """Return the component type."""
        return 'solver'

    def get_all_scores(
        self,
        prediction: str,
        answers_list: List = None,
        support_ids_list: List = None,
        question: str = None,
        *,
        template_version: str = "grpo",
    ) -> Dict:
        """
        Calculate all evaluation scores for a Solver prediction.

        Args:
            prediction: Solver output string
            answers_list: List of ground truth answers
            support_ids_list: List of ground truth supporting document IDs
            question: Not used for solver (interface compatibility)
            template_version: Expected XML layout, grpo or v1 through v5.

        Returns:
            Dictionary with all scores
        """
        if answers_list is None:
            answers_list = []
        if support_ids_list is None:
            support_ids_list = []

        metrics = qa_scoring.score_answer(extract_answer(prediction), answers_list)

        format_score_now = format_score(prediction, template_version)
        accuracy_score_now = accuracy_score(prediction, answers_list, template_version)
        relevance_score_now = relevance_score(
            prediction, support_ids_list, template_version
        )

        perfect = format_score_now == accuracy_score_now == relevance_score_now == 1.0
        bonus_score = 10.0 if perfect else 0.0

        return {
            'template_version': template_version,
            'em_score': float(metrics["em"]),
            'f1_score': metrics["f1"],
            'format_score': format_score_now,
            'accuracy_score': accuracy_score_now,
            'relevance_score': relevance_score_now,
            'bonus_score': bonus_score
        }

    def evaluate_predictions(self, results: List[Dict], dataset: List[Dict],
                             config: Dict = None) -> Dict[str, Any]:
        """
        Evaluate all solver predictions against the dataset.

        Args:
            results: List of result dictionaries containing 'response' key
            dataset: List of dataset items with ground truth
            config: Optional template_version override. Otherwise each row selects
                its own template, defaulting to the three-part GRPO output.

        Returns:
            Dictionary with 'summary', 'detailed_scores', 'dataset', 'predictions'
        """
        if not dataset or len(dataset) != len(results):
            raise ValueError(
                "Expected one prediction per example in a nonempty dataset, "
                f"got {len(results)} predictions for {len(dataset)} examples"
            )
        all_scores = []
        for i, (data_item, result_item) in enumerate(zip(dataset, results)):
            prediction = result_item.get('response', '')
            answers = qa_scoring.reference_answers(data_item)
            supporting_ids = data_item.get('supporting_ids', [])

            template = (config or {}).get(
                "template_version", data_item.get("template_version", "grpo")
            )
            scores = self.get_all_scores(
                prediction, answers, supporting_ids, template_version=template
            )
            scores['id'] = i
            scores['prediction'] = prediction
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
        Compute aggregate summary statistics for solver evaluation.

        Args:
            all_scores: List of score dictionaries from get_all_scores()

        Returns:
            Summary dictionary with aggregate metrics
        """
        total = len(all_scores)

        return {
            'total_samples': total,
            'format_accuracy': sum(s['format_score'] for s in all_scores) / total if total > 0 else 0,
            'answer_accuracy': sum(s['accuracy_score'] for s in all_scores) / total if total > 0 else 0,
            'relevance_accuracy': sum(s['relevance_score'] for s in all_scores) / total if total > 0 else 0,
            'bonus_rate': sum(1 for s in all_scores if s['bonus_score'] > 0) / total if total > 0 else 0,
            'avg_em_score': sum(s['em_score'] for s in all_scores) / total if total > 0 else 0,
            'avg_f1_score': sum(s['f1_score'] for s in all_scores) / total if total > 0 else 0,
        }

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """
        Print formatted evaluation summary to console.

        Args:
            summary: Summary dictionary from compute_summary()
        """
        print("\nEvaluation Summary:")
        print(f"  Total samples: {summary['total_samples']}")
        print(f"  Format accuracy: {summary['format_accuracy']:.2%}")
        print("\nSolver-specific metrics:")
        print(f"  Answer accuracy: {summary['answer_accuracy']:.2%}")
        print(f"  Relevance accuracy: {summary['relevance_accuracy']:.2%}")
        print(f"  Bonus rate (all correct): {summary['bonus_rate']:.2%}")
        print(f"  Average EM score: {summary['avg_em_score']:.4f}")
        print(f"  Average F1 score: {summary['avg_f1_score']:.4f}")

    def get_csv_fieldnames(self, detailed_scores: List[Dict] = None) -> List[str]:
        """
        Get CSV fieldnames for solver evaluation results.

        Args:
            detailed_scores: Not used for solver

        Returns:
            List of CSV column names
        """
        return [
            'id', 'question', 'template_version', 'ground_truth_answer', 'predicted_answer',
            'supporting_ids', 'em_score', 'f1_score',
            'format_score', 'accuracy_score', 'relevance_score', 'bonus_score'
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

        return {
            'id': score['id'],
            'question': question,
            'template_version': score['template_version'],
            'ground_truth_answer': ', '.join(qa_scoring.reference_answers(data_item)),
            'predicted_answer': score['prediction'],
            'supporting_ids': str(data_item.get('supporting_ids', [])),
            'em_score': score['em_score'],
            'f1_score': score['f1_score'],
            'format_score': score['format_score'],
            'accuracy_score': score['accuracy_score'],
            'relevance_score': score['relevance_score'],
            'bonus_score': score['bonus_score']
        }
