"""
Pipeline-specific evaluation implementation.

Provides PipelineEvaluator class that evaluates pipeline outputs combining:
- Planner quality (format + 4-dimension LLM judge evaluation)
- Retriever quality (recall of supporting documents)
- Final answer accuracy (EM + F1 scores)
"""

import csv
import json
import os
from typing import Dict, Any, List

from src.eval.evaluator import Evaluator
from src.eval.solver_eval import exact_match_score, f1_score
from src.eval.rewards.planner_rewards import (
    format_score as planner_format_score,
    get_judge_evaluation,
    get_judge_model,
    _call_llm_judge_batch,
)
from src.planner.extracts import extract_reasoning, extract_subquestions


# Judge dimensions for 4-dimension evaluation
JUDGE_DIMENSIONS = ['qualifiers_preservation', 'entity_boxing', 'disambiguation', 'decomposition_logic']


def retriever_recall(result: Dict) -> float:
    """
    Calculate retriever recall for a pipeline result based on content matching.

    Recall = |retrieved_matching_facts| / |supporting_facts|

    The recall measures what fraction of the ground truth supporting facts
    were retrieved (based on content matching) across all subquestions.

    Content matching: A supporting fact is considered "retrieved" if any
    retrieved document contains the supporting fact's title as a substring
    (case-insensitive).

    Args:
        result: Pipeline result dict containing:
            - supporting_facts: List of ground truth facts with 'title' and 'contents'
            - subquestion_results: List of subquestion results with retrieved_docs

    Returns:
        Recall score between 0.0 and 1.0, or None if no supporting_facts available
    """
    supporting_facts = result.get('supporting_facts', [])
    if not supporting_facts:
        return None

    # Collect all retrieved documents across all subquestions
    all_retrieved_docs = []
    subquestion_results = result.get('subquestion_results', [])
    for subq_result in subquestion_results:
        retrieved_docs = subq_result.get('retrieved_docs', [])
        all_retrieved_docs.extend(retrieved_docs)

    if not all_retrieved_docs:
        return 0.0

    # Build set of retrieved titles (lowercase for case-insensitive matching)
    retrieved_titles = set()
    for doc in all_retrieved_docs:
        title = doc.get('title', '')
        if title:
            retrieved_titles.add(title.lower().strip())

    # Count how many supporting facts were retrieved (by title match)
    matched_count = 0
    for fact in supporting_facts:
        fact_title = fact.get('title', '').lower().strip()
        if fact_title and fact_title in retrieved_titles:
            matched_count += 1

    recall = matched_count / len(supporting_facts)
    return recall


def get_judge_scores_batch(predictions: List[str], questions: List[str]) -> List[Dict]:
    """
    Get judge scores for multiple planner predictions concurrently.

    Uses ThreadPoolExecutor to parallelize LLM judge API calls for improved
    performance during batch evaluation.

    Args:
        predictions: List of planner outputs
        questions: List of original questions

    Returns:
        List of judge evaluation dicts
    """
    items = list(zip(questions, predictions))
    batch_results = _call_llm_judge_batch(items, dimension=None)

    results = []
    for parsed_scores in batch_results:
        if isinstance(parsed_scores, dict):
            overall_score = parsed_scores.get('subquestion_quality', 0.0)
            results.append({
                'overall_score': overall_score,
                'parsed_scores': parsed_scores,
                'model': get_judge_model(),
                'error': None
            })
        else:
            results.append({
                'overall_score': 0.0,
                'parsed_scores': None,
                'model': get_judge_model(),
                'error': 'Unexpected result format'
            })

    return results


class PipelineEvaluator(Evaluator):
    """
    Pipeline-specific evaluator implementation.

    Evaluates pipeline outputs using:
    - Planner metrics: format_score, 4-dimension judge evaluation
    - Final answer metrics: EM score, F1 score
    """

    @property
    def component_type(self) -> str:
        """Return the component type."""
        return 'pipeline'

    def get_all_scores(self, result: Dict, question: str = None,
                       use_judge: bool = True) -> Dict[str, Any]:
        """
        Calculate all evaluation scores for a pipeline result.

        Args:
            result: Pipeline result dict with planner_response, final_answer, ground_truth_answers
            question: Original question for judge evaluation
            use_judge: Whether to run LLM judge evaluation

        Returns:
            Dictionary with all scores
        """
        planner_response = result.get('planner_response', '')
        final_answer = result.get('final_answer', '')
        ground_truth_answers = result.get('ground_truth_answers', [])

        scores = {
            # Planner metrics
            'planner_format_score': planner_format_score(planner_response),
            'planner_reasoning': extract_reasoning(planner_response),
            'subquestions': extract_subquestions(planner_response),

            # Retriever metrics
            'retriever_recall': retriever_recall(result),

            # Final answer metrics
            'em_score': exact_match_score(final_answer, ground_truth_answers),
            'f1_score': f1_score(final_answer, ground_truth_answers),
        }

        # Add judge evaluation if requested
        if use_judge and question:
            judge_result = get_judge_evaluation(question, planner_response)
            scores['judge'] = {
                'overall_score': judge_result['overall_score'],
                'parsed_scores': judge_result['parsed_scores'],
                'model': judge_result['model'],
                'error': judge_result['error']
            }

        return scores

    def evaluate_predictions(self, results: List[Dict], dataset: List[Dict] = None,
                             config: Dict = None) -> Dict[str, Any]:
        """
        Evaluate all pipeline results.

        Args:
            results: List of pipeline result dictionaries
            dataset: Not used for pipeline (results contain all needed data)
            config: Optional config dict with batch evaluation settings

        Returns:
            Dictionary with 'summary', 'detailed_scores', 'results'
        """
        # Check if batch judge evaluation is enabled
        use_batch_judge = config.get('use_batch_judge', True) if config else True
        judge_results = None

        if use_batch_judge:
            print("Using batch judge evaluation (concurrent API calls)...")
            questions = [r.get('question', '') for r in results]
            planner_responses = [r.get('planner_response', '') for r in results]
            judge_results = get_judge_scores_batch(planner_responses, questions)
            print(f"Batch judge evaluation completed for {len(judge_results)} samples")

        # Calculate scores for each result
        all_scores = []
        for i, result in enumerate(results):
            question = result.get('question', '')

            if use_batch_judge:
                # Skip individual judge evaluation, use batch results
                scores = self.get_all_scores(result, question=None, use_judge=False)
                if judge_results and i < len(judge_results):
                    scores['judge'] = judge_results[i]
            else:
                scores = self.get_all_scores(result, question=question, use_judge=True)

            scores['id'] = result.get('id', i)
            scores['question'] = question
            scores['final_answer'] = result.get('final_answer', '')
            scores['ground_truth_answers'] = result.get('ground_truth_answers', [])
            # Add raw outputs for CSV
            scores['planner_raw_output'] = result.get('planner_response', '')
            scores['subquestion_results'] = result.get('subquestion_results', [])
            all_scores.append(scores)

        summary = self.compute_summary(all_scores)

        return {
            'summary': summary,
            'detailed_scores': all_scores,
            'results': results
        }

    def compute_summary(self, all_scores: List[Dict]) -> Dict[str, Any]:
        """
        Compute aggregate summary statistics for pipeline evaluation.

        Args:
            all_scores: List of score dictionaries

        Returns:
            Summary dictionary with aggregate metrics
        """
        total = len(all_scores)

        summary = {
            'total_samples': total,
            # Planner metrics
            'avg_planner_format_score': sum(s['planner_format_score'] for s in all_scores) / total if total > 0 else 0,
            # Final answer metrics
            'avg_em_score': sum(s['em_score'] for s in all_scores) / total if total > 0 else 0,
            'avg_f1_score': sum(s['f1_score'] for s in all_scores) / total if total > 0 else 0,
        }

        # Add retriever recall if available
        recall_scores = [s['retriever_recall'] for s in all_scores if s.get('retriever_recall') is not None]
        if recall_scores:
            summary['avg_retriever_recall'] = sum(recall_scores) / len(recall_scores)
            summary['retriever_samples'] = len(recall_scores)

        # Add judge metrics if available
        has_judge = any('judge' in s and s['judge'].get('overall_score') is not None for s in all_scores)
        if has_judge:
            judge_scores = [s['judge'] for s in all_scores if 'judge' in s and s['judge'].get('overall_score') is not None]
            if judge_scores:
                summary['avg_judge_overall_score'] = sum(j['overall_score'] for j in judge_scores) / len(judge_scores)
                summary['judge_model'] = judge_scores[0].get('model', 'unknown')

                # Extract 4 dimension scores
                parsed_scores = [j['parsed_scores'] for j in judge_scores if j.get('parsed_scores')]
                if parsed_scores:
                    for dim in JUDGE_DIMENSIONS:
                        dim_scores = []
                        for p in parsed_scores:
                            if dim in p:
                                if isinstance(p[dim], dict):
                                    dim_scores.append(p[dim].get('score', 0))
                                else:
                                    dim_scores.append(p[dim])
                        if dim_scores:
                            summary[f'avg_judge_{dim}'] = sum(dim_scores) / len(dim_scores)

        return summary

    def print_summary(self, summary: Dict[str, Any]) -> None:
        """
        Print formatted evaluation summary to console.

        Args:
            summary: Summary dictionary from compute_summary()
        """
        print(f"\n{'='*60}")
        print("Pipeline Evaluation Summary")
        print(f"{'='*60}")
        print(f"Total samples: {summary['total_samples']}")

        print(f"\nFinal Answer Metrics:")
        print(f"  Average EM score: {summary['avg_em_score']:.4f}")
        print(f"  Average F1 score: {summary['avg_f1_score']:.4f}")

        print(f"\nPlanner Metrics:")
        print(f"  Format accuracy: {summary['avg_planner_format_score']:.2%}")

        if 'avg_retriever_recall' in summary:
            print(f"\nRetriever Metrics:")
            print(f"  Average recall: {summary['avg_retriever_recall']:.4f}")
            print(f"  Samples with ground truth: {summary.get('retriever_samples', 'N/A')}")

        if 'avg_judge_overall_score' in summary:
            print(f"\nJudge Evaluation (model: {summary.get('judge_model', 'unknown')}):")
            print(f"  Overall score: {summary['avg_judge_overall_score']:.2%}")
            for dim in JUDGE_DIMENSIONS:
                key = f'avg_judge_{dim}'
                if key in summary:
                    dim_name = dim.replace('_', ' ').title()
                    print(f"  {dim_name}: {summary[key]:.2%}")

        print(f"{'='*60}")

    def get_csv_fieldnames(self, detailed_scores: List[Dict] = None) -> List[str]:
        """
        Get CSV fieldnames for pipeline evaluation results.

        Args:
            detailed_scores: List of detailed score dictionaries

        Returns:
            List of CSV column names
        """
        return [
            'id', 'question', 'final_answer', 'ground_truth',
            'em_score', 'f1_score', 'retriever_recall',
            'planner_format_score', 'num_subquestions',
            'planner_judge_overall_score',
            'planner_judge_qualifiers_preservation', 'planner_judge_entity_boxing',
            'planner_judge_disambiguation', 'planner_judge_decomposition_logic',
            'planner_raw_output', 'solver_raw_outputs',
        ]

    def get_csv_row(self, score: Dict, data_item: Dict = None) -> Dict[str, Any]:
        """
        Format a single score entry as a CSV row.

        Args:
            score: Score dictionary for one prediction
            data_item: Not used for pipeline (score contains all data)

        Returns:
            Dictionary with CSV row data
        """
        judge = score.get('judge', {})
        parsed_scores = judge.get('parsed_scores', {}) or {}
        subquestions = score.get('subquestions', [])

        row = {
            'id': score.get('id', ''),
            'question': score.get('question', ''),
            'final_answer': score.get('final_answer', ''),
            'ground_truth': ', '.join(score.get('ground_truth_answers', [])),
            'em_score': score.get('em_score', 0.0),
            'f1_score': score.get('f1_score', 0.0),
            'retriever_recall': score.get('retriever_recall', ''),
            'planner_format_score': score.get('planner_format_score', 0.0),
            'num_subquestions': len(subquestions),
            'planner_judge_overall_score': judge.get('overall_score', ''),
        }

        # Extract 4 dimension scores
        for dim in JUDGE_DIMENSIONS:
            if dim in parsed_scores:
                if isinstance(parsed_scores[dim], dict):
                    row[f'planner_judge_{dim}'] = parsed_scores[dim].get('score', '')
                else:
                    row[f'planner_judge_{dim}'] = parsed_scores[dim]
            else:
                row[f'planner_judge_{dim}'] = ''

        # Add raw planner output
        row['planner_raw_output'] = score.get('planner_raw_output', '')

        # Combine all solver outputs into one entry
        # Format: [Iteration 1]\nSubquestion: ...\nSolver Output: ...\n\n[Iteration 2]\n...
        subquestion_results = score.get('subquestion_results', [])
        solver_outputs_parts = []
        for i, subq_result in enumerate(subquestion_results):
            part = f"[Iteration {i + 1}]\n"
            part += f"Subquestion: {subq_result.get('resolved', subq_result.get('original', ''))}\n"
            part += f"Solver Output: {subq_result.get('solver_response', '')}\n"
            part += f"Answer: {subq_result.get('answer', '')}"
            solver_outputs_parts.append(part)
        row['solver_raw_outputs'] = "\n\n".join(solver_outputs_parts)

        return row

    def save_evaluation(self, eval_results: Dict, output_dir: str) -> None:
        """
        Save evaluation results to files.

        Args:
            eval_results: Results from evaluate_predictions()
            output_dir: Directory to save results
        """
        summary = eval_results['summary']
        detailed_scores = eval_results['detailed_scores']

        # Save summary as JSON
        summary_path = os.path.join(output_dir, 'evaluation_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        # Save detailed results as CSV
        csv_path = os.path.join(output_dir, 'evaluation_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = self.get_csv_fieldnames()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for score in detailed_scores:
                row = self.get_csv_row(score)
                writer.writerow(row)

        print(f"\nResults saved:")
        print(f"  Summary: {summary_path}")
        print(f"  CSV results: {csv_path}")
