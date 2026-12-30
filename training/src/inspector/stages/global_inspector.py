"""
Global Inspector - Stage 3: Trajectory Analysis.

Comprehensive review of full execution trajectory to diagnose
failure points and provide corrected answers.
"""

import time
from typing import Dict, Optional

from src.inspector.client import InspectorClient
from src.context.memoizer import ContextManager


class GlobalInspector:
    """
    Stage 3: Global Inspection - Trajectory Analysis.

    Comprehensive review of full execution trajectory to diagnose
    failure points and provide corrected answers.
    """

    def __init__(
        self,
        inspector_client: InspectorClient,
        context_manager: ContextManager,
    ):
        """
        Initialize global inspector.

        Args:
            inspector_client: InspectorClient instance
            context_manager: ContextManager for trajectory access
        """
        self.inspector = inspector_client
        self.context = context_manager

    def analyze_trajectory(
        self,
        question: str = None,
        final_answer: str = None,
    ) -> Dict:
        """
        Analyze the full execution trajectory.

        Args:
            question: Original question (uses trajectory if not provided)
            final_answer: Pipeline's answer (uses trajectory if not provided)

        Returns:
            Dict with analysis results including:
            - reason: Detailed analysis
            - answer: Corrected or confirmed answer
            - success: Whether execution was successful
            - failure_category: Type of failure if any
            - failure_step: Step where failure occurred
        """
        # Get execution context
        context = self.context.get_execution_context()

        if question is None:
            question = context.get("question", "")
        if final_answer is None:
            trajectory_data = context.get("trajectory", {})
            final_answer = (
                trajectory_data.get("final_answer", "") if trajectory_data else ""
            )

        # Format trajectory for analysis
        trajectory_summary = self.context.get_trajectory_summary()
        evidence_summary = context.get("evidence_summary", "")

        start_time = time.time()
        result = self.inspector.global_reflect(
            question=question,
            trajectory=trajectory_summary,
            final_answer=final_answer,
            evidence_summary=evidence_summary,
        )
        latency_ms = (time.time() - start_time) * 1000

        # Record inspection event
        self.context.record_inspection_event(
            stage="global",
            input_data={
                "question": question,
                "final_answer": final_answer,
                "trajectory_summary": trajectory_summary,
            },
            output_data=result,
            latency_ms=latency_ms,
        )

        result["latency_ms"] = latency_ms
        return result

    def get_diagnosis_summary(self, result: Dict) -> str:
        """
        Get a human-readable diagnosis summary.

        Args:
            result: Result from analyze_trajectory

        Returns:
            Formatted summary string
        """
        if result["success"]:
            return f"Execution SUCCESSFUL. Answer: {result['answer']}"

        category_descriptions = {
            "sub-question_error": "Plan decomposition was incorrect or incomplete",
            "sub_question_error": "Plan decomposition was incorrect or incomplete",
            "retrieval_failure": "Relevant documents were not retrieved",
            "gold_document_error": "Wrong documents were selected from retrieval",
            "reasoning_error": "Reasoning over documents was incorrect",
            "extraction_error": "Answer extraction from reasoning was wrong",
            "none": "No specific failure identified",
        }

        category = result.get("failure_category", "none")
        step = result.get("failure_step", -1)
        description = category_descriptions.get(category, category)

        lines = [
            "Execution FAILED",
            f"  Category: {category}",
            f"  Description: {description}",
        ]

        if step >= 0:
            lines.append(f"  Failed at step: {step}")

        lines.append(f"  Corrected answer: {result['answer']}")
        lines.append("")
        lines.append("Analysis:")

        reason = result.get("reason", "")
        if len(reason) > 500:
            lines.append(f"  {reason[:500]}...")
        else:
            lines.append(f"  {reason}")

        return "\n".join(lines)

    def should_use_corrected_answer(self, result: Dict) -> bool:
        """
        Determine if the corrected answer should be used.

        Args:
            result: Result from analyze_trajectory

        Returns:
            True if corrected answer should be used
        """
        # Don't use correction if successful
        if result.get("success", False):
            return False

        # Don't use if no answer provided
        if not result.get("answer"):
            return False

        # Use correction for these failure categories
        correctable_categories = [
            "reasoning_error",
            "extraction_error",
            "gold_document_error",
        ]

        category = result.get("failure_category", "none")
        return category in correctable_categories

    def get_failure_statistics(self, results: list) -> Dict:
        """
        Compute statistics over multiple analysis results.

        Args:
            results: List of results from analyze_trajectory

        Returns:
            Dict with failure statistics
        """
        if not results:
            return {}

        total = len(results)
        success_count = sum(1 for r in results if r.get("success", False))

        category_counts = {}
        step_counts = {}

        for result in results:
            if not result.get("success", False):
                category = result.get("failure_category", "unknown")
                category_counts[category] = category_counts.get(category, 0) + 1

                step = result.get("failure_step", -1)
                if step >= 0:
                    step_counts[step] = step_counts.get(step, 0) + 1

        return {
            "total": total,
            "success_count": success_count,
            "success_rate": success_count / total if total > 0 else 0,
            "failure_count": total - success_count,
            "category_distribution": category_counts,
            "step_distribution": step_counts,
        }
