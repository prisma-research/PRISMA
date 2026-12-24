"""
Execution Inspector - Local Inspector B.

Validates answer quality AFTER execution. Can trigger solver retry
with explanation appended to help correct the error.
"""

import time
from typing import Dict, List, Tuple

from src.inspector.client import InspectorClient
from src.context.memoizer import ContextManager


class ReasoningInspector:
    """
    Local Inspector B: Execution Check.

    Runs after solver generates an answer. Validates:
    - Is the reasoning sound and supported by documents?
    - Is the extracted answer correct and concise?

    Can trigger solver retry with explanation.
    """

    def __init__(
        self,
        inspector_client: InspectorClient,
        context_manager: ContextManager,
        max_retries: int = 1,
    ):
        """
        Initialize execution inspector.

        Args:
            inspector_client: InspectorClient instance
            context_manager: ContextManager for recording events
            max_retries: Maximum retry attempts
        """
        self.inspector = inspector_client
        self.context = context_manager
        self.max_retries = max_retries

    def reflect(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        solver_response: str,
        extracted_answer: str,
        subquestion_index: int = 0,
    ) -> Dict:
        """
        Check answer quality after execution.

        Args:
            original_question: Original multi-hop question
            subquestion: Current subquestion
            documents: Retrieved documents
            solver_response: Full solver response (with reasoning)
            extracted_answer: The extracted answer
            subquestion_index: Index of current subquestion

        Returns:
            Dict with 'error_stage', 'explanation', 'has_error', 'response'
        """
        start_time = time.time()

        result = self.inspector.reflect_execution(
            original_question=original_question,
            subquestion=subquestion,
            documents=documents,
            solver_response=solver_response,
            extracted_answer=extracted_answer,
        )

        latency_ms = (time.time() - start_time) * 1000

        # Record inspection event
        self.context.record_reasoning_inspection(
            subquestion_index=subquestion_index,
            subquestion=subquestion,
            answer=extracted_answer,
            error_stage=result["error_stage"],
            explanation=result["explanation"],
            latency_ms=latency_ms,
        )

        return result

    def reflect_with_retry(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        solver_response: str,
        extracted_answer: str,
        subquestion_index: int,
        solver_client,
    ) -> Tuple[str, str, Dict]:
        """
        Reflect with automatic retry on failure.

        Args:
            original_question: Original multi-hop question
            subquestion: Current subquestion
            documents: Retrieved documents
            solver_response: Full solver response
            extracted_answer: The extracted answer
            subquestion_index: Index of current subquestion
            solver_client: SolverClient for retry

        Returns:
            Tuple of (final_answer, final_response, inspection_result)
        """
        current_answer = extracted_answer
        current_response = solver_response

        for retry in range(self.max_retries + 1):
            result = self.reflect(
                original_question=original_question,
                subquestion=subquestion,
                documents=documents,
                solver_response=current_response,
                extracted_answer=current_answer,
                subquestion_index=subquestion_index,
            )

            if not result["has_error"]:
                # Success - no error detected
                return current_answer, current_response, result

            if retry >= self.max_retries:
                # Exhausted retries, return with error
                return current_answer, current_response, result

            # Retry solver with feedback
            if hasattr(solver_client, "execute_with_feedback"):
                solver_result = solver_client.execute_with_feedback(
                    subquestion=subquestion,
                    documents=documents,
                    feedback=result["explanation"],
                    error_type=result["error_stage"],
                )
                current_answer = solver_result["answer"]
                current_response = solver_result["response"]
            else:
                # Fallback: just retry without feedback
                solver_result = solver_client.execute(subquestion, documents)
                current_answer = solver_result["answer"]
                current_response = solver_result["response"]

        return current_answer, current_response, result
