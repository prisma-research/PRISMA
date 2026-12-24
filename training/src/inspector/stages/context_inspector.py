"""
Plan+Retrieval Inspector - Local Inspector A.

Validates subquestion quality and retrieval sufficiency AFTER retrieval,
BEFORE execution. Can trigger planner retry or retrieval retry.
"""

import time
from typing import Dict, List, Tuple, Optional

from src.inspector.client import InspectorClient
from src.context.memoizer import ContextManager


class ContextInspector:
    """
    Local Inspector A: Plan+Retrieval Check.

    Runs after retrieval, before execution. Validates:
    - Is the subquestion clear, unambiguous, and answerable?
    - Do the retrieved documents contain the needed information?

    Can trigger:
    - Planner retry (regenerate subquestions from current index)
    - Retrieval retry (increase top_k)
    """

    def __init__(
        self,
        inspector_client: InspectorClient,
        context_manager: ContextManager,
        max_retries: int = 1,
    ):
        """
        Initialize plan+retrieval inspector.

        Args:
            inspector_client: InspectorClient instance
            context_manager: ContextManager for recording events
            max_retries: Maximum retry attempts per subquestion
        """
        self.inspector = inspector_client
        self.context = context_manager
        self.max_retries = max_retries

    def reflect(
        self,
        original_question: str,
        subquestion: str,
        documents: List[Dict],
        subquestion_index: int = 0,
        previous_answers: List[str] = None,
    ) -> Dict:
        """
        Check subquestion and retrieval quality.

        Args:
            original_question: Original multi-hop question
            subquestion: Current resolved subquestion
            documents: Retrieved documents
            subquestion_index: Index of current subquestion
            previous_answers: Answers from previous subquestions

        Returns:
            Dict with 'error_stage', 'explanation', 'has_error', 'response'
        """
        start_time = time.time()

        result = self.inspector.reflect_plan_retrieval(
            original_question=original_question,
            subquestion=subquestion,
            documents=documents,
            subquestion_index=subquestion_index,
            previous_answers=previous_answers or [],
        )

        latency_ms = (time.time() - start_time) * 1000

        # Record inspection event
        self.context.record_context_inspection(
            subquestion_index=subquestion_index,
            subquestion=subquestion,
            num_docs=len(documents),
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
        subquestion_index: int,
        previous_answers: List[str],
        retriever,
        planner_client,
        all_subquestions: List[str],
        top_k: int = 10,
    ) -> Tuple[str, List[Dict], List[str], Dict]:
        """
        Reflect with automatic retry on failure.

        Args:
            original_question: Original multi-hop question
            subquestion: Current resolved subquestion
            documents: Retrieved documents
            subquestion_index: Index of current subquestion
            previous_answers: Answers from previous subquestions
            retriever: Retriever instance for retry
            planner_client: PlannerClient for regeneration
            all_subquestions: All subquestions (may be modified)
            top_k: Current top_k value

        Returns:
            Tuple of (final_subquestion, final_docs, updated_subquestions, inspection_result)
        """
        current_subq = subquestion
        current_docs = documents
        current_subquestions = all_subquestions.copy()

        for retry in range(self.max_retries + 1):
            result = self.reflect(
                original_question=original_question,
                subquestion=current_subq,
                documents=current_docs,
                subquestion_index=subquestion_index,
                previous_answers=previous_answers,
            )

            if not result["has_error"]:
                # Success - no error detected
                return current_subq, current_docs, current_subquestions, result

            if retry >= self.max_retries:
                # Exhausted retries, return with error
                return current_subq, current_docs, current_subquestions, result

            # Handle error based on stage
            if result["error_stage"] == "subquestion":
                # Regenerate subquestions from current index
                if hasattr(planner_client, "regenerate_from_index"):
                    new_subquestions = planner_client.regenerate_from_index(
                        question=original_question,
                        previous_subquestions=current_subquestions[:subquestion_index],
                        previous_answers=previous_answers,
                        feedback=result["explanation"],
                    )
                    current_subquestions[subquestion_index:] = new_subquestions
                    current_subq = current_subquestions[subquestion_index]
                    # Re-retrieve with new subquestion
                    current_docs = retriever.retrieve(current_subq, top_k=top_k)

            elif result["error_stage"] == "retrieval":
                # Increase top_k and retry retrieval
                new_top_k = top_k * 2
                current_docs = retriever.retrieve(current_subq, top_k=new_top_k)

        return current_subq, current_docs, current_subquestions, result
