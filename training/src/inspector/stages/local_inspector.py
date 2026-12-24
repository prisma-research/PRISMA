"""
Local Inspector - Stage 1: Plan Validation.

Validates subquestions BEFORE execution and auto-retries planning
with feedback if validation fails.
"""

import time
from typing import Dict, List, Tuple, Callable, Optional

from src.inspector.client import InspectorClient
from src.planner.placeholders import find_placeholder_indices
from src.context.memoizer import ContextManager


class LocalInspector:
    """
    Stage 1: Local Inspection - Plan Validation.

    Validates subquestions BEFORE execution and auto-retries planning
    with feedback if validation fails.
    """

    def __init__(
        self,
        inspector_client: InspectorClient,
        context_manager: ContextManager,
        max_retries: int = 3,
    ):
        """
        Initialize local inspector.

        Args:
            inspector_client: InspectorClient instance
            context_manager: ContextManager for recording events
            max_retries: Maximum retry attempts for planning
        """
        self.inspector = inspector_client
        self.context = context_manager
        self.max_retries = max_retries

    def validate_plan(
        self,
        question: str,
        subquestions: List[str],
        reasoning: str = "",
    ) -> Tuple[bool, Dict]:
        """
        Validate a plan before execution.

        Args:
            question: Original multi-hop question
            subquestions: Generated subquestions
            reasoning: Planner reasoning

        Returns:
            Tuple of (is_valid, validation_result)
        """
        start_time = time.time()

        result = self.inspector.local_reflect(question, subquestions, reasoning)

        latency_ms = (time.time() - start_time) * 1000

        # Record inspection event
        self.context.record_inspection_event(
            stage="local",
            input_data={
                "question": question,
                "subquestions": subquestions,
                "reasoning": reasoning,
            },
            output_data=result,
            latency_ms=latency_ms,
        )

        return result["valid"], result

    def validate_with_retry(
        self,
        question: str,
        planner_client,
        on_retry_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Tuple[List[str], str, Dict]:
        """
        Validate plan with automatic retry on failure.

        Args:
            question: Original multi-hop question
            planner_client: PlannerClient for retry
            on_retry_callback: Optional callback(retry_count, feedback)

        Returns:
            Tuple of (subquestions, reasoning, final_validation_result)
        """
        last_feedback = ""

        for retry in range(self.max_retries + 1):
            # Call planner
            if retry == 0:
                planner_result = planner_client.plan(question)
            else:
                # Retry with feedback if planner supports it
                if on_retry_callback:
                    on_retry_callback(retry, last_feedback)

                # Check if planner has plan_with_feedback method
                if hasattr(planner_client, "plan_with_feedback"):
                    planner_result = planner_client.plan_with_feedback(
                        question, last_feedback
                    )
                else:
                    # Fall back to regular plan with hint in question
                    enhanced_question = (
                        f"{question}\n\nPrevious attempt feedback: {last_feedback}"
                    )
                    planner_result = planner_client.plan(enhanced_question)

            subquestions = planner_result["subquestions"]
            reasoning = planner_result["reasoning"]

            # Record plan event
            self.context.record_plan_event(
                subquestions,
                reasoning,
                planner_result["response"],
                retry_count=retry,
            )

            # Validate plan
            is_valid, validation = self.validate_plan(
                question, subquestions, reasoning
            )

            if is_valid:
                return subquestions, reasoning, validation

            # Store feedback for retry
            last_feedback = validation.get("feedback", "Plan validation failed.")

        # Return last result even if invalid (exhausted retries)
        return subquestions, reasoning, validation

    def quick_validate(
        self,
        question: str,
        subquestions: List[str],
    ) -> Tuple[bool, List[str]]:
        """
        Quick validation without LLM call - checks basic structural requirements.

        Args:
            question: Original question
            subquestions: Generated subquestions

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        # Check for empty subquestions
        if not subquestions:
            issues.append("No subquestions generated")
            return False, issues

        # Check for placeholder ordering
        for i, sq in enumerate(subquestions):
            for ref_num in find_placeholder_indices(sq):
                if ref_num < 1 or ref_num > i:
                    issues.append(
                        f"Subquestion {i + 1} references unavailable answer {ref_num}"
                    )

        # Check for pronouns (basic check)
        pronouns = ["he", "she", "it", "they", "his", "her", "their", "this", "that"]
        for i, sq in enumerate(subquestions):
            words = sq.lower().split()
            for pronoun in pronouns:
                if pronoun in words:
                    # Only flag if it's not part of a quoted phrase
                    if f'"{pronoun}"' not in sq.lower():
                        issues.append(
                            f"Subquestion {i + 1} may contain ambiguous pronoun '{pronoun}'"
                        )
                        break

        return len(issues) == 0, issues
