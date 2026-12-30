"""
Shortcut Inspector - Stage 2: Memory Retrieval.

Checks if answer already exists in Evidence Store before reasoning.
Like human "flashback" - skip reasoning if known fact found.
"""

import time
from typing import Dict, Optional, Tuple

from src.inspector.client import InspectorClient
from src.context.memoizer import ContextManager


class ShortcutInspector:
    """
    Stage 2: Shortcut Inspection - Memory Retrieval.

    Checks if answer already exists in Evidence Store before reasoning.
    Like human "flashback" - skip reasoning if known fact found.
    """

    def __init__(
        self,
        inspector_client: InspectorClient,
        context_manager: ContextManager,
        use_llm_matching: bool = True,
        confidence_threshold: str = "high",
    ):
        """
        Initialize shortcut inspector.

        Args:
            inspector_client: InspectorClient instance
            context_manager: ContextManager for evidence access
            use_llm_matching: Whether to use LLM for fuzzy matching
            confidence_threshold: Minimum confidence for shortcut ("high", "medium", "low")
        """
        self.inspector = inspector_client
        self.context = context_manager
        self.use_llm_matching = use_llm_matching
        self.confidence_threshold = confidence_threshold

    def _check_confidence(self, confidence: str) -> bool:
        """Check if confidence meets threshold."""
        levels = {"low": 0, "medium": 1, "high": 2}
        return levels.get(confidence, 0) >= levels.get(self.confidence_threshold, 2)

    def try_shortcut(
        self,
        subquestion: str,
        subquestion_index: int = None,
    ) -> Tuple[bool, Optional[str], Dict]:
        """
        Attempt to find answer via shortcut (memory lookup).

        Args:
            subquestion: The subquestion to answer
            subquestion_index: Optional index of the subquestion

        Returns:
            Tuple of (shortcut_found, answer_or_none, result_dict)
        """
        # First try exact match from evidence store
        evidence = self.context.lookup_evidence(subquestion)
        if evidence:
            self.context.record_shortcut_event(
                subquestion, hit=True, cached_answer=evidence.answer
            )
            return (
                True,
                evidence.answer,
                {
                    "method": "exact_match",
                    "source_fact": evidence.question,
                    "confidence": "high",
                    "subquestion_index": subquestion_index,
                },
            )

        # If LLM matching disabled, return miss
        if not self.use_llm_matching:
            self.context.record_shortcut_event(subquestion, hit=False)
            return (
                False,
                None,
                {
                    "method": "exact_match",
                    "found": False,
                    "subquestion_index": subquestion_index,
                },
            )

        # Use LLM for fuzzy matching
        evidence_store = self.context.get_evidence_store()
        known_facts = evidence_store.get_evidence_summary() if evidence_store else ""

        if not known_facts or known_facts == "No evidence stored yet.":
            self.context.record_shortcut_event(subquestion, hit=False)
            return (
                False,
                None,
                {
                    "method": "llm_match",
                    "found": False,
                    "reason": "No evidence available",
                    "subquestion_index": subquestion_index,
                },
            )

        start_time = time.time()
        result = self.inspector.shortcut_reflect(subquestion, known_facts)
        latency_ms = (time.time() - start_time) * 1000

        # Check if found with sufficient confidence
        if result["found"] and self._check_confidence(result["confidence"]):
            self.context.record_shortcut_event(
                subquestion, hit=True, cached_answer=result["answer"]
            )
            return (
                True,
                result["answer"],
                {
                    "method": "llm_match",
                    **result,
                    "latency_ms": latency_ms,
                    "subquestion_index": subquestion_index,
                },
            )

        self.context.record_shortcut_event(subquestion, hit=False)
        return (
            False,
            None,
            {
                "method": "llm_match",
                **result,
                "latency_ms": latency_ms,
                "subquestion_index": subquestion_index,
            },
        )

    def try_similar_match(
        self,
        subquestion: str,
        similarity_threshold: float = 0.8,
    ) -> Tuple[bool, Optional[str], Dict]:
        """
        Try to find answer via similar question matching (non-LLM).

        Args:
            subquestion: The subquestion to answer
            similarity_threshold: Minimum similarity score

        Returns:
            Tuple of (found, answer_or_none, result_dict)
        """
        evidence_store = self.context.get_evidence_store()
        if not evidence_store:
            return False, None, {"found": False, "method": "similarity_match"}

        similar = evidence_store.lookup_similar_questions(
            subquestion, threshold=similarity_threshold
        )

        if similar:
            best_match = similar[0]
            return (
                True,
                best_match.answer,
                {
                    "found": True,
                    "method": "similarity_match",
                    "source_fact": best_match.question,
                    "confidence": "medium",
                },
            )

        return False, None, {"found": False, "method": "similarity_match"}
