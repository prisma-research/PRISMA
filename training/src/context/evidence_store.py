"""
Evidence Store - Ephemeral in-memory store for verified facts.

Lifecycle: Created per multi-hop QA entry, discarded after question is answered.
Purpose: Enable "shortcut inspection" - skip reasoning if known fact found.
"""

import re
from typing import Dict, List, Optional
from difflib import SequenceMatcher

from src.context.data_types import Evidence


class EvidenceStore:
    """
    Ephemeral in-memory store for verified facts during question answering.

    Lifecycle: Created per multi-hop QA entry, discarded after question is answered.
    Purpose: Enable "shortcut inspection" - skip reasoning if known fact found.
    """

    def __init__(self, question_id: str):
        """
        Initialize evidence store for a specific question.

        Args:
            question_id: Unique identifier for the question
        """
        self.question_id = question_id
        self._facts: Dict[str, Evidence] = {}  # fact_id -> Evidence
        self._answer_index: Dict[str, List[str]] = {}  # normalized_answer -> [fact_ids]
        self._question_index: Dict[str, str] = {}  # normalized_question -> fact_id

    def _normalize_text(self, text: str) -> str:
        """Normalize text for matching."""
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        # Remove punctuation for better matching
        text = re.sub(r"[^\w\s]", "", text)
        return text

    def add_evidence(self, evidence: Evidence) -> None:
        """
        Add verified evidence to the store.

        Args:
            evidence: Evidence object to store
        """
        self._facts[evidence.fact_id] = evidence

        # Index by normalized answer
        norm_answer = self._normalize_text(evidence.answer)
        if norm_answer not in self._answer_index:
            self._answer_index[norm_answer] = []
        self._answer_index[norm_answer].append(evidence.fact_id)

        # Index by normalized question
        norm_question = self._normalize_text(evidence.question)
        self._question_index[norm_question] = evidence.fact_id

    def lookup_by_question(self, question: str) -> Optional[Evidence]:
        """
        Look up evidence by question (for shortcut inspection).

        Args:
            question: Subquestion to look up

        Returns:
            Evidence if exact match found, None otherwise
        """
        norm_question = self._normalize_text(question)
        if norm_question in self._question_index:
            fact_id = self._question_index[norm_question]
            return self._facts.get(fact_id)
        return None

    def lookup_by_answer(self, answer: str) -> List[Evidence]:
        """
        Look up evidence by answer value.

        Args:
            answer: Answer to look up

        Returns:
            List of Evidence objects with matching answers
        """
        norm_answer = self._normalize_text(answer)
        if norm_answer in self._answer_index:
            fact_ids = self._answer_index[norm_answer]
            return [self._facts[fid] for fid in fact_ids if fid in self._facts]
        return []

    def lookup_similar_questions(
        self, question: str, threshold: float = 0.8
    ) -> List[Evidence]:
        """
        Find similar questions using fuzzy matching.

        Args:
            question: Query question
            threshold: Similarity threshold (0-1)

        Returns:
            List of Evidence objects with similar questions, sorted by confidence
        """
        norm_question = self._normalize_text(question)
        results = []

        for stored_question, fact_id in self._question_index.items():
            similarity = SequenceMatcher(None, norm_question, stored_question).ratio()
            if similarity >= threshold:
                evidence = self._facts.get(fact_id)
                if evidence:
                    results.append((evidence, similarity))

        # Sort by similarity (descending), then by confidence
        results.sort(key=lambda x: (x[1], x[0].confidence), reverse=True)
        return [e for e, _ in results]

    def get_all_evidence(self) -> List[Evidence]:
        """Get all stored evidence."""
        return list(self._facts.values())

    def get_evidence_by_index(self, subquestion_index: int) -> Optional[Evidence]:
        """
        Get evidence for a specific subquestion index.

        Args:
            subquestion_index: Index of the subquestion

        Returns:
            Evidence if found, None otherwise
        """
        for evidence in self._facts.values():
            if evidence.subquestion_index == subquestion_index:
                return evidence
        return None

    def get_evidence_summary(self) -> str:
        """
        Generate a summary of all stored evidence for context.

        Returns:
            Formatted string summary
        """
        if not self._facts:
            return "No evidence stored yet."

        lines = ["Known facts:"]
        # Sort by subquestion index for ordered presentation
        sorted_facts = sorted(
            self._facts.values(), key=lambda e: e.subquestion_index
        )
        for i, evidence in enumerate(sorted_facts, 1):
            lines.append(f"{i}. Q: {evidence.question}")
            lines.append(f"   A: {evidence.answer}")

        return "\n".join(lines)

    def get_facts_as_context(self) -> str:
        """
        Generate facts as context for LLM prompts.

        Returns:
            Formatted string suitable for prompt injection
        """
        if not self._facts:
            return ""

        lines = []
        sorted_facts = sorted(
            self._facts.values(), key=lambda e: e.subquestion_index
        )
        for evidence in sorted_facts:
            lines.append(f"- {evidence.question}: {evidence.answer}")

        return "\n".join(lines)

    def size(self) -> int:
        """Get the number of stored facts."""
        return len(self._facts)

    def clear(self) -> None:
        """Clear all stored evidence."""
        self._facts.clear()
        self._answer_index.clear()
        self._question_index.clear()

    def to_dict(self) -> Dict:
        """Convert store to dictionary for serialization."""
        return {
            "question_id": self.question_id,
            "facts": [e.to_dict() for e in self._facts.values()],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "EvidenceStore":
        """Create store from dictionary."""
        store = cls(data.get("question_id", ""))
        for fact_data in data.get("facts", []):
            store.add_evidence(Evidence.from_dict(fact_data))
        return store
