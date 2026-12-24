"""
Context Manager - Central manager for execution context during pipeline runs.

Coordinates:
- TrajectoryStore: Persistent recording of execution traces
- EvidenceStore: Ephemeral storage of verified facts per question

Provides unified API for the Inspector to access trajectory and evidence.
"""

from typing import Dict, List, Optional, Any

from src.context.data_types import Trajectory, TrajectoryEvent, Evidence
from src.context.trajectory_store import TrajectoryStore
from src.context.evidence_store import EvidenceStore


class ContextManager:
    """
    Central manager for execution context during pipeline runs.

    Coordinates:
    - TrajectoryStore: Persistent recording of execution traces
    - EvidenceStore: Ephemeral storage of verified facts per question

    Provides unified API for the Inspector to access trajectory and evidence.
    """

    def __init__(self, output_dir: str, session_id: str = None):
        """
        Initialize context manager.

        Args:
            output_dir: Directory for trajectory persistence
            session_id: Optional session identifier
        """
        self.trajectory_store = TrajectoryStore(output_dir, session_id)
        self._evidence_stores: Dict[str, EvidenceStore] = {}
        self._current_question_id: Optional[str] = None

    # ==========================================
    # Trajectory Management
    # ==========================================

    def start_question(
        self,
        question_id: str,
        question: str,
        ground_truth_answers: List[str] = None,
    ) -> Trajectory:
        """
        Start processing a new question.

        Creates a new trajectory and evidence store for this question.

        Args:
            question_id: Unique question identifier
            question: The multi-hop question
            ground_truth_answers: Optional ground truth

        Returns:
            New Trajectory object
        """
        self._current_question_id = str(question_id)

        # Create new evidence store for this question (ephemeral)
        self._evidence_stores[self._current_question_id] = EvidenceStore(
            self._current_question_id
        )

        # Start trajectory recording
        return self.trajectory_store.start_trajectory(
            self._current_question_id, question, ground_truth_answers
        )

    def record_plan_event(
        self,
        subquestions: List[str],
        reasoning: str,
        raw_response: str,
        retry_count: int = 0,
    ) -> None:
        """
        Record a planning event.

        Args:
            subquestions: Generated subquestions
            reasoning: Planner reasoning
            raw_response: Raw planner output
            retry_count: Number of retries so far
        """
        event_type = "plan_retry" if retry_count > 0 else "plan_complete"
        event = TrajectoryEvent(
            event_type=event_type,
            input_data={"retry_count": retry_count},
            output_data={
                "subquestions": subquestions,
                "reasoning": reasoning,
                "raw_response": raw_response,
            },
        )
        self.trajectory_store.record_event(event)

    def record_retrieval_event(
        self,
        subquestion_index: int,
        query: str,
        retrieved_docs: List[Dict],
        latency_ms: float = None,
    ) -> None:
        """
        Record a retrieval event.

        Args:
            subquestion_index: Index of the subquestion
            query: The retrieval query
            retrieved_docs: List of retrieved documents
            latency_ms: Retrieval latency
        """
        event = TrajectoryEvent(
            event_type="retrieval_complete",
            subquestion_index=subquestion_index,
            input_data={"query": query},
            output_data={
                "num_docs": len(retrieved_docs),
                "doc_ids": [d.get("id", "") for d in retrieved_docs],
                "doc_titles": [d.get("title", "") for d in retrieved_docs],
            },
            latency_ms=latency_ms,
        )
        self.trajectory_store.record_event(event)

    def record_execution_event(
        self,
        subquestion_index: int,
        subquestion: str,
        answer: str,
        raw_response: str,
        sources: str = None,
        latency_ms: float = None,
    ) -> None:
        """
        Record an execution event and store the answer as evidence.

        Args:
            subquestion_index: Index of the subquestion
            subquestion: The subquestion text
            answer: Extracted answer
            raw_response: Raw solver output
            sources: Source document citations
            latency_ms: Execution latency
        """
        event = TrajectoryEvent(
            event_type="execution_complete",
            subquestion_index=subquestion_index,
            input_data={"subquestion": subquestion},
            output_data={
                "answer": answer,
                "sources": sources,
                "raw_response": raw_response,
            },
            latency_ms=latency_ms,
        )
        self.trajectory_store.record_event(event)

        # Store answer as evidence for shortcut inspection
        if self._current_question_id:
            evidence = Evidence(
                question=subquestion,
                answer=answer,
                subquestion_index=subquestion_index,
            )
            self.get_evidence_store().add_evidence(evidence)

    def record_shortcut_event(
        self,
        subquestion: str,
        hit: bool,
        cached_answer: str = None,
    ) -> None:
        """
        Record a shortcut inspection event.

        Args:
            subquestion: The subquestion being checked
            hit: Whether a cache hit occurred
            cached_answer: The cached answer if hit
        """
        event_type = "shortcut_hit" if hit else "shortcut_miss"
        event = TrajectoryEvent(
            event_type=event_type,
            input_data={"subquestion": subquestion},
            output_data={"cached_answer": cached_answer} if hit else None,
        )
        self.trajectory_store.record_event(event)

    def record_inspection_event(
        self,
        stage: str,
        input_data: Dict,
        output_data: Dict,
        latency_ms: float = None,
    ) -> None:
        """
        Record a inspection event.

        Args:
            stage: "local" or "global"
            input_data: Input to the inspector
            output_data: Inspector output
            latency_ms: Inspection latency
        """
        event_type = f"{stage}_inspection"
        event = TrajectoryEvent(
            event_type=event_type,
            input_data=input_data,
            output_data=output_data,
            latency_ms=latency_ms,
        )
        self.trajectory_store.record_event(event)

    # ==========================================
    # New 2-Stage Local Inspector Recording
    # ==========================================

    def record_context_inspection(
        self,
        subquestion_index: int,
        subquestion: str,
        num_docs: int,
        error_stage: str,
        explanation: str,
        latency_ms: float = None,
    ) -> None:
        """
        Record a plan+retrieval inspection event (Inspector A).

        Args:
            subquestion_index: Index of the subquestion
            subquestion: The subquestion being checked
            num_docs: Number of retrieved documents
            error_stage: Error stage (none, subquestion, retrieval)
            explanation: Explanation of the error
            latency_ms: Inspection latency
        """
        event = TrajectoryEvent(
            event_type="context_inspection",
            subquestion_index=subquestion_index,
            input_data={
                "subquestion": subquestion,
                "num_docs": num_docs,
            },
            output_data={
                "error_stage": error_stage,
                "explanation": explanation,
                "has_error": error_stage != "none",
            },
            latency_ms=latency_ms,
        )
        self.trajectory_store.record_event(event)

    def record_reasoning_inspection(
        self,
        subquestion_index: int,
        subquestion: str,
        answer: str,
        error_stage: str,
        explanation: str,
        latency_ms: float = None,
    ) -> None:
        """
        Record an execution inspection event (Inspector B).

        Args:
            subquestion_index: Index of the subquestion
            subquestion: The subquestion
            answer: The extracted answer being checked
            error_stage: Error stage (none, reasoning, extraction)
            explanation: Explanation of the error
            latency_ms: Inspection latency
        """
        event = TrajectoryEvent(
            event_type="reasoning_inspection",
            subquestion_index=subquestion_index,
            input_data={
                "subquestion": subquestion,
                "answer": answer,
            },
            output_data={
                "error_stage": error_stage,
                "explanation": explanation,
                "has_error": error_stage != "none",
            },
            latency_ms=latency_ms,
        )
        self.trajectory_store.record_event(event)

    def complete_question(
        self,
        final_answer: str,
        local_inspection: Dict = None,
        global_inspection: Dict = None,
    ) -> Trajectory:
        """
        Complete processing for the current question.

        Saves trajectory and cleans up evidence store.

        Args:
            final_answer: The final answer
            local_inspection: Local inspection result
            global_inspection: Global inspection result

        Returns:
            Completed Trajectory
        """
        # Complete trajectory
        trajectory = self.trajectory_store.complete_trajectory(
            final_answer, local_inspection, global_inspection
        )

        # Clean up ephemeral evidence store
        if self._current_question_id in self._evidence_stores:
            del self._evidence_stores[self._current_question_id]
        self._current_question_id = None

        return trajectory

    def fail_question(self, error_message: str) -> Trajectory:
        """
        Mark current question as failed.

        Args:
            error_message: Description of the failure

        Returns:
            Failed Trajectory
        """
        trajectory = self.trajectory_store.fail_trajectory(error_message)

        # Clean up evidence store
        if self._current_question_id in self._evidence_stores:
            del self._evidence_stores[self._current_question_id]
        self._current_question_id = None

        return trajectory

    # ==========================================
    # Evidence Store Access
    # ==========================================

    def get_evidence_store(self) -> Optional[EvidenceStore]:
        """Get the evidence store for the current question."""
        if self._current_question_id:
            return self._evidence_stores.get(self._current_question_id)
        return None

    def lookup_evidence(self, question: str) -> Optional[Evidence]:
        """
        Look up evidence for shortcut inspection.

        Args:
            question: Subquestion to look up

        Returns:
            Evidence if found, None otherwise
        """
        store = self.get_evidence_store()
        if store:
            return store.lookup_by_question(question)
        return None

    def add_evidence(
        self,
        question: str,
        answer: str,
        subquestion_index: int,
        confidence: float = 1.0,
        source_docs: List[Dict] = None,
    ) -> None:
        """
        Add evidence to the current question's store.

        Args:
            question: The subquestion
            answer: The answer
            subquestion_index: Index of the subquestion
            confidence: Confidence score
            source_docs: Supporting documents
        """
        store = self.get_evidence_store()
        if store:
            evidence = Evidence(
                question=question,
                answer=answer,
                subquestion_index=subquestion_index,
                confidence=confidence,
                source_docs=source_docs or [],
            )
            store.add_evidence(evidence)

    # ==========================================
    # Trajectory Access for Inspection
    # ==========================================

    def get_current_trajectory(self) -> Optional[Trajectory]:
        """Get the current active trajectory."""
        return self.trajectory_store.get_current_trajectory()

    def get_trajectory_summary(self) -> str:
        """
        Get a formatted summary of the current trajectory for global inspection.

        Returns:
            Formatted string summary
        """
        return self.trajectory_store.get_trajectory_summary()

    def get_execution_context(self) -> Dict[str, Any]:
        """
        Get full execution context for global inspection.

        Returns:
            Dictionary with all context data
        """
        trajectory = self.get_current_trajectory()
        evidence_store = self.get_evidence_store()

        return {
            "trajectory": trajectory.to_dict() if trajectory else None,
            "evidence_summary": (
                evidence_store.get_evidence_summary() if evidence_store else ""
            ),
            "question": trajectory.question if trajectory else "",
            "events": [e.to_dict() for e in trajectory.events] if trajectory else [],
        }

    def get_answers_so_far(self) -> List[str]:
        """
        Get all answers collected so far for placeholder replacement.

        Returns:
            List of answers in order of subquestion index
        """
        trajectory = self.get_current_trajectory()
        if not trajectory:
            return []

        # Collect answers from execution events
        answers = []
        execution_events = trajectory.get_events_by_type("execution_complete")
        for event in sorted(
            execution_events, key=lambda e: e.subquestion_index or 0
        ):
            if event.output_data and "answer" in event.output_data:
                answers.append(event.output_data["answer"])

        # Also check shortcut hits
        shortcut_events = trajectory.get_events_by_type("shortcut_hit")
        for event in sorted(
            shortcut_events, key=lambda e: e.subquestion_index or 0
        ):
            if event.output_data and "cached_answer" in event.output_data:
                answers.append(event.output_data["cached_answer"])

        return answers

    # ==========================================
    # Statistics and Info
    # ==========================================

    def get_statistics(self) -> Dict:
        """Get statistics about the current session."""
        stats = self.trajectory_store.get_statistics()
        stats["current_question_id"] = self._current_question_id
        stats["active_evidence_stores"] = len(self._evidence_stores)
        return stats
