"""
Data types for the Context module.

Defines TrajectoryEvent, Trajectory, and Evidence dataclasses for tracking
execution traces and verified facts during pipeline runs.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
import uuid


EventType = Literal[
    "plan_start",
    "plan_complete",
    "plan_retry",
    "subquestion_start",
    "retrieval_complete",
    "execution_complete",
    "shortcut_hit",
    "shortcut_miss",
    "local_inspection",
    "global_inspection",
    "context_inspection",  # New: Inspector A (subquestion + retrieval check)
    "reasoning_inspection",  # New: Inspector B (answer quality check)
    "error",
]


@dataclass
class TrajectoryEvent:
    """Single event in the execution trajectory."""

    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    event_type: EventType = "plan_start"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Event-specific data
    subquestion_index: Optional[int] = None
    input_data: Optional[Dict[str, Any]] = None
    output_data: Optional[Dict[str, Any]] = None

    # Metadata
    model_name: Optional[str] = None
    latency_ms: Optional[float] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "subquestion_index": self.subquestion_index,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "model_name": self.model_name,
            "latency_ms": self.latency_ms,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrajectoryEvent":
        """Create a TrajectoryEvent from a dictionary."""
        return cls(
            event_id=data.get("event_id", str(uuid.uuid4())[:8]),
            event_type=data.get("event_type", "plan_start"),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            subquestion_index=data.get("subquestion_index"),
            input_data=data.get("input_data"),
            output_data=data.get("output_data"),
            model_name=data.get("model_name"),
            latency_ms=data.get("latency_ms"),
            error_message=data.get("error_message"),
        )


@dataclass
class Trajectory:
    """Complete trajectory for a single question."""

    trajectory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    question_id: str = ""
    question: str = ""
    events: List[TrajectoryEvent] = field(default_factory=list)

    # Final results
    final_answer: Optional[str] = None
    ground_truth_answers: List[str] = field(default_factory=list)

    # Inspection results
    local_inspection_result: Optional[Dict[str, Any]] = None
    global_inspection_result: Optional[Dict[str, Any]] = None

    # Status
    status: Literal["in_progress", "completed", "failed"] = "in_progress"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def add_event(self, event: TrajectoryEvent) -> None:
        """Add an event to the trajectory."""
        self.events.append(event)

    def get_events_by_type(self, event_type: EventType) -> List[TrajectoryEvent]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.event_type == event_type]

    def get_latest_event(self) -> Optional[TrajectoryEvent]:
        """Get the most recent event."""
        return self.events[-1] if self.events else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "trajectory_id": self.trajectory_id,
            "question_id": self.question_id,
            "question": self.question,
            "events": [e.to_dict() for e in self.events],
            "final_answer": self.final_answer,
            "ground_truth_answers": self.ground_truth_answers,
            "local_inspection_result": self.local_inspection_result,
            "global_inspection_result": self.global_inspection_result,
            "status": self.status,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Trajectory":
        """Create a Trajectory from a dictionary."""
        trajectory = cls(
            trajectory_id=data.get("trajectory_id", str(uuid.uuid4())),
            question_id=data.get("question_id", ""),
            question=data.get("question", ""),
            final_answer=data.get("final_answer"),
            ground_truth_answers=data.get("ground_truth_answers", []),
            local_inspection_result=data.get("local_inspection_result"),
            global_inspection_result=data.get("global_inspection_result"),
            status=data.get("status", "in_progress"),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )
        # Reconstruct events
        for event_data in data.get("events", []):
            trajectory.events.append(TrajectoryEvent.from_dict(event_data))
        return trajectory


@dataclass
class Evidence:
    """Verified fact stored in Evidence Store."""

    fact_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    question: str = ""  # The subquestion that produced this fact
    answer: str = ""  # The verified answer
    source_docs: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0  # Confidence score (0-1)
    subquestion_index: int = 0  # Which subquestion produced this
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "fact_id": self.fact_id,
            "question": self.question,
            "answer": self.answer,
            "source_docs": self.source_docs,
            "confidence": self.confidence,
            "subquestion_index": self.subquestion_index,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Evidence":
        """Create an Evidence from a dictionary."""
        return cls(
            fact_id=data.get("fact_id", str(uuid.uuid4())[:8]),
            question=data.get("question", ""),
            answer=data.get("answer", ""),
            source_docs=data.get("source_docs", []),
            confidence=data.get("confidence", 1.0),
            subquestion_index=data.get("subquestion_index", 0),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
        )
