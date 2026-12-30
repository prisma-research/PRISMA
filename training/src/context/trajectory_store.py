"""
Trajectory Store - Persistent store for execution trajectories.

Uses synchronous writes for durability (blocking I/O).
Stores trajectories as JSONL for easy streaming and recovery.
"""

import json
import os
from typing import Dict, List, Optional
from datetime import datetime

from src.context.data_types import Trajectory, TrajectoryEvent


class TrajectoryStore:
    """
    Persistent store for execution trajectories.

    Uses synchronous writes for durability (blocking I/O).
    Stores trajectories as JSONL for easy streaming and recovery.
    """

    def __init__(self, output_dir: str, session_id: str = None):
        """
        Initialize trajectory store.

        Args:
            output_dir: Directory for storing trajectory files
            session_id: Optional session identifier (defaults to timestamp)
        """
        self.output_dir = output_dir
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # File paths
        self.trajectory_file = os.path.join(
            output_dir, f"trajectories_{self.session_id}.jsonl"
        )
        self.events_file = os.path.join(
            output_dir, f"events_{self.session_id}.jsonl"
        )

        # In-memory cache of current trajectory
        self._current_trajectory: Optional[Trajectory] = None
        self._trajectories: Dict[str, Trajectory] = {}

    def start_trajectory(
        self,
        question_id: str,
        question: str,
        ground_truth_answers: List[str] = None,
    ) -> Trajectory:
        """
        Start recording a new trajectory.

        Args:
            question_id: Unique question identifier
            question: The multi-hop question
            ground_truth_answers: Optional ground truth for evaluation

        Returns:
            New Trajectory object
        """
        trajectory = Trajectory(
            question_id=question_id,
            question=question,
            ground_truth_answers=ground_truth_answers or [],
        )
        self._current_trajectory = trajectory
        self._trajectories[trajectory.trajectory_id] = trajectory

        # Record start event
        start_event = TrajectoryEvent(
            event_type="plan_start",
            input_data={"question": question, "question_id": question_id},
        )
        self.record_event(start_event)

        return trajectory

    def record_event(self, event: TrajectoryEvent) -> None:
        """
        Record an event to the current trajectory (synchronous write).

        Args:
            event: TrajectoryEvent to record
        """
        if self._current_trajectory is None:
            raise RuntimeError("No active trajectory. Call start_trajectory first.")

        # Add to in-memory trajectory
        self._current_trajectory.add_event(event)

        # Synchronous write to events file
        with open(self.events_file, "a") as f:
            event_data = {
                "trajectory_id": self._current_trajectory.trajectory_id,
                "question_id": self._current_trajectory.question_id,
                **event.to_dict(),
            }
            f.write(json.dumps(event_data, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # Force write to disk

    def complete_trajectory(
        self,
        final_answer: str = None,
        local_inspection: Dict = None,
        global_inspection: Dict = None,
    ) -> Trajectory:
        """
        Complete the current trajectory and save to disk.

        Args:
            final_answer: The final answer produced
            local_inspection: Local inspection result
            global_inspection: Global inspection result

        Returns:
            Completed Trajectory object
        """
        if self._current_trajectory is None:
            raise RuntimeError("No active trajectory.")

        trajectory = self._current_trajectory
        trajectory.status = "completed"
        trajectory.final_answer = final_answer
        trajectory.local_inspection_result = local_inspection
        trajectory.global_inspection_result = global_inspection

        # Synchronous write full trajectory
        with open(self.trajectory_file, "a") as f:
            f.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        self._current_trajectory = None
        return trajectory

    def fail_trajectory(self, error_message: str) -> Trajectory:
        """
        Mark current trajectory as failed.

        Args:
            error_message: Description of the failure

        Returns:
            Failed Trajectory object
        """
        if self._current_trajectory is None:
            raise RuntimeError("No active trajectory.")

        trajectory = self._current_trajectory
        trajectory.status = "failed"

        # Record error event
        error_event = TrajectoryEvent(
            event_type="error",
            error_message=error_message,
        )
        self.record_event(error_event)

        # Save failed trajectory
        with open(self.trajectory_file, "a") as f:
            f.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

        self._current_trajectory = None
        return trajectory

    def get_current_trajectory(self) -> Optional[Trajectory]:
        """Get the current active trajectory."""
        return self._current_trajectory

    def get_trajectory(self, trajectory_id: str) -> Optional[Trajectory]:
        """Get a specific trajectory by ID."""
        return self._trajectories.get(trajectory_id)

    def load_trajectories(self) -> List[Trajectory]:
        """
        Load all trajectories from disk.

        Returns:
            List of Trajectory objects
        """
        trajectories = []
        if os.path.exists(self.trajectory_file):
            with open(self.trajectory_file, "r") as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line)
                            trajectory = Trajectory.from_dict(data)
                            trajectories.append(trajectory)
                            self._trajectories[trajectory.trajectory_id] = trajectory
                        except json.JSONDecodeError:
                            continue
        return trajectories

    def load_events(self) -> List[Dict]:
        """
        Load all events from disk.

        Returns:
            List of event dictionaries
        """
        events = []
        if os.path.exists(self.events_file):
            with open(self.events_file, "r") as f:
                for line in f:
                    if line.strip():
                        try:
                            events.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        return events

    def get_trajectory_summary(self, trajectory: Trajectory = None) -> str:
        """
        Get a formatted summary of a trajectory for global inspection.

        Args:
            trajectory: Trajectory to summarize (uses current if not provided)

        Returns:
            Formatted string summary
        """
        if trajectory is None:
            trajectory = self._current_trajectory
        if trajectory is None:
            return "No active trajectory."

        lines = [
            f"Question: {trajectory.question}",
            f"Status: {trajectory.status}",
            f"Events: {len(trajectory.events)}",
            "",
            "Event Timeline:",
        ]

        for i, event in enumerate(trajectory.events):
            event_line = f"  {i + 1}. [{event.event_type}]"
            if event.subquestion_index is not None:
                event_line += f" (subq {event.subquestion_index + 1})"

            lines.append(event_line)

            # Add relevant output data
            if event.output_data:
                if "answer" in event.output_data:
                    lines.append(f"      Answer: {event.output_data['answer']}")
                if "subquestions" in event.output_data:
                    lines.append(
                        f"      Subquestions: {len(event.output_data['subquestions'])}"
                    )
                if "valid" in event.output_data:
                    lines.append(f"      Valid: {event.output_data['valid']}")

            if event.error_message:
                lines.append(f"      Error: {event.error_message}")

        if trajectory.final_answer:
            lines.append("")
            lines.append(f"Final Answer: {trajectory.final_answer}")

        return "\n".join(lines)

    def get_statistics(self) -> Dict:
        """
        Get statistics about stored trajectories.

        Returns:
            Dictionary with statistics
        """
        trajectories = self.load_trajectories()
        completed = sum(1 for t in trajectories if t.status == "completed")
        failed = sum(1 for t in trajectories if t.status == "failed")

        return {
            "total": len(trajectories),
            "completed": completed,
            "failed": failed,
            "in_progress": len(trajectories) - completed - failed,
            "session_id": self.session_id,
            "output_dir": self.output_dir,
        }
