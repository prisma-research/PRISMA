"""Evidence and decision from one collected Inspector interaction."""

import re

from src.inspection_outcomes import describe_outcome


def interaction(sample: dict) -> tuple[str, str]:
    """Read the actual prompt, preserving document limits and truncation."""
    turns = {}
    for msg in sample["messages"]:
        role = msg.get("role")
        if role in ("user", "assistant"):
            if role in turns or not isinstance(msg.get("content"), str):
                raise ValueError(f"Invalid {role} turn for {sample['id']!r}")
            turns[role] = msg["content"]
    return turns.get("user", ""), turns.get("assistant", "")


def render_hop(sample: dict, outcome: dict) -> str:
    """Keep the trajectory outcome separate from the current decision."""
    user, decision = interaction(sample)
    return (
        f"Inspector input for this hop\n{user or '(input unavailable)'}\n\n"
        f"Inspector decision\n{decision or '(decision unavailable)'}\n\n"
        f"Trajectory outcome (separate from hop quality)\n{describe_outcome(outcome)}"
    )


def invalid_citations(sample: dict) -> set[int]:
    """Check references against the numbered document block visible at this hop."""
    user, decision = interaction(sample)
    if not user.strip() or not decision.strip():
        raise ValueError(f"Missing Inspector interaction for {sample['id']!r}")
    _, marker, documents = user.partition("Retrieved Documents:\n")
    if not marker:
        raise ValueError(f"Missing visible document block for {sample['id']!r}")
    documents = documents.split("\n\nSolver's Response:", 1)[0]
    visible = {int(i) for i in re.findall(r"^\[(\d+)\] ", documents, re.MULTILINE)}
    if not visible and not documents.startswith(
        ("(No documents)", "(No documents retrieved)")
    ):
        raise ValueError(f"Unrecognized visible documents for {sample['id']!r}")
    cited = {
        int(i)
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", decision)
        for i in group.split(",")
    }
    return cited - visible
