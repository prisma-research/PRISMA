"""Resolve numbered bridge references in auxiliary trace tools."""

import re
from collections.abc import Sequence

_REFERENCE = re.compile(r"\[answer_?(\d+)\]", re.I)


def find_placeholder_indices(text: str) -> list[int]:
    return [int(m[1]) for m in _REFERENCE.finditer(text)]


def replace_answer_placeholders(text: str, answers: Sequence[str]) -> str:
    """Substitute in one pass, preserving unresolved references."""
    def fill(match: re.Match) -> str:
        index = int(match[1])
        return answers[index - 1] if 1 <= index <= len(answers) else match[0]

    return _REFERENCE.sub(fill, text)


def has_failed_bridge(text: str, answers: Sequence[str], refusals: Sequence[str]) -> bool:
    """Check direct references and refusal text copied into a rewritten query."""
    referenced = set(find_placeholder_indices(text))
    if any(i < 1 or i > len(answers) for i in referenced):
        return True
    for index, answer in enumerate(answers, 1):
        value = (answer or "").strip().casefold()
        if not value:
            if index in referenced:
                return True
            continue
        if any(phrase in value for phrase in refusals):
            if index in referenced or value in text.casefold():
                return True
    return False
