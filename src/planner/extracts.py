"""
Extraction utilities for planner outputs.

Handles parsing XML-formatted planner outputs to extract reasoning and subquestions.
"""

import re
from typing import List


def extract_reasoning(prediction: str) -> str:
    """
    Extract reasoning text from planner output.

    Args:
        prediction: Planner output string with <reasoning> tags

    Returns:
        Extracted reasoning string, or empty string if not found
    """
    pattern = r"<reasoning>\s*(.*?)\s*</reasoning>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return ''


def extract_subquestions(prediction: str) -> List[str]:
    """
    Extract list of subquestions from planner output.

    Args:
        prediction: Planner output string with <subquestions> and <subquestion> tags

    Returns:
        List of subquestion strings in order
    """
    # Extract the <subquestions> block
    subquestions_pattern = r"<subquestions>\s*(.*?)\s*</subquestions>"
    subquestions_match = re.search(subquestions_pattern, prediction, re.DOTALL | re.MULTILINE)

    if not subquestions_match:
        return []

    subquestions_block = subquestions_match.group(1)

    # Extract individual <subquestion> tags
    subquestion_pattern = r"<subquestion>\s*(.*?)\s*</subquestion>"
    subquestions = re.findall(subquestion_pattern, subquestions_block, re.DOTALL | re.MULTILINE)

    return [sq.strip() for sq in subquestions]
