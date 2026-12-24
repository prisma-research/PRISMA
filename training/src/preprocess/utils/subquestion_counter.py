"""
Subquestion Counter Utility

Provides functions to extract gold subquestion counts and supporting facts
from annotated datasets for training data augmentation.
"""

import json
from typing import Dict, List, Optional
import re


def load_annotated_data(annotated_file: str) -> Dict[str, Dict]:
    """
    Load annotated data file and create question_id -> data mapping.

    Args:
        annotated_file: Path to annotated JSONL file

    Returns:
        Dictionary mapping question ID to annotated data
    """
    annotated_map = {}

    with open(annotated_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            question_id = item.get('id')
            if question_id not in (None, ""):
                annotated_map[question_id] = item

    return annotated_map


def count_subquestions_from_annotated(
    question_id: str,
    annotated_map: Dict[str, Dict]
) -> Optional[int]:
    """
    Extract gold subquestion count from annotated data.

    Args:
        question_id: Question identifier
        annotated_map: Dictionary mapping question ID to annotated data

    Returns:
        Number of subquestions, or None if not found
    """
    if question_id in annotated_map:
        subquestions = annotated_map[question_id].get('subquestions', [])
        if isinstance(subquestions, list) and subquestions:
            return len(subquestions)
    return None


def extract_supporting_facts_from_annotated(
    question_id: str,
    annotated_map: Dict[str, Dict]
) -> Optional[List[str]]:
    """
    Extract gold supporting facts (document titles) from annotated data.

    Args:
        question_id: Question identifier
        annotated_map: Dictionary mapping question ID to annotated data

    Returns:
        List of document titles, or None if not found
    """
    if question_id in annotated_map:
        gold_docs = annotated_map[question_id].get('gold_doc', [])
        titles = [doc.get('title') for doc in gold_docs if 'title' in doc]
        return titles
    return None


def extract_count_from_planner_output(output: str) -> int:
    """
    Parse planner XML output to count subquestions.

    Args:
        output: Planner output in XML format

    Returns:
        Number of subquestions found
    """
    # Match <subquestion>...</subquestion> tags
    pattern = r'<subquestion>(.*?)</subquestion>'
    matches = re.findall(pattern, output, re.DOTALL)
    return len(matches)


def infer_subquestion_count(question: str, question_type: str = 'unknown') -> int:
    """
    Heuristic-based subquestion count inference.

    This is a fallback for questions without annotated data.
    Uses simple heuristics based on question complexity.

    Args:
        question: The question text
        question_type: Type of question (if available)

    Returns:
        Estimated number of subquestions (default: 2)
    """
    # Count question-like phrases that suggest multiple hops
    hop_indicators = [
        'who', 'what', 'where', 'when', 'which', 'whose',
        'the person', 'the place', 'the country', 'the city',
        'the organization', 'the company'
    ]

    question_lower = question.lower()
    hop_count = sum(1 for indicator in hop_indicators if indicator in question_lower)

    # Heuristic: more indicators suggest more hops
    if hop_count >= 4:
        return 4
    elif hop_count >= 3:
        return 3
    else:
        return 2  # Default to 2-hop


def get_gold_data(
    question_id: str,
    question: str,
    annotated_map: Dict[str, Dict],
    fallback_to_heuristic: bool = True
) -> tuple[int, List[str]]:
    """
    Get gold subquestion count and supporting facts for a question.

    Tries to get from annotated data first, falls back to heuristics if unavailable.

    Args:
        question_id: Question identifier
        question: Question text
        annotated_map: Dictionary mapping question ID to annotated data
        fallback_to_heuristic: Whether to use heuristic count if annotation not found

    Returns:
        Tuple of (gold_subquestion_count, gold_supporting_facts)
    """
    gold_count = count_subquestions_from_annotated(question_id, annotated_map)
    gold_titles = extract_supporting_facts_from_annotated(question_id, annotated_map)

    if gold_count is None and fallback_to_heuristic:
        gold_count = infer_subquestion_count(question)

    if gold_titles is None:
        gold_titles = []

    # Ensure count is at least 1
    if gold_count is None or gold_count < 1:
        gold_count = 2

    return gold_count, gold_titles
