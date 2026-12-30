"""
Multi-template evaluation functions.
Supports the PRISMA GRPO template and v1–v5 XML layouts.
"""

import json
import re

from src import qa_scoring

# These names are also imported by the pipeline evaluator and Solver rewards.
normalize_answer = qa_scoring.normalize_answer
exact_match_score = qa_scoring.exact_match_score
f1_score = qa_scoring.f1_score


# ============================================================================
# Template-specific format checking functions
# ============================================================================

def format_score_grpo(prediction: str) -> float:
    """Check the PRISMA Solver reasoning, sources and answer fields."""
    pattern = r"""
        ^
        <reasoning>    [^<]*  </reasoning>
        \s*
        <sources>     [^<]*  </sources>
        \s*
        <answer>       [^<]*  </answer>
        $
    """
    match = re.fullmatch(pattern, prediction.strip(), re.DOTALL | re.VERBOSE)
    return 1.0 if match else 0.0


def format_score_v1(prediction):
    """Check format for v1: <plan><gold_docs><reason><answer>"""
    pattern = r"""
        ^
        <plan>       [^<]*  </plan>
        \s*
        <gold_docs>  [^<]*  </gold_docs>
        \s*
        <reason>     [^<]*  </reason>
        \s*
        <answer>     [^<]*  </answer>
        $
    """
    match = re.match(pattern, prediction, re.DOTALL | re.VERBOSE | re.MULTILINE)
    return 1.0 if match else 0.0


def format_score_v2(prediction):
    """Check format for v2: <gold_docs><reason><answer>"""
    pattern = r"""
        ^
        <gold_docs>  [^<]*  </gold_docs>
        \s*
        <reason>     [^<]*  </reason>
        \s*
        <answer>     [^<]*  </answer>
        $
    """
    match = re.match(pattern, prediction, re.DOTALL | re.VERBOSE | re.MULTILINE)
    return 1.0 if match else 0.0


def format_score_v3(prediction):
    """Check format for v3: <plan><reason><answer>"""
    pattern = r"""
        ^
        <plan>       [^<]*  </plan>
        \s*
        <reason>     [^<]*  </reason>
        \s*
        <answer>     [^<]*  </answer>
        $
    """
    match = re.match(pattern, prediction, re.DOTALL | re.VERBOSE | re.MULTILINE)
    return 1.0 if match else 0.0


def format_score_v4(prediction):
    """Check format for v4: <reason><answer>"""
    pattern = r"""
        ^
        <reason>     [^<]*  </reason>
        \s*
        <answer>     [^<]*  </answer>
        $
    """
    match = re.match(pattern, prediction, re.DOTALL | re.VERBOSE | re.MULTILINE)
    return 1.0 if match else 0.0


def format_score_v5(prediction):
    """Check format for v5: <answer> only"""
    pattern = r"""
        ^
        <answer>     [^<]*  </answer>
        $
    """
    match = re.match(pattern, prediction, re.DOTALL | re.VERBOSE | re.MULTILINE)
    return 1.0 if match else 0.0


# Map template version to format checking function
FORMAT_CHECKERS = {
    'grpo': format_score_grpo,
    'v1': format_score_v1,
    'v2': format_score_v2,
    'v3': format_score_v3,
    'v4': format_score_v4,
    'v5': format_score_v5,
}


def format_score(prediction, template_version='v1'):
    """
    Check if prediction matches the expected format for the given template version.

    Args:
        prediction: Model's response text
        template_version: Template version ('grpo' or 'v1' through 'v5')

    Returns:
        float: 1.0 if format is correct, 0.0 otherwise
    """
    if template_version not in FORMAT_CHECKERS:
        raise ValueError(f"Unknown template version: {template_version}")

    return FORMAT_CHECKERS[template_version](prediction)


# ============================================================================
# Answer extraction
# ============================================================================

def extract_answer(prediction):
    """Extract answer from <answer> tags."""
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1)
    else:
        return ''


def accuracy_score(prediction, ground_truths, template_version='v1'):
    """
    Calculate accuracy score.

    Args:
        prediction: Model's response text
        ground_truths: List of correct answers
        template_version: Template version (for future use)

    Returns:
        float: 1.0 if exact match, 0.0 otherwise
    """
    return exact_match_score(extract_answer(prediction), ground_truths)


# ============================================================================
# Relevance/Gold docs extraction
# ============================================================================

def extract_gold_docs(prediction):
    """Extract gold_docs from <gold_docs> tags (for v1 and v2)."""
    pattern = r"<gold_docs>\s*(.*?)\s*</gold_docs>"
    match = re.search(pattern, prediction, re.DOTALL | re.MULTILINE)
    if match:
        return match.group(1)
    else:
        return ''


def _grpo_relevance(prediction: str, ground_truths_list: list[int]) -> float:
    """Score a unique sources field with numeric IDs or [Doc_N] citations."""
    sources = re.findall(r"<sources>(.*?)</sources>", prediction, re.DOTALL)
    if len(sources) != 1:
        return 0.0
    support_ids = sources[0].strip()
    try:
        if re.fullmatch(r"\[Doc_[1-9]\d*\](?:\s*,\s*\[Doc_[1-9]\d*\])*", support_ids):
            support_ids_list = [
                int(doc) for doc in re.findall(r"\[Doc_(\d+)\]", support_ids)
            ]
        else:
            support_ids_list = json.loads(support_ids)
        if not isinstance(support_ids_list, list) or any(
            type(doc) is not int or doc < 1 for doc in support_ids_list
        ):
            return 0.0
        predicted = set(support_ids_list)
        expected = set(ground_truths_list)
        if predicted == expected:
            return 1.0
        return 0.5 if predicted & expected else 0.0
    except (TypeError, ValueError):
        return 0.0


def relevance_score(prediction, ground_truths_list, template_version='v1'):
    """
    Calculate relevance score for document selection.

    Args:
        prediction: Model's response text
        ground_truths_list: List of correct supporting document IDs
        template_version: Expected citation layout, grpo, v1 or v2.

    Returns:
        float: 1.0 if exact match, 0.5 if partial match, 0.0 if no match
    """
    if template_version == "grpo":
        return _grpo_relevance(prediction, ground_truths_list)
    # Only v1 and v2 have gold_docs
    if template_version not in ['v1', 'v2']:
        # For templates without gold_docs, we can't evaluate relevance
        # Return 1.0 to not penalize these templates
        return 1.0

    support_ids = extract_gold_docs(prediction)
    try:
        support_ids_list = json.loads(support_ids)
        support_ids_list = sorted(list(set(support_ids_list)))
        if support_ids_list == ground_truths_list:
            return 1.0
        elif len(set(support_ids_list) & set(ground_truths_list)) > 0:
            return 0.5
        else:
            return 0.0
    except:
        return 0.0


# ============================================================================
# Comprehensive scoring
# ============================================================================

def get_all_scores(prediction, answers_list, support_ids_list, template_version='v1'):
    """
    Calculate all scores for a prediction.

    Args:
        prediction: Model's response text
        answers_list: List of correct answers
        support_ids_list: List of correct supporting document IDs
        template_version: Template version

    Returns:
        dict: Dictionary with all scores
    """
    metrics = qa_scoring.score_answer(extract_answer(prediction), answers_list)

    format_score_now = format_score(prediction, template_version)
    relevance_score_now = relevance_score(prediction, support_ids_list, template_version)

    return {
        'em_score': float(metrics["em"]),
        'f1_score': metrics["f1"],
        'format_score': format_score_now,
        'accuracy_score': float(metrics["em"]),
        'relevance_score': relevance_score_now,
    }
