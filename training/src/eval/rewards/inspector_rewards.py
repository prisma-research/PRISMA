"""Inspector rewards for context and answer verification.

The Appendix A preset uses format, exact teacher-stage agreement, and the
preferred word range. Binary error detection and continuous length scores
remain available for historical experiments.
"""

import re
import json
from typing import List, Dict, Optional, Tuple


# ========================================
# Constants
# ========================================

# Valid error stages by task type
VALID_ERROR_STAGES = {
    "plan_retrieval": ["none", "subquestion", "retrieval"],
    "execution": ["none", "reasoning", "extraction"],
}

# Valid error types by error stage (simplified for conservative detection)
VALID_ERROR_TYPES = {
    # ContextInspector: Plan errors - RARE, only for logically broken subquestions
    "subquestion": [
        "wrong_entity_reference",    # [ANSWER_X] clearly points to wrong entity
        "missing_qualifier",         # Critical constraint completely lost
        "wrong_relation_direction",  # Completely reversed relationship
        "placeholder_unresolved",    # [ANSWER_X] references non-existent answer
    ],
    # ContextInspector: Retrieval errors - USE SPARINGLY, only when CORE info missing
    "retrieval": [
        "missing_entity",           # Main entity not in ANY document
        "missing_attribute",        # Entity found but specific attribute nowhere
    ],
    # ReasoningInspector: Reasoning errors - BE VERY CONSERVATIVE
    "reasoning": [
        "unsupported",              # Answer appears NOWHERE in documents
        "binding_mismatch",         # HIGH BAR: explicit entity mismatch with evidence
        "type_mismatch",            # EXTREME CAUTION: clear type conflict only
        "false_refusal",            # Solver refused but answer exists (effective)
        "contradicts_docs",         # Clear contradiction with document text
    ],
    # ReasoningInspector: Extraction errors - RARELY NEEDED
    "extraction": [
        "too_verbose",              # Long explanation when short answer expected
        "multiple_entities",        # Lists many when single expected
    ],
}


# ========================================
# Extraction Functions
# ========================================

def extract_task_type(prediction: str) -> Optional[str]:
    """Extract task type from prediction (plan_retrieval or execution)."""
    match = re.search(r"<task_type>\s*(plan_retrieval|execution)\s*</task_type>", prediction, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    # Infer from error_stage if task_type not present
    error_stage = extract_error_stage(prediction)
    if error_stage in ["subquestion", "retrieval"]:
        return "plan_retrieval"
    elif error_stage in ["reasoning", "extraction"]:
        return "execution"
    return None


def extract_error_stage(prediction: str) -> Optional[str]:
    """Extract error_stage from prediction."""
    match = re.search(r"<error_stage>\s*(\w+)\s*</error_stage>", prediction, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None


def extract_error_type(prediction: str) -> Optional[str]:
    """Extract error_type from prediction."""
    match = re.search(r"<error_type>\s*(\w+|null)\s*</error_type>", prediction, re.IGNORECASE)
    if match:
        value = match.group(1).lower()
        return None if value == "null" else value
    return None


def extract_explanation(prediction: str) -> Optional[str]:
    """Extract explanation from prediction."""
    match = re.search(r"<explanation>\s*(.*?)\s*</explanation>", prediction, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def extract_evidence_doc_ids(prediction: str) -> List[int]:
    """Extract evidence_doc_ids from prediction."""
    match = re.search(r"<evidence_doc_ids>\s*(.*?)\s*</evidence_doc_ids>", prediction, re.DOTALL | re.IGNORECASE)
    if match:
        content = match.group(1).strip()
        if content in ["[]", "null", "N/A", ""]:
            return []
        try:
            ids = json.loads(content)
            if isinstance(ids, list):
                return [int(i) for i in ids]
        except:
            # Try to extract numbers from the string
            numbers = re.findall(r"\d+", content)
            return [int(n) for n in numbers]
    return []


def extract_correct_evidence_quote(prediction: str) -> Optional[str]:
    """Extract correct_evidence_quote from prediction."""
    match = re.search(r"<correct_evidence_quote>\s*(.*?)\s*</correct_evidence_quote>", prediction, re.DOTALL | re.IGNORECASE)
    if match:
        content = match.group(1).strip()
        if content in ["N/A", "null", ""]:
            return None
        return content
    return None


def extract_suggested_fix(prediction: str) -> Optional[str]:
    """Extract suggested_fix from prediction (ContextInspector only)."""
    match = re.search(r"<suggested_fix>\s*(.*?)\s*</suggested_fix>", prediction, re.DOTALL | re.IGNORECASE)
    if match:
        content = match.group(1).strip()
        if content in ["N/A", "null", ""]:
            return None
        return content
    return None


# ========================================
# Scoring Functions
# ========================================

def format_score(prediction: str) -> float:
    """
    Check if output has correct XML format (SIMPLIFIED VERSION).

    Required fields for simplified format:
    - <error_stage>: must be present and valid
    - <explanation>: must be present

    Returns:
        1.0 if format is correct, 0.0 otherwise
    """
    # Check required fields
    has_error_stage = bool(re.search(r"<error_stage>.*?</error_stage>", prediction, re.DOTALL | re.IGNORECASE))
    has_explanation = bool(re.search(r"<explanation>.*?</explanation>", prediction, re.DOTALL | re.IGNORECASE))

    if not (has_error_stage and has_explanation):
        return 0.0

    # Validate error_stage value
    error_stage = extract_error_stage(prediction)
    all_valid_stages = ["none", "subquestion", "retrieval", "reasoning", "extraction"]
    if error_stage not in all_valid_stages:
        return 0.0

    return 1.0


def error_detection_score(prediction: str, gold_has_error: bool) -> float:
    """
    Check if inspector correctly detects error presence.

    Args:
        prediction: Inspector output string
        gold_has_error: Ground truth - True if there should be an error

    Returns:
        1.0 if detection is correct, 0.0 otherwise
    """
    error_stage = extract_error_stage(prediction)
    if error_stage is None:
        return 0.0

    pred_has_error = error_stage != "none"
    return 1.0 if pred_has_error == gold_has_error else 0.0


def error_type_score(prediction: str, gold_error_type: Optional[str]) -> float:
    """
    Check if inspector correctly classifies error type.

    Only evaluated when gold_error_type is not None (i.e., there's an error).

    Args:
        prediction: Inspector output string
        gold_error_type: Ground truth error type (None if no error)

    Returns:
        1.0 if type matches, 0.0 otherwise
        Returns 1.0 if gold_error_type is None (no error to classify)
    """
    if gold_error_type is None:
        # No error to classify - automatic pass
        return 1.0

    pred_error_type = extract_error_type(prediction)
    if pred_error_type is None:
        return 0.0

    # Exact match
    if pred_error_type == gold_error_type:
        return 1.0

    # Partial credit for same category (reasoning vs extraction)
    pred_stage = extract_error_stage(prediction)
    gold_stage = _get_stage_for_error_type(gold_error_type)
    if pred_stage == gold_stage:
        return 0.5  # Same category, wrong specific type

    return 0.0


def _get_stage_for_error_type(error_type: str) -> Optional[str]:
    """Get the error stage that contains this error type."""
    for stage, types in VALID_ERROR_TYPES.items():
        if error_type in types:
            return stage
    return None


def evidence_quality_score(
    prediction: str,
    gold_evidence_doc_ids: List[int],
    documents: List[Dict],
) -> float:
    """
    Evaluate quality of evidence extraction.

    Scores:
    - 0.5 for correct evidence_doc_ids (Jaccard similarity)
    - 0.5 for correct_evidence_quote appearing in documents

    Args:
        prediction: Inspector output string
        gold_evidence_doc_ids: Ground truth evidence document IDs
        documents: List of documents for quote verification

    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0

    # Score evidence_doc_ids (Jaccard similarity)
    pred_ids = set(extract_evidence_doc_ids(prediction))
    gold_ids = set(gold_evidence_doc_ids)

    if len(gold_ids) == 0 and len(pred_ids) == 0:
        # Both empty - correct
        score += 0.5
    elif len(gold_ids) == 0 or len(pred_ids) == 0:
        # One empty, one not - partial credit for recall/precision
        score += 0.0
    else:
        # Jaccard similarity
        intersection = len(pred_ids & gold_ids)
        union = len(pred_ids | gold_ids)
        jaccard = intersection / union if union > 0 else 0.0
        score += 0.5 * jaccard

    # Score evidence quote
    quote = extract_correct_evidence_quote(prediction)
    if quote is None:
        if len(gold_evidence_doc_ids) == 0:
            # No quote needed and none provided
            score += 0.5
    else:
        # Check if quote appears in any document
        quote_found = False
        quote_lower = quote.lower()
        for doc in documents:
            doc_text = doc.get("contents", doc.get("paragraph_text", doc.get("text", ""))) or ""
            if quote_lower in doc_text.lower():
                quote_found = True
                break
        if quote_found:
            score += 0.5

    return score


# ========================================
# Reward Functions (for GRPO training)
# ========================================

def format_reward(completions, **kwargs) -> List[float]:
    """
    Reward for correct output format.

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct format, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    scores = []
    for content in completion_contents:
        scores.append(format_score(content))
    return scores


def _labeled_responses(completions, gold_error_stage):
    """Pair each generated answer with its teacher label."""
    stages = {"none", "subquestion", "retrieval", "reasoning", "extraction"}
    for completion, stage in zip(completions, gold_error_stage, strict=True):
        if stage not in stages:
            raise ValueError(f"Unknown gold_error_stage: {stage!r}")
        text = completion if isinstance(completion, str) else completion[0]["content"]
        yield text, stage


def stage_match_reward(completions, gold_error_stage, **kwargs) -> List[float]:
    """Award one point for the teacher's exact error stage."""
    return [
        float(extract_error_stage(text) == target)
        for text, target in _labeled_responses(completions, gold_error_stage)
    ]


def preferred_length_reward(completions, gold_error_stage, **kwargs) -> List[float]:
    """Score the preferred word interval independently of the stage prediction."""
    scores = []
    for text, target in _labeled_responses(completions, gold_error_stage):
        words = len((extract_explanation(text) or "").split())
        preferred = 1 <= words <= 3 if target == "none" else 15 <= words <= 50
        scores.append(float(preferred))
    return scores


def error_detection_reward(completions, gold_has_error, **kwargs) -> List[float]:
    """
    Reward for correct error detection.

    Args:
        completions: List of completion strings or list of message dicts
        gold_has_error: List of booleans indicating if there's an error
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct detection, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    scores = []
    for content, has_error in zip(completion_contents, gold_has_error):
        scores.append(error_detection_score(content, has_error))
    return scores


def explanation_length_reward(completions, gold_has_error, **kwargs) -> List[float]:
    """
    Simple continuous reward based on explanation length.

    IMPORTANT: Only rewards appropriate length if error detection is CORRECT.
    - If wrong prediction: low score (0.2)
    - If correct prediction: reward appropriate length

    Expected lengths:
    - Correct + no error: "OK" (1-5 words) → high score
    - Correct + has error: Brief explanation (15-50 words) → high score

    Provides variance to prevent zero-std problem in GRPO.
    Returns continuous scores 0.0-1.0
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    scores = []
    for content, has_error in zip(completion_contents, gold_has_error):
        explanation = extract_explanation(content)
        error_stage = extract_error_stage(content)

        if not explanation or error_stage is None:
            scores.append(0.0)
            continue

        # Check if prediction is correct
        pred_has_error = (error_stage != 'none')
        is_correct = (pred_has_error == has_error)

        if not is_correct:
            # Wrong prediction → low score regardless of length
            scores.append(0.0)
            continue

        # Correct prediction → reward appropriate length
        length = len(explanation.split())

        if not has_error:
            # Gold: no error, Pred: no error (correct!)
            # Should be very brief (just "OK")
            if length <= 3:
                score = 1.0
            elif length <= 10:
                score = 0.8
            else:
                score = max(0.5, 1.0 - (length - 10) / 20 * 0.5)
        else:
            # Gold: has error, Pred: has error (correct!)
            # Should have moderate detail (15-50 words optimal)
            if length < 10:
                score = length / 10 * 0.6  # Too brief: 0.0-0.6
            elif 15 <= length <= 50:
                score = 1.0  # Optimal
            elif 10 <= length < 15:
                score = 0.6 + (length - 10) / 5 * 0.4  # Getting better: 0.6-1.0
            elif 50 < length <= 80:
                score = 1.0 - (length - 50) / 30 * 0.3  # Getting verbose: 1.0-0.7
            else:
                score = max(0.4, 0.7 - (length - 80) / 40 * 0.3)  # Too verbose: 0.7-0.4

        scores.append(score)

    return scores


# ========================================
# UNUSED REWARD FUNCTIONS (Not used in simplified format)
# ========================================
# The following reward functions are commented out because they require
# error_type and evidence_doc_ids which are not in the simplified format.

# def error_type_reward(completions, gold_error_type, **kwargs) -> List[float]:
#     """UNUSED - error_type not in simplified format"""
#     pass

# def evidence_quality_reward(completions, gold_evidence_doc_ids, documents, **kwargs) -> List[float]:
#     """UNUSED - evidence_doc_ids not in simplified format"""
#     pass

# def bonus_reward(completions, gold_has_error, **kwargs) -> List[float]:
#     """UNUSED - bonus not applicable in simplified format"""
#     pass
