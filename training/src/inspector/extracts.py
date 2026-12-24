"""
Inspector Extracts - XML extraction functions for inspector outputs.

Provides extraction functions for all inspection stages:
- extract_validation_result: Local inspection (legacy)
- extract_shortcut_result: Shortcut inspection (disabled)
- extract_global_inspection_result: Global inspection (disabled for now)
- extract_inspection_result: Unified extraction for new 2-stage local inspectors
"""

import re
from typing import Dict, Any, List


def extract_validation_result(response: str) -> Dict[str, Any]:
    """
    Extract local inspection validation result.

    Args:
        response: Inspector output with <validation> tags

    Returns:
        Dict with 'valid', 'issues', 'feedback', 'raw_response'
    """
    result = {
        "valid": False,
        "issues": "",
        "feedback": "",
        "raw_response": response,
    }

    # Extract <valid> tag
    valid_match = re.search(
        r"<valid>\s*(true|false)\s*</valid>", response, re.IGNORECASE
    )
    if valid_match:
        result["valid"] = valid_match.group(1).lower() == "true"

    # Extract <issues> tag
    issues_match = re.search(
        r"<issues>\s*(.*?)\s*</issues>", response, re.DOTALL
    )
    if issues_match:
        result["issues"] = issues_match.group(1).strip()

    # Extract <feedback> tag
    feedback_match = re.search(
        r"<feedback>\s*(.*?)\s*</feedback>", response, re.DOTALL
    )
    if feedback_match:
        result["feedback"] = feedback_match.group(1).strip()

    return result


def extract_shortcut_result(response: str) -> Dict[str, Any]:
    """
    Extract shortcut inspection result.

    Args:
        response: Inspector output with <shortcut> tags

    Returns:
        Dict with 'found', 'answer', 'source_fact', 'confidence', 'raw_response'
    """
    result = {
        "found": False,
        "answer": "",
        "source_fact": "",
        "confidence": "low",
        "raw_response": response,
    }

    # Extract <found> tag
    found_match = re.search(
        r"<found>\s*(true|false)\s*</found>", response, re.IGNORECASE
    )
    if found_match:
        result["found"] = found_match.group(1).lower() == "true"

    # Extract <answer> tag
    answer_match = re.search(
        r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL
    )
    if answer_match:
        result["answer"] = answer_match.group(1).strip()

    # Extract <source_fact> tag
    source_match = re.search(
        r"<source_fact>\s*(.*?)\s*</source_fact>", response, re.DOTALL
    )
    if source_match:
        result["source_fact"] = source_match.group(1).strip()

    # Extract <confidence> tag
    conf_match = re.search(
        r"<confidence>\s*(high|medium|low)\s*</confidence>", response, re.IGNORECASE
    )
    if conf_match:
        result["confidence"] = conf_match.group(1).lower()

    return result


def extract_global_inspection_result(response: str) -> Dict[str, Any]:
    """
    Extract global inspection result.

    Args:
        response: Inspector output with <reason>, <answer>, <diagnosis> tags

    Returns:
        Dict with 'reason', 'answer', 'success', 'failure_category',
             'failure_step', 'raw_response'
    """
    result = {
        "reason": "",
        "answer": "",
        "success": False,
        "failure_category": "none",
        "failure_step": -1,
        "raw_response": response,
    }

    # Extract <reason> tag
    reason_match = re.search(
        r"<reason>\s*(.*?)\s*</reason>", response, re.DOTALL
    )
    if reason_match:
        result["reason"] = reason_match.group(1).strip()

    # Extract <answer> tag
    answer_match = re.search(
        r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL
    )
    if answer_match:
        result["answer"] = answer_match.group(1).strip()

    # Extract <success> tag
    success_match = re.search(
        r"<success>\s*(true|false)\s*</success>", response, re.IGNORECASE
    )
    if success_match:
        result["success"] = success_match.group(1).lower() == "true"

    # Extract <failure_category> tag
    category_match = re.search(
        r"<failure_category>\s*(.*?)\s*</failure_category>", response, re.DOTALL
    )
    if category_match:
        result["failure_category"] = category_match.group(1).strip().lower()

    # Extract <failure_step> tag
    step_match = re.search(
        r"<failure_step>\s*(-?\d+)\s*</failure_step>", response
    )
    if step_match:
        result["failure_step"] = int(step_match.group(1))

    return result


def validate_format(response: str, stage: str) -> bool:
    """
    Validate that a response contains required XML tags for a given stage.

    Args:
        response: The response to validate
        stage: One of 'local', 'shortcut', 'global', 'plan_retrieval', 'execution'

    Returns:
        True if required tags are present, False otherwise
    """
    if stage == "local":
        return (
            "<valid>" in response
            and "</valid>" in response
            and "<validation>" in response
        )
    elif stage == "shortcut":
        return (
            "<found>" in response
            and "</found>" in response
            and "<shortcut>" in response
        )
    elif stage == "global":
        return (
            "<reason>" in response
            and "</reason>" in response
            and "<answer>" in response
            and "</answer>" in response
        )
    elif stage in ("plan_retrieval", "execution"):
        return (
            "<error_stage>" in response
            and "</error_stage>" in response
        )
    return False


def extract_inspection_result(response: str, valid_stages: List[str] = None) -> Dict[str, Any]:
    """
    Unified extraction for new 2-stage local inspectors.

    Extracts:
    - error_stage: none|subquestion|retrieval (for Inspector A)
                  none|reasoning|extraction (for Inspector B)
    - explanation: Why the error occurred (empty if none)

    Args:
        response: Inspector output with <error_stage> and <explanation> tags
        valid_stages: Optional list of valid error_stage values to validate against

    Returns:
        Dict with 'error_stage', 'explanation', 'has_error', 'raw_response'
    """
    result = {
        "error_stage": "none",
        "explanation": "",
        "has_error": False,
        "raw_response": response,
    }

    # Extract <error_stage> tag
    stage_match = re.search(
        r"<error_stage>\s*(.*?)\s*</error_stage>", response, re.DOTALL | re.IGNORECASE
    )
    if stage_match:
        error_stage = stage_match.group(1).strip().lower()
        # Validate against allowed values if provided
        if valid_stages and error_stage not in valid_stages:
            # Try to match closest valid stage
            for valid in valid_stages:
                if valid in error_stage:
                    error_stage = valid
                    break
        result["error_stage"] = error_stage
        result["has_error"] = error_stage != "none"

    # Extract <explanation> tag
    explanation_match = re.search(
        r"<explanation>\s*(.*?)\s*</explanation>", response, re.DOTALL
    )
    if explanation_match:
        explanation = explanation_match.group(1).strip()
        # Clean up common non-error explanations
        if explanation.lower() in ("ok", "none", "n/a", "-", ""):
            explanation = ""
        result["explanation"] = explanation

    return result


def extract_context_inspection(response: str) -> Dict[str, Any]:
    """
    Extract result for Local Inspector A (Plan+Retrieval check).

    Valid error_stage values: none, subquestion, retrieval

    Args:
        response: Inspector output

    Returns:
        Dict with 'error_stage', 'explanation', 'has_error', 'raw_response'
    """
    return extract_inspection_result(
        response,
        valid_stages=["none", "subquestion", "retrieval"]
    )


def extract_reasoning_inspection(response: str) -> Dict[str, Any]:
    """
    Extract result for Local Inspector B (Execution check).

    Valid error_stage values: none, reasoning, extraction

    Args:
        response: Inspector output

    Returns:
        Dict with 'error_stage', 'explanation', 'has_error', 'raw_response'
    """
    return extract_inspection_result(
        response,
        valid_stages=["none", "reasoning", "extraction"]
    )
