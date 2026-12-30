"""
Solver-specific reward and scoring functions for GRPO training.

These functions evaluate solver model outputs during both GRPO training and evaluation.
All scoring logic is centralized here to ensure consistency between training and evaluation.

The GRPO and v1–v5 templates use different XML tag structures.
"""

import os
import re
import xml.etree.ElementTree as ET
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from src.eval.evaluate_multi_templates import (
    format_score as multi_format_score,
    accuracy_score as multi_accuracy_score,
    relevance_score as multi_relevance_score,
    extract_answer,
    normalize_answer,
)
from src.solver.judge import (
    format_v1_judge_prompt,
    format_v2_judge_prompt,
    format_v3_judge_prompt,
    format_v4_judge_prompt,
)

# Local judge client configuration (Qwen3-30B server)
LOCAL_JUDGE_URL = os.environ.get('LOCAL_JUDGE_URL', 'http://localhost:8000/v1')
client = OpenAI(api_key="EMPTY", base_url=LOCAL_JUDGE_URL)

# Cache for API results to avoid redundant calls
# Key: "query::docs::model_output::template_version" -> Value: parsed scores dict
_judge_cache = {}

# Global solver for concurrent API calls
_batch_reward_workers = 32

# Judge model name (set via set_judge_model() from config)
_judge_model = "Qwen3-30B-A3B-Instruct-2507"

# Template version (set via set_template_version() from config)
_template_version = "v1"


def set_judge_model(model_name: str):
    """Set the judge model name from config."""
    global _judge_model
    _judge_model = model_name


def get_judge_model() -> str:
    """Get the current judge model name."""
    return _judge_model


def set_template_version(version: str):
    """Set the template version from config."""
    global _template_version
    _template_version = version


def get_template_version() -> str:
    """Get the current template version."""
    return _template_version


def set_batch_reward_workers(workers: int):
    """Set the number of batch reward workers from config."""
    global _batch_reward_workers
    _batch_reward_workers = workers


def clear_judge_cache():
    """Clear the judge API cache. Useful between training steps to free memory."""
    global _judge_cache
    _judge_cache = {}


# ========================================
# Scoring Functions (used by both rewards and evaluation)
# ========================================

def format_score(prediction, template_version='v1'):
    """
    Check if output has correct XML format.

    Args:
        prediction: Solver output string
        template_version: Template version ('grpo' or 'v1' through 'v5')

    Returns:
        1.0 if format is correct, 0.0 otherwise
    """
    return multi_format_score(prediction, template_version)


def accuracy_score(prediction, ground_truths, template_version='v1'):
    """
    Check if extracted answer matches ground truth.

    The GRPO preset scores a unique answer independently of the other tags.
    The original v1-v5 templates require complete formatting.

    Args:
        prediction: Solver output string
        ground_truths: List of acceptable ground truth answers
        template_version: Template version

    Returns:
        1.0 if answer matches, 0.0 otherwise
    """
    if template_version == "grpo":
        answers = re.findall(r"<answer>(.*?)</answer>", prediction, re.DOTALL)
        if len(answers) != 1 or not normalize_answer(answers[0]):
            return 0.0
        return multi_accuracy_score(prediction, ground_truths, template_version)

    # First check if format is correct (all required labels present)
    format_correct = format_score(prediction, template_version)
    if format_correct == 0.0:
        return 0.0  # If format is wrong, accuracy reward is 0

    return multi_accuracy_score(prediction, ground_truths, template_version)


def relevance_score(prediction, ground_truths_list, template_version='v1'):
    """
    Evaluate quality of source citations.

    The GRPO preset scores a unique citation field independently of other tags.
    The original v1-v5 templates require complete formatting.

    Args:
        prediction: Solver output string
        ground_truths_list: List of ground truth supporting document IDs
        template_version: Template version

    Returns:
        1.0 for perfect match, 0.5 for partial overlap, 0.0 for no overlap
        For templates without gold_docs (v3-v5), returns 1.0 if format correct, else 0.0
    """
    if template_version == "grpo":
        return multi_relevance_score(prediction, ground_truths_list, template_version)
    if format_score(prediction, template_version) == 0.0:
        return 0.0
    return multi_relevance_score(prediction, ground_truths_list, template_version)


# ========================================
# Reward Functions (wrappers for GRPO training)
# ========================================


def format_reward(completions, template_version=None, **kwargs):
    """
    Reward for correct output format.
    Supports the GRPO and v1–v5 templates.

    Args:
        completions: List of completion strings or list of message dicts
        template_version: Template version - can be:
            - None: use the configured template for the batch
            - Single value (str): applies to all completions
            - List: one version per completion
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct format, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, tv in zip(completion_contents, template_versions):
        scores.append(format_score(content, tv))
    return scores


def accuracy_reward(completions, answers, template_version=None, **kwargs):
    """
    Reward for correct answer.
    Supports the GRPO and v1–v5 templates.

    Args:
        completions: List of completion strings or list of message dicts
        answers: List of ground truth answers (list of lists)
        template_version: Template version - can be:
            - None: use the configured template for the batch
            - Single value (str): applies to all completions
            - List: one version per completion
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, answer, tv in zip(completion_contents, answers, template_versions):
        scores.append(accuracy_score(content, answer, tv))

    # print(f'len(scores): {len(scores)}, len(completions): {len(completions)}')
    assert len(scores) == len(completions)

    return scores


def relevance_reward(completions, supporting_ids, template_version=None, **kwargs):
    """
    Reward for retrieving relevant supporting documents.
    Supports the GRPO and v1–v5 templates.

    The GRPO template uses <sources>. Templates v1 and v2 use the
    <gold_docs> format. Omit this reward for v3–v5 because those templates
    omit citations and the wrapper returns a constant 1.0.

    Args:
        completions: List of completion strings or list of message dicts
        supporting_ids: List of ground truth supporting document IDs
        template_version: Template version - can be:
            - None: use the configured template for the batch
            - Single value (str): applies to all completions
            - List: one version per completion
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, support_ids, tv in zip(completion_contents, supporting_ids, template_versions):
        # For v3/v4/v5, no gold_docs needed, return 1.0
        if tv not in ['v1', 'v2', 'grpo']:
            scores.append(1.0)
            continue

        # For v1/v2/grpo, check if model actually output <gold_docs> or <sources>
        # (grpo uses <sources> tag instead of <gold_docs>)
        tag_to_check = '<sources>' if tv == 'grpo' else '<gold_docs>'
        has_tag = tag_to_check in content.lower()

        if not has_tag:
            # Model should have output the tag but didn't - format violation
            scores.append(0.0)
            continue

        # Model output the expected tag, evaluate the content
        scores.append(relevance_score(content, support_ids, tv))

    return scores


def bonus_reward(completions, answers, supporting_ids, template_version=None, **kwargs):
    """
    Bonus reward for getting all aspects correct (format, answer, and relevance).
    Supports the GRPO and v1–v5 templates.

    Args:
        completions: List of completion strings or list of message dicts
        answers: List of ground truth answers (list of lists)
        supporting_ids: List of ground truth supporting document IDs
        template_version: Template version - can be:
            - None: use the configured template for the batch
            - Single value (str): applies to all completions
            - List: one version per completion
        **kwargs: Additional arguments (ignored)

    Returns:
        List of bonus reward scores
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, answer, support_ids, tv in zip(completion_contents, answers, supporting_ids, template_versions):
        # Calculate all component scores
        format_score_now = format_score(content, tv)
        accuracy_score_now = accuracy_score(content, answer, tv)
        relevance_score_now = relevance_score(content, support_ids, tv)

        # Bonus awarded only if all three are perfect
        bonus = 10.0 if (format_score_now == 1.0 and
                        accuracy_score_now == 1.0 and
                        relevance_score_now == 1.0) else 0.0
        scores.append(bonus)
    return scores


# ========================================
# Judge-based Reward Functions (v1-v4)
# ========================================


def extract_question_documents_from_messages(messages):
    """
    Extract question and documents from messages list.

    Args:
        messages: List of message lists

    Returns:
        Tuple of (questions, documents) lists
    """
    import re
    questions = []
    documents = []

    for msg_list in messages:
        # Find user message (last message usually)
        user_msg = None
        for msg in msg_list:
            if msg.get('role') == 'user':
                user_msg = msg.get('content', '')

        if user_msg:
            # Extract question
            q_match = re.search(r'<question>(.*?)</question>', user_msg, re.DOTALL)
            if q_match:
                questions.append(q_match.group(1).strip())
            else:
                questions.append("")

            # Extract documents
            d_match = re.search(r'<documents>(.*?)</documents>', user_msg, re.DOTALL)
            if d_match:
                documents.append(d_match.group(1).strip())
            else:
                documents.append("")
        else:
            questions.append("")
            documents.append("")

    return questions, documents


def parse_judge_xml(xml_text: str) -> dict:
    """
    Parse judge XML output and extract scores.

    Args:
        xml_text: XML output from judge model

    Returns:
        Dictionary with parsed scores (all binary 0 or 1)
    """
    try:
        # Parse XML
        root = ET.fromstring(xml_text)

        scores = {}

        # Extract all possible metrics (different versions have different metrics)
        for metric in ['plan_reason_consistency', 'receipt_reason_consistency',
                       'reason_answer_consistency', 'evidence_grounded_faithfulness',
                       'overall_consistency']:
            elem = root.find(metric)
            if elem is not None and elem.text:
                scores[metric] = float(elem.text.strip())
            else:
                scores[metric] = 0.0

        # Extract failure modes (for debugging)
        failure_modes = []
        failure_modes_elem = root.find('failure_modes')
        if failure_modes_elem is not None:
            for mode_elem in failure_modes_elem.findall('mode'):
                if mode_elem.text:
                    failure_modes.append(mode_elem.text.strip())
        scores['failure_modes'] = failure_modes

        # Extract rationale
        rationale_elem = root.find('rationale')
        if rationale_elem is not None and rationale_elem.text:
            scores['rationale'] = rationale_elem.text.strip()
        else:
            scores['rationale'] = ""

        return scores

    except Exception as e:
        # If parsing fails, return default scores
        return {
            'plan_reason_consistency': 0.0,
            'receipt_reason_consistency': 0.0,
            'reason_answer_consistency': 0.0,
            'evidence_grounded_faithfulness': 0.0,
            'overall_consistency': 0.0,
            'failure_modes': ['parse_error'],
            'rationale': f"Failed to parse XML: {str(e)}"
        }


def _call_judge_api(query: str, docs: str, model_output: str, template_version: str) -> dict:
    """
    Call judge API for a single item.

    Args:
        query: The user query
        docs: Retrieved documents
        model_output: Model's output to evaluate
        template_version: Template version (v1-v4)

    Returns:
        Dictionary with parsed scores
    """
    # Select appropriate prompt formatter based on template version
    if template_version == 'v1':
        prompt_text = format_v1_judge_prompt(query, docs, model_output)
    elif template_version == 'v2':
        prompt_text = format_v2_judge_prompt(query, docs, model_output)
    elif template_version == 'v3':
        prompt_text = format_v3_judge_prompt(query, docs, model_output)
    elif template_version == 'v4':
        prompt_text = format_v4_judge_prompt(query, docs, model_output)
    else:
        # Default to v1
        prompt_text = format_v1_judge_prompt(query, docs, model_output)

    # Call judge API
    response = client.chat.completions.create(
        model=get_judge_model(),
        messages=[
            {"role": "user", "content": prompt_text}
        ],
        temperature=0.0,  # Deterministic for consistent scoring
    )

    # Get raw response
    raw_response = response.choices[0].message.content
    if raw_response is None:
        raw_response = ""
    raw_response = raw_response.strip()

    # Parse XML
    parsed_scores = parse_judge_xml(raw_response)
    parsed_scores['raw_response'] = raw_response

    return parsed_scores


def _call_judge_batch(items: List[Tuple[str, str, str, str]]) -> List[dict]:
    """
    Call judge API for multiple items concurrently.

    Args:
        items: List of (query, docs, model_output, template_version) tuples

    Returns:
        List of parsed score dicts in the same order as input
    """
    results = [None] * len(items)
    uncached_items = []
    uncached_indices = []

    # First pass: check cache
    for i, (query, docs, model_output, template_version) in enumerate(items):
        cache_key = f"{query}::{docs}::{model_output}::{template_version}"

        if cache_key in _judge_cache:
            results[i] = _judge_cache[cache_key]
        else:
            uncached_items.append((query, docs, model_output, template_version, cache_key))
            uncached_indices.append(i)

    # If all cached, return immediately
    if not uncached_items:
        return results

    # Batch API calls for uncached items
    with ThreadPoolExecutor(max_workers=_batch_reward_workers) as solver:
        futures = {}
        for idx, (query, docs, model_output, template_version, cache_key) in enumerate(uncached_items):
            future = solver.submit(_call_judge_api, query, docs, model_output, template_version)
            futures[future] = (uncached_indices[idx], cache_key)

        # Wait for all futures to complete
        for future in as_completed(futures):
            i, cache_key = futures[future]
            try:
                parsed_scores = future.result()
                # Cache the result
                _judge_cache[cache_key] = parsed_scores
                results[i] = parsed_scores
            except Exception as e:
                # If API call fails, use default scores
                default_scores = {
                    'plan_reason_consistency': 0.0,
                    'receipt_reason_consistency': 0.0,
                    'reason_answer_consistency': 0.0,
                    'evidence_grounded_faithfulness': 0.0,
                    'overall_consistency': 0.0,
                    'failure_modes': ['api_error'],
                    'rationale': f"API call failed: {str(e)}"
                }
                _judge_cache[cache_key] = default_scores
                results[i] = default_scores

    return results


def judge_overall_consistency_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """
    Judge-based reward for overall trace consistency.

    This is the primary judge reward that evaluates the overall consistency of the trace.
    Instead of returning the binary overall_consistency from the judge, it calculates the
    mean of the applicable individual metrics based on the template version:

    - v1: Mean of 4 metrics (plan_reason, receipt_reason, reason_answer, evidence_faithfulness)
    - v2: Mean of 3 metrics (receipt_reason, reason_answer, evidence_faithfulness)
    - v3: Mean of 3 metrics (plan_reason, reason_answer, evidence_faithfulness)
    - v4: Mean of 2 metrics (reason_answer, evidence_faithfulness)

    Args:
        completions: List of completion strings or list of message dicts
        question: List of questions (optional, extracted from messages if not provided)
        documents: List of document strings (optional, extracted from messages if not provided)
        messages: List of message lists (optional, used to extract question/documents)
        template_version: Template version - can be:
            - None: defaults to global setting
            - Single value (str): applies to all completions
            - List: one version per completion
        **kwargs: Additional arguments

    Returns:
        List of reward scores (continuous values in [0, 1] based on mean of applicable metrics)
    """
    # Extract question and documents from messages if not provided
    if (question is None or documents is None) and messages is not None:
        question, documents = extract_question_documents_from_messages(messages)

    if question is None or documents is None or len(question) == 0:
        raise ValueError("question and documents are required for judge rewards, and could not be extracted from messages")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly
    if template_version is None:
        # Use global template version if not provided
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    # Prepare items for batch call
    items = list(zip(question, documents, completion_contents, template_versions))

    # Get judge scores
    all_scores = _call_judge_batch(items)

    # Calculate mean of applicable metrics based on template version
    # v1: plan_reason, receipt_reason, reason_answer, evidence_faithfulness (4 metrics)
    # v2: receipt_reason, reason_answer, evidence_faithfulness (3 metrics, no plan)
    # v3: plan_reason, reason_answer, evidence_faithfulness (3 metrics, no receipt)
    # v4: reason_answer, evidence_faithfulness (2 metrics)
    scores = []
    for score_dict, tv in zip(all_scores, template_versions):
        if tv == 'v1':
            # All 4 metrics
            metrics = [
                score_dict.get('plan_reason_consistency', 0.0),
                score_dict.get('receipt_reason_consistency', 0.0),
                score_dict.get('reason_answer_consistency', 0.0),
                score_dict.get('evidence_grounded_faithfulness', 0.0),
            ]
        elif tv == 'v2':
            # 3 metrics (no plan)
            metrics = [
                score_dict.get('receipt_reason_consistency', 0.0),
                score_dict.get('reason_answer_consistency', 0.0),
                score_dict.get('evidence_grounded_faithfulness', 0.0),
            ]
        elif tv == 'v3':
            # 3 metrics (no receipt)
            metrics = [
                score_dict.get('plan_reason_consistency', 0.0),
                score_dict.get('reason_answer_consistency', 0.0),
                score_dict.get('evidence_grounded_faithfulness', 0.0),
            ]
        elif tv == 'v4':
            # 2 metrics
            metrics = [
                score_dict.get('reason_answer_consistency', 0.0),
                score_dict.get('evidence_grounded_faithfulness', 0.0),
            ]
        else:
            # Default to v1 behavior
            metrics = [
                score_dict.get('plan_reason_consistency', 0.0),
                score_dict.get('receipt_reason_consistency', 0.0),
                score_dict.get('reason_answer_consistency', 0.0),
                score_dict.get('evidence_grounded_faithfulness', 0.0),
            ]

        # Calculate mean of applicable metrics
        mean_score = sum(metrics) / len(metrics)
        scores.append(mean_score)

    return scores


def judge_reason_answer_consistency_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """
    Judge-based reward for reason-answer consistency.

    Evaluates whether the answer is supported by the reasoning.
    Available in all template versions (v1-v4).

    Args:
        completions: List of completion strings or list of message dicts
        question: List of questions (optional, extracted from messages if not provided)
        documents: List of document strings (optional, extracted from messages if not provided)
        messages: List of message lists (optional, used to extract question/documents)
        template_version: Template version
        **kwargs: Additional arguments

    Returns:
        List of reward scores (0 or 1)
    """
    # Extract question and documents from messages if not provided
    if (question is None or documents is None) and messages is not None:
        question, documents = extract_question_documents_from_messages(messages)

    if question is None or documents is None or len(question) == 0:
        raise ValueError("question and documents are required for judge rewards")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly
    if template_version is None:
        # Use global template version if not provided
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    # Prepare items for batch call
    items = list(zip(question, documents, completion_contents, template_versions))

    # Get judge scores
    all_scores = _call_judge_batch(items)

    # Extract reason_answer_consistency scores
    scores = [s['reason_answer_consistency'] for s in all_scores]
    return scores


def judge_evidence_faithfulness_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """
    Judge-based reward for evidence-grounded faithfulness.

    Evaluates whether reasoning claims are supported by the cited documents.
    Available in all template versions (v1-v4).

    Args:
        completions: List of completion strings or list of message dicts
        question: List of questions (optional, extracted from messages if not provided)
        documents: List of document strings (optional, extracted from messages if not provided)
        messages: List of message lists (optional, used to extract question/documents)
        template_version: Template version
        **kwargs: Additional arguments

    Returns:
        List of reward scores (0 or 1)
    """
    # Extract question and documents from messages if not provided
    if (question is None or documents is None) and messages is not None:
        question, documents = extract_question_documents_from_messages(messages)

    if question is None or documents is None or len(question) == 0:
        raise ValueError("question and documents are required for judge rewards")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly
    if template_version is None:
        # Use global template version if not provided
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    # Prepare items for batch call
    items = list(zip(question, documents, completion_contents, template_versions))

    # Get judge scores
    all_scores = _call_judge_batch(items)

    # Extract evidence_grounded_faithfulness scores
    scores = [s['evidence_grounded_faithfulness'] for s in all_scores]
    return scores


def judge_plan_reason_consistency_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """
    Judge-based reward for plan-reason consistency.

    Evaluates whether reasoning follows the plan.
    Only available in v1 and v3 templates (templates with <plan> tag).

    Args:
        completions: List of completion strings or list of message dicts
        question: List of questions (optional, extracted from messages if not provided)
        documents: List of document strings (optional, extracted from messages if not provided)
        messages: List of message lists (optional, used to extract question/documents)
        template_version: Template version
        **kwargs: Additional arguments

    Returns:
        List of reward scores (0 or 1, or 1.0 for templates without plan)
    """
    # Extract question and documents from messages if not provided
    if (question is None or documents is None) and messages is not None:
        question, documents = extract_question_documents_from_messages(messages)

    if question is None or documents is None or len(question) == 0:
        raise ValueError("question and documents are required for judge rewards")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly
    if template_version is None:
        # Use global template version if not provided
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for tv in template_versions:
        # Only v1 and v3 have plan_reason_consistency
        if tv in ['v1', 'v3']:
            scores.append(None)  # Will be filled by batch call
        else:
            # For v2 and v4, return 1.0 (not applicable)
            scores.append(1.0)

    # Prepare items for batch call (only for v1/v3)
    items_to_call = []
    indices_to_call = []
    for i, (q, d, c, tv) in enumerate(zip(question, documents, completion_contents, template_versions)):
        if tv in ['v1', 'v3']:
            items_to_call.append((q, d, c, tv))
            indices_to_call.append(i)

    if items_to_call:
        # Get judge scores for v1/v3
        all_scores = _call_judge_batch(items_to_call)

        # Fill in the scores
        for idx, score_dict in zip(indices_to_call, all_scores):
            scores[idx] = score_dict['plan_reason_consistency']

    return scores


def judge_receipt_reason_consistency_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """
    Judge-based reward for receipt-reason consistency.

    Evaluates whether reasoning stays within the declared evidence boundary (gold_docs).
    Only available in v1 and v2 templates (templates with <gold_docs> tag).

    Args:
        completions: List of completion strings or list of message dicts
        question: List of questions (optional, extracted from messages if not provided)
        documents: List of document strings (optional, extracted from messages if not provided)
        messages: List of message lists (optional, used to extract question/documents)
        template_version: Template version
        **kwargs: Additional arguments

    Returns:
        List of reward scores (0 or 1, or 1.0 for templates without gold_docs)
    """
    # Extract question and documents from messages if not provided
    if (question is None or documents is None) and messages is not None:
        question, documents = extract_question_documents_from_messages(messages)

    if question is None or documents is None or len(question) == 0:
        raise ValueError("question and documents are required for judge rewards")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly
    if template_version is None:
        # Use global template version if not provided
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for tv in template_versions:
        # Only v1 and v2 have receipt_reason_consistency
        if tv in ['v1', 'v2']:
            scores.append(None)  # Will be filled by batch call
        else:
            # For v3 and v4, return 1.0 (not applicable)
            scores.append(1.0)

    # Prepare items for batch call (only for v1/v2)
    items_to_call = []
    indices_to_call = []
    for i, (q, d, c, tv) in enumerate(zip(question, documents, completion_contents, template_versions)):
        if tv in ['v1', 'v2']:
            items_to_call.append((q, d, c, tv))
            indices_to_call.append(i)

    if items_to_call:
        # Get judge scores for v1/v2
        all_scores = _call_judge_batch(items_to_call)

        # Fill in the scores
        for idx, score_dict in zip(indices_to_call, all_scores):
            scores[idx] = score_dict['receipt_reason_consistency']

    return scores
