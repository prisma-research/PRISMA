"""
Planner-specific reward and scoring functions for GRPO training.

All scoring logic is centralized here to ensure consistency between training and evaluation.

V1 Reward structure (5 separate functions):
1. format_reward - Local format validation (fast)
2. qualifiers_preservation_reward - LLM judge: qualifier retention (0 or 1)
3. entity_boxing_reward - LLM judge: entity reference correctness (0 or 1)
4. disambiguation_reward - LLM judge: subquestion clarity (0 or 1)
5. decomposition_logic_reward - LLM judge: decomposition efficiency (0 or 1)

V2 Reward structure (4 consolidated functions):
1. format_reward - Local format validation (binary 0/1)
2. judge_reward - Average of 4 judge dimensions (continuous 0-1)
3. subquestion_count_reward - Match target subquestion count (binary 0/1)
4. retrieval_recall_reward - Actual retrieval recall (continuous 0-1, see retriever_rewards.py)

Optimization: All 4 judge dimensions share the same API call via caching.
The first reward function to be called makes the API request and caches all scores.
Subsequent dimension reward functions retrieve from cache (no additional API calls).
"""

import os
import re
import json
import time
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from src.planner.extracts import extract_reasoning, extract_subquestions
from src.planner.judge.prompt import PlannerJudgePrompt

# Local judge client configuration (Qwen3-30B server)
LOCAL_JUDGE_URL = os.environ.get('LOCAL_JUDGE_URL', 'http://localhost:8000/v1')
client = OpenAI(api_key="EMPTY", base_url=LOCAL_JUDGE_URL)

# Cache for API results to avoid redundant calls
# Key: "question::prediction" -> Value: parsed_scores dict with all dimensions
_openai_cache = {}

# Global solver for concurrent API calls
_batch_reward_workers = 16  # Increased default for better throughput

# Judge model name (set via set_judge_model() from config)
_judge_model = "Qwen3-30B-A3B-Instruct-2507"


def set_judge_model(model_name: str):
    """Set the judge model name from config."""
    global _judge_model
    _judge_model = model_name


def get_judge_model() -> str:
    """Get the current judge model name."""
    return _judge_model


def set_batch_reward_workers(workers: int):
    """Set the number of batch reward workers from config."""
    global _batch_reward_workers
    _batch_reward_workers = workers


def clear_cache():
    """Clear the API cache. Useful between training steps to free memory."""
    global _openai_cache
    _openai_cache = {}


# Initialize judge prompt
_judge_prompt = PlannerJudgePrompt()


# ========================================
# Scoring Functions (used by both rewards and evaluation)
# ========================================

def format_score(prediction: str) -> float:
    """
    Check if output has correct XML format.

    Args:
        prediction: Planner output string

    Returns:
        1.0 if format is correct, 0.0 otherwise
    """
    # Check for required tags
    has_reasoning = bool(re.search(r"<reasoning>.*?</reasoning>", prediction, re.DOTALL))
    has_subquestions = bool(re.search(r"<subquestions>.*?</subquestions>", prediction, re.DOTALL))

    # Check if at least one <subquestion> tag exists within <subquestions>
    subquestions = extract_subquestions(prediction)
    has_valid_subquestions = len(subquestions) > 0

    # All components must be present
    if has_reasoning and has_subquestions and has_valid_subquestions:
        return 1.0
    return 0.0


# ========================================
# Batch Processing Functions
# ========================================


def prefetch_judge_scores(questions: List[str], completions: List[str]):
    """
    Pre-fetch all judge scores in a single batch call.

    Call this once before individual reward functions to avoid redundant API calls.
    All 4 dimension reward functions will then hit the cache.

    Args:
        questions: List of original questions
        completions: List of model completions
    """
    items = list(zip(questions, completions))
    # This will make all API calls and populate the cache
    _call_llm_judge_batch(items, dimension=None)


def _call_llm_judge_batch(items: List[Tuple[str, str]], dimension: str = None) -> List:
    """
    Call LLM judge for multiple (question, prediction) pairs concurrently.

    Uses ThreadPoolExecutor to parallelize API calls, with caching to avoid
    redundant calls for identical question+prediction pairs. Caches full parsed_scores
    dict for efficient extraction of individual dimensions.

    Args:
        items: List of (question, prediction) tuples
        dimension: Which dimension to extract ('subquestion_quality').
                   If None, returns full parsed_scores dict.

    Returns:
        List of scores/dicts in the same order as input
    """
    results = [None] * len(items)
    uncached_items = []  # Items that need API calls
    uncached_indices = []  # Original indices of uncached items

    # First pass: check cache and collect uncached items
    for i, (question, prediction) in enumerate(items):
        cache_key = f"{question}::{prediction}"

        if cache_key in _openai_cache:
            parsed_scores = _openai_cache[cache_key]
            if dimension:
                results[i] = parsed_scores.get(dimension, 0.0)
            else:
                results[i] = parsed_scores
        else:
            uncached_items.append((question, prediction, cache_key))
            uncached_indices.append(i)

    # If all items were cached, return immediately
    if not uncached_items:
        return results

    # Batch API calls for uncached items only
    with ThreadPoolExecutor(max_workers=_batch_reward_workers) as solver:
        futures = {}
        for idx, (question, prediction, cache_key) in enumerate(uncached_items):
            future = solver.submit(_call_llm_judge_for_evaluation, question, prediction, return_raw=True)
            futures[future] = (uncached_indices[idx], cache_key)

        # Wait for all futures to complete
        for future in as_completed(futures):
            i, cache_key = futures[future]
            # Let exceptions propagate - fail fast during training
            overall_score, raw_response, parsed_scores = future.result()
            # Cache the full parsed_scores dict
            _openai_cache[cache_key] = parsed_scores

            # Extract requested dimension or return full dict
            if dimension:
                results[i] = parsed_scores.get(dimension, 0.0)
            else:
                results[i] = parsed_scores

    return results


# ========================================
# Reward Functions (wrappers for GRPO training)
# ========================================


def format_reward(completions, **kwargs):
    """
    Local reward for correct output format (fast, no API call).

    Checks for valid XML structure with <reasoning>, <subquestions> tags.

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


def subquestion_quality_reward(completions, **kwargs):
    """
    Reward based on subquestion quality dimension (0, 0.5, or 1).

    Evaluates whether subquestions are atomic, clear, and answerable.

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of reward scores (0, 0.5, or 1.0 scale)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to subquestion_quality_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))
    scores = _call_llm_judge_batch(items, dimension='subquestion_quality')
    return scores


def qualifiers_preservation_reward(completions, **kwargs):
    """
    Reward for qualifier preservation (0 or 1).

    Evaluates whether subquestions retain all important qualifiers from the original query:
    - Temporal markers (years, dates, time periods)
    - Limiting relationships (first, last, only, most, least)
    - Spatial constraints (locations, regions)
    - Conditional phrases (if, when, where)

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of reward scores (0 or 1)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to qualifiers_preservation_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))
    scores = _call_llm_judge_batch(items, dimension='qualifiers_preservation')
    return scores


def entity_boxing_reward(completions, **kwargs):
    """
    Reward for entity boxing correctness (0 or 1).

    Evaluates the correctness of entity references using [ANSWER_1], [ANSWER_2], etc.:
    - References are used when needed (when a subquestion depends on previous answers)
    - Reference numbers are correct and in proper order
    - No pronouns or vague references where [ANSWER_X] should be used
    - No unnecessary references (direct entity names used when appropriate)

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of reward scores (0 or 1)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to entity_boxing_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))
    scores = _call_llm_judge_batch(items, dimension='entity_boxing')
    return scores


def disambiguation_reward(completions, **kwargs):
    """
    Reward for disambiguation clarity (0 or 1).

    Checks if each subquestion has exactly ONE clear interpretation:
    - Each subquestion uses specific entity names instead of pronouns
    - No ambiguous terms that could have multiple meanings
    - Each subquestion can be answered independently (atomic)
    - Necessary context is included within each subquestion

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of reward scores (0 or 1)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to disambiguation_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))
    scores = _call_llm_judge_batch(items, dimension='disambiguation')
    return scores


def decomposition_logic_reward(completions, **kwargs):
    """
    Reward for decomposition logic quality (0 or 1).

    Assesses the efficiency and reasonableness of the decomposition:
    - The number of steps is minimal (no redundant subquestions)
    - Subquestions follow logical dependency order
    - Each step contributes directly to answering the original query
    - The reasoning chain is efficient and coherent

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of reward scores (0 or 1)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to decomposition_logic_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))
    scores = _call_llm_judge_batch(items, dimension='decomposition_logic')
    return scores


# ========================================
# V2 Reward Functions (Consolidated)
# ========================================


def judge_reward(completions, **kwargs):
    """
    V2 reward: Average of all 4 judge dimensions (continuous 0-1 scale).

    This consolidated reward replaces the 4 separate V1 judge dimension rewards.
    Computes the average of:
    - qualifiers_preservation (0 or 1)
    - entity_boxing (0 or 1)
    - disambiguation (0 or 1)
    - decomposition_logic (0 or 1)

    Result is continuous in the range [0.0, 0.25, 0.5, 0.75, 1.0].

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including 'question' field from dataset

    Returns:
        List of averaged reward scores (0-1 continuous scale)

    Raises:
        ValueError: If questions not provided
        Exception: Any API errors propagate to fail training fast
    """
    questions = kwargs.get('question', None)
    if questions is None:
        raise ValueError("No questions provided to judge_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    items = list(zip(questions, completion_contents))

    # Get full parsed_scores dicts from batch call (uses cache)
    all_parsed_scores = _call_llm_judge_batch(items, dimension=None)

    # Compute average of 4 dimensions for each completion
    dimensions = ['qualifiers_preservation', 'entity_boxing', 'disambiguation', 'decomposition_logic']
    scores = []
    for parsed_scores in all_parsed_scores:
        dim_scores = [parsed_scores.get(dim, 0.0) for dim in dimensions]
        avg_score = sum(dim_scores) / len(dimensions)
        scores.append(avg_score)

    return scores


def subquestion_count_reward(completions, **kwargs):
    """
    V2 reward: Binary reward for matching the target subquestion count (0 or 1).

    Encourages the model to generate the appropriate number of decomposition steps.
    Returns 1 if predicted count matches the target count, 0 otherwise.

    Args:
        completions: List of completion strings or list of message dicts
        **kwargs: Additional arguments including:
            - 'gold_subquestion_count': List of annotated or estimated counts

    Returns:
        List of binary reward scores (0 or 1)

    Raises:
        ValueError: If gold_subquestion_count not provided
    """
    gold_counts = kwargs.get('gold_subquestion_count', None)
    if gold_counts is None:
        raise ValueError("No gold_subquestion_count provided to subquestion_count_reward")

    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    scores = []
    for completion, gold_count in zip(completion_contents, gold_counts):
        # Parse completion to extract subquestions
        subquestions = extract_subquestions(completion)
        predicted_count = len(subquestions)

        # Binary reward: 1 if count matches, 0 otherwise
        score = 1.0 if predicted_count == gold_count else 0.0
        scores.append(score)

    return scores


def _call_llm_judge_for_evaluation(question: str, prediction: str, return_raw: bool = False):
    """
    Call LLM judge API to evaluate decomposition plan quality.

    Supports V2/V3 judge prompt formats:
    - V2: Returns {"qualifiers_preservation": {"score": 0|1}, "entity_boxing": {"score": 0|1},
                   "disambiguation": {"score": 0|1}, "decomposition_logic": {"score": 0|1},
                   "overall_score": 0-4, ...}
    - V3: Returns {"qualifiers_preservation": 0|1, "entity_boxing": 0|1,
                   "disambiguation": 0|1, "decomposition_logic": 0|1, "overall_score": 0-4}

    Args:
        question: Original multi-hop question
        prediction: Planner's decomposition output
        return_raw: If True, return tuple of (score, raw_response, parsed_scores)

    Returns:
        If return_raw is False: Overall quality score (0-1 normalized)
        If return_raw is True: Tuple of (overall_score, raw_response, parsed_scores_dict)
    """
    # Get prompts from the PlannerJudgePrompt class
    system_prompt = _judge_prompt.get_system_prompt()
    user_prompt = _judge_prompt.get_user_prompt(question=question, prediction=prediction)

    response = client.chat.completions.create(
        model=get_judge_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,  # Deterministic for consistent scoring
    )

    # Get raw response text
    raw_response = response.choices[0].message.content
    if raw_response is None:
        raw_response = ""
    raw_response = raw_response.strip()
    response_text = raw_response

    # Extract JSON (handle cases where model adds markdown code blocks)
    if "```json" in response_text:
        json_match = response_text.split("```json")[1].split("```")[0]
        response_text = json_match.strip()
    elif "```" in response_text:
        json_match = response_text.split("```")[1].split("```")[0]
        response_text = json_match.strip()

    try:
        scores_dict = json.loads(response_text)

        # V2/V3 format: extract individual dimension scores
        # Handle both nested (V2) and flat (V3) formats
        dimensions = ['qualifiers_preservation', 'entity_boxing', 'disambiguation', 'decomposition_logic']
        for dim in dimensions:
            if dim in scores_dict:
                if isinstance(scores_dict[dim], dict):
                    # V2 format: {"score": 1, "explanation": "..."}
                    scores_dict[dim] = float(scores_dict[dim].get('score', 0))
                else:
                    # V3 format: direct integer
                    scores_dict[dim] = float(scores_dict[dim])
            else:
                # Default to 0 if dimension is missing
                scores_dict[dim] = 0.0

        # Normalize overall_score from 0-4 to 0-1
        if 'overall_score' in scores_dict:
            raw_overall = float(scores_dict.get('overall_score', 0))
            overall_score = raw_overall / 4.0
        else:
            # Compute from dimension scores if overall_score is missing
            overall_score = sum(scores_dict[dim] for dim in dimensions) / 4.0

        # Compute subquestion_quality as average for backward compatibility
        scores_dict['subquestion_quality'] = sum(scores_dict[dim] for dim in dimensions) / len(dimensions)

    except json.JSONDecodeError:
        # If JSON parsing fails, return default scores
        scores_dict = {
            'qualifiers_preservation': 0.0,
            'entity_boxing': 0.0,
            'disambiguation': 0.0,
            'decomposition_logic': 0.0,
            'subquestion_quality': 0.0,
            'parse_error': True
        }
        overall_score = 0.0

    if return_raw:
        return overall_score, raw_response, scores_dict
    return overall_score


def get_judge_evaluation(question: str, prediction: str) -> Dict:
    """
    Get detailed judge evaluation for a single prediction.

    This is intended for use in the evaluation pipeline where we want
    to record the raw judge output.

    Args:
        question: Original multi-hop question
        prediction: Planner's decomposition output

    Returns:
        Dictionary with:
        - overall_score: float (0-1)
        - raw_response: str (raw output from judge model)
        - parsed_scores: dict (parsed individual scores)
        - model: str (judge model name)
        - error: str (error message if evaluation failed, None otherwise)
    """
    try:
        overall_score, raw_response, parsed_scores = _call_llm_judge_for_evaluation(
            question, prediction, return_raw=True
        )
        return {
            'overall_score': overall_score,
            'raw_response': raw_response,
            'parsed_scores': parsed_scores,
            'model': get_judge_model(),
            'error': None
        }
    except Exception as e:
        return {
            'overall_score': 0.0,
            'raw_response': None,
            'parsed_scores': None,
            'model': get_judge_model(),
            'error': str(e)
        }
