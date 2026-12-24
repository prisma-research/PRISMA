"""
Reward functions for GRPO training.

This module exports reward and scoring functions for solver, planner, and inspector components.

Planner rewards come in two versions:
- V1: 5 separate judge dimension rewards (backward compatible)
- V2: 4 consolidated rewards (judge average, count, retrieval)

Inspector rewards support both ContextInspector (Plan+Retrieval) and ReasoningInspector (Execution) tasks.
"""

from .solver_rewards import (
    format_score as solver_format_score,
    accuracy_score,
    relevance_score,
    format_reward as solver_format_reward,
    accuracy_reward,
    relevance_reward,
    bonus_reward,
)

from .planner_rewards import (
    format_score as planner_format_score,
    format_reward as planner_format_reward,
    # V1 rewards (individual judge dimensions)
    subquestion_quality_reward,
    qualifiers_preservation_reward,
    entity_boxing_reward,
    disambiguation_reward,
    decomposition_logic_reward,
    # V2 rewards (consolidated)
    judge_reward,
    subquestion_count_reward,
    # Utilities
    get_judge_evaluation,
    get_judge_model,
    set_judge_model,
    set_batch_reward_workers,
    clear_cache,
    prefetch_judge_scores,
    _call_llm_judge_batch,
)

from .retriever_rewards import (
    # V2 reward (retrieval-based)
    retrieval_recall_reward,
)

from .inspector_rewards import (
    # Inspector scoring functions
    format_score as inspector_format_score,
    error_detection_score,
    # Inspector reward functions (simplified format - only 2 rewards)
    format_reward as inspector_format_reward,
    error_detection_reward,
    # Note: error_type_reward, evidence_quality_reward, and inspector_bonus_reward
    # are not used in the simplified format
)

__all__ = [
    # Solver scoring functions
    'solver_format_score',
    'accuracy_score',
    'relevance_score',
    # Solver reward functions
    'solver_format_reward',
    'accuracy_reward',
    'relevance_reward',
    'bonus_reward',
    # Planner scoring functions
    'planner_format_score',
    # Planner V1 reward functions (individual dimensions)
    'planner_format_reward',
    'subquestion_quality_reward',
    'qualifiers_preservation_reward',
    'entity_boxing_reward',
    'disambiguation_reward',
    'decomposition_logic_reward',
    # Planner V2 reward functions (consolidated)
    'judge_reward',
    'subquestion_count_reward',
    'retrieval_recall_reward',
    # Planner utilities
    'get_judge_evaluation',
    'get_judge_model',
    'set_judge_model',
    'set_batch_reward_workers',
    'clear_cache',
    'prefetch_judge_scores',
    '_call_llm_judge_batch',
    # Inspector scoring functions
    'inspector_format_score',
    'error_detection_score',
    # Inspector reward functions (simplified - only 2 rewards)
    'inspector_format_reward',
    'error_detection_reward',
]
