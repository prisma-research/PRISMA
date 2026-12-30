"""
Inspection Configuration - Parameterized control for ContextInspector and ReasoningInspector.

This module provides dataclasses for configuring the inspection system
without hardcoding values in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ContextInspectorConfig:
    """Configuration for ContextInspector (Plan+Retrieval Inspection).

    Controls the subquestion rewriting and query expansion loops.
    """
    # Subquestion rewriting
    max_subquestion_rewrites: int = 2
    subquestion_rewrite_temperature: float = 0.3

    # Retrieval expansion
    max_retrieval_expansions: int = 3
    max_docs_per_expansion: int = 10
    max_accumulated_docs: int = 25
    query_rewrite_temperature: float = 0.3
    accumulate_recent_first: bool = True

    # Inspection prompt settings
    ref1_max_docs: int = 20
    ref1_max_chars_per_doc: int = 900

    # Early exit conditions
    exit_on_first_none: bool = True  # Exit context_inspector loop when error_stage=none


@dataclass
class ReasoningInspectorConfig:
    """Configuration for ReasoningInspector (Execution Inspection).

    Controls the solver retry with enhanced feedback.
    """
    # Solver retry
    max_solver_retries: int = 1
    retry_temperature: float = 0.5

    # Enhanced feedback options
    include_structured_feedback: bool = True
    include_fewshot_examples: bool = True
    include_document_highlights: bool = True

    # Inspection prompt settings
    ref2_max_docs: int = 25
    ref2_max_chars_per_doc: int = 900

    # Answer comparison settings
    conservative_selection: bool = True  # Prefer original when uncertain


@dataclass
class V29Config:
    """Combined configuration for inspection pipeline."""
    context_inspector: ContextInspectorConfig = field(default_factory=ContextInspectorConfig)
    reasoning_inspector: ReasoningInspectorConfig = field(default_factory=ReasoningInspectorConfig)

    # General settings
    enable_cascade_guard: bool = False
    enable_execution_guard: bool = True
    enable_posthoc_retrieval: bool = False

    @classmethod
    def default(cls) -> "V29Config":
        """Return default configuration."""
        return cls()

    @classmethod
    def aggressive(cls) -> "V29Config":
        """Return aggressive configuration with more retries."""
        return cls(
            context_inspector=ContextInspectorConfig(
                max_subquestion_rewrites=3,
                max_retrieval_expansions=4,
            ),
            reasoning_inspector=ReasoningInspectorConfig(
                max_solver_retries=2,
                conservative_selection=False,
            ),
        )

    @classmethod
    def conservative(cls) -> "V29Config":
        """Return conservative configuration with fewer retries."""
        return cls(
            context_inspector=ContextInspectorConfig(
                max_subquestion_rewrites=1,
                max_retrieval_expansions=2,
            ),
            reasoning_inspector=ReasoningInspectorConfig(
                max_solver_retries=1,
                conservative_selection=True,
            ),
        )