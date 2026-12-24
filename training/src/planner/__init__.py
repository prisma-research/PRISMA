"""
Planner module for Prisma.

The planner is responsible for query decomposition and planning the retrieval strategy
for multi-hop question answering.

This module provides:
- PlannerClient: HTTP client for planner model server
- extracts: Utilities for parsing planner outputs
- server: Swift deploy wrapper with config support
"""

from src.planner.client import (
    PlannerClient,
    check_planner_server_ready,
    load_planner_client,
    replace_answer_placeholders,
)
from src.planner.extracts import extract_reasoning, extract_subquestions

__all__ = [
    "PlannerClient",
    "check_planner_server_ready",
    "load_planner_client",
    "replace_answer_placeholders",
    "extract_reasoning",
    "extract_subquestions",
]
