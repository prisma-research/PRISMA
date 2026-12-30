"""
Solver module for Prisma.

The solver is responsible for answering questions using retrieved documents.

This module provides:
- SolverClient: HTTP client for solver model server
- extracts: Utilities for parsing solver outputs
- server: Swift deploy wrapper with config support
"""

from src.solver.client import SolverClient, check_solver_server_ready, load_solver_client
from src.solver.extracts import extract_answer, extract_support_ids, normalize_answer

__all__ = [
    "SolverClient",
    "check_solver_server_ready",
    "load_solver_client",
    "extract_answer",
    "extract_support_ids",
    "normalize_answer",
]
