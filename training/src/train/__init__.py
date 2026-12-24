"""
General training module for Prisma.

This module provides reusable training classes for
training different components (solver, planner, etc.).

Note: Reward functions have been moved to src/eval/ module.
Use src.eval.rewards.solver_rewards and src.eval.rewards.planner_rewards.
"""

from .grpo_trainer import GRPOTrainer
from .sft_trainer import SFTTrainer

__all__ = [
    'GRPOTrainer',
    'SFTTrainer',
]
