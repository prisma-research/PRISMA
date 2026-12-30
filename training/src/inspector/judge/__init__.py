"""
Judge module for evaluating inspection quality.
"""

from .context_inspector_quality_prompt import Ref1QualityJudgePrompt
from .reasoning_inspector_quality_prompt import Ref2QualityJudgePrompt

__all__ = ['Ref1QualityJudgePrompt', 'Ref2QualityJudgePrompt']
