"""
Inspector prompts module.

Provides prompt templates for inspection stages:
- LocalInspectionPrompt: Plan validation (legacy)
- ShortcutInspectionPrompt: Memory lookup (disabled)
- GlobalInspectionPrompt: Trajectory analysis (disabled for now)
- ContextInspectionPrompt: Inspector A - subquestion + retrieval check
- ReasoningInspectionPrompt: Inspector B - answer quality check
"""

from src.inspector.prompts.local_inspection import LocalInspectionPrompt
from src.inspector.prompts.shortcut_inspection import ShortcutInspectionPrompt
from src.inspector.prompts.global_inspection import GlobalInspectionPrompt
from src.inspector.prompts.context_inspection import ContextInspectionPrompt
from src.inspector.prompts.reasoning_inspection import ReasoningInspectionPrompt

__all__ = [
    "LocalInspectionPrompt",
    "ShortcutInspectionPrompt",
    "GlobalInspectionPrompt",
    "ContextInspectionPrompt",
    "ReasoningInspectionPrompt",
]
