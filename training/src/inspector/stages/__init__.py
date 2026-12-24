"""
Inspector stages module.

Provides implementations for all inspection stages:
- LocalInspector: Plan validation with auto-retry (legacy)
- ShortcutInspector: Evidence lookup for memory shortcuts (disabled)
- GlobalInspector: Trajectory analysis and failure diagnosis (disabled for now)
- ContextInspector: Inspector A - subquestion + retrieval check
- ReasoningInspector: Inspector B - answer quality check
"""

from src.inspector.stages.local_inspector import LocalInspector
from src.inspector.stages.shortcut_inspector import ShortcutInspector
from src.inspector.stages.global_inspector import GlobalInspector
from src.inspector.stages.context_inspector import ContextInspector
from src.inspector.stages.reasoning_inspector import ReasoningInspector

__all__ = [
    "LocalInspector",
    "ShortcutInspector",
    "GlobalInspector",
    "ContextInspector",
    "ReasoningInspector",
]
