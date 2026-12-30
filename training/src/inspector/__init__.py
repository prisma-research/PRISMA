"""
Inspector module for Prisma.

Provides inspection workflow:
- Stage 1 (Local): Plan validation before execution (legacy)
- Stage 2 (Shortcut): Memory lookup to skip redundant reasoning (disabled)
- Stage 3 (Global): Trajectory analysis and failure diagnosis (disabled for now)

New 2-Stage Local Inspectors:
- ContextInspector: Inspector A - subquestion + retrieval check
- ReasoningInspector: Inspector B - answer quality check
"""

from src.inspector.client import (
    InspectorClient,
    check_inspector_server_ready,
    load_inspector_client,
)
from src.inspector.extracts import (
    extract_validation_result,
    extract_shortcut_result,
    extract_global_inspection_result,
    extract_inspection_result,
    extract_context_inspection,
    extract_reasoning_inspection,
    validate_format,
)
from src.inspector.stages import (
    LocalInspector,
    ShortcutInspector,
    GlobalInspector,
    ContextInspector,
    ReasoningInspector,
)
from src.inspector.prompts import (
    LocalInspectionPrompt,
    ShortcutInspectionPrompt,
    GlobalInspectionPrompt,
    ContextInspectionPrompt,
    ReasoningInspectionPrompt,
)

__all__ = [
    # Client
    "InspectorClient",
    "check_inspector_server_ready",
    "load_inspector_client",
    # Extracts
    "extract_validation_result",
    "extract_shortcut_result",
    "extract_global_inspection_result",
    "extract_inspection_result",
    "extract_context_inspection",
    "extract_reasoning_inspection",
    "validate_format",
    # Stages (legacy)
    "LocalInspector",
    "ShortcutInspector",
    "GlobalInspector",
    # Stages (new 2-stage local inspectors)
    "ContextInspector",
    "ReasoningInspector",
    # Prompts (legacy)
    "LocalInspectionPrompt",
    "ShortcutInspectionPrompt",
    "GlobalInspectionPrompt",
    # Prompts (new)
    "ContextInspectionPrompt",
    "ReasoningInspectionPrompt",
]
