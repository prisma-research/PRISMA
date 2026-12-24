"""Phase-aware reward used for the released 200-step Inspector.

Invalid stages and invalid no-error sentinels score zero. A correct error
classification can earn up to 0.2 extra credit for explanation formatting.
The bonus checks syntax. It has no document input to validate citation bounds
or evidential support. The separate annotation tool checks visible citations.
"""

import re
from typing import List, Optional

VALID = {
    "ref1": {"none", "subquestion", "retrieval"},
    "ref2": {"none", "reasoning", "extraction"},
    "plan_retrieval": {"none", "subquestion", "retrieval"},
    "execution": {"none", "reasoning", "extraction"},
}

# issue-types whose justification structurally cannot cite a [n] (absence / structural)
_NO_CITE = {
    "entity-absent",
    "empty-docs",
    "refusal-dependency",
    "unresolved-placeholder",
    "unanswerable-constraint",
}

_STAGE_RE = re.compile(r"<error_stage>\s*([a-zA-Z_]+)\s*</error_stage>", re.I)
_EXPL_RE = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.S | re.I)
_ISSUE_RE = re.compile(r"^\s*\[([a-z\-]+)\]")
_CITE_RE = re.compile(r"\[\d+\]")
_FIX_RE = re.compile(r"\bFix:")


def _stage(pred: str) -> Optional[str]:
    m = _STAGE_RE.search(pred)
    return m.group(1).lower() if m else None


def _expl(pred: str) -> str:
    m = _EXPL_RE.search(pred)
    return m.group(1).strip() if m else ""


def _norm_phase(phase: str) -> str:
    # lowercase + strip so 'Ref1', ' ref1 ', 'PLAN_RETRIEVAL' do not silently
    # fall through to the ref2 default and gate a whole phase's reward to 0.
    p = str(phase).strip().lower()
    return "ref1" if p in ("ref1", "plan_retrieval") else "ref2"


def stage_match_score(pred_stage: str, gold_stage: str, phase: str) -> float:
    """Asymmetric stage-match matrix. Inputs already validated against the enum."""
    if pred_stage == gold_stage:
        return 1.0
    # Passing a real error incurs the largest penalty.
    if gold_stage != "none" and pred_stage == "none":
        return -1.0
    # A false alarm triggers an extra retry.
    if gold_stage == "none" and pred_stage != "none":
        return 0.2
    # Partial credit for detecting an error in the wrong stage.
    ph = _norm_phase(phase)
    if ph == "ref2":
        # Reasoning and extraction errors both trigger a Solver retry.
        return 0.6
    # Ref1 distinguishes subquestion repair from retrieval expansion.
    return 0.4


def explanation_grounding(pred_stage: str, expl: str) -> float:
    """Score the forms of the issue tag, Fix marker and citation."""
    if pred_stage == "none":
        return 0.0
    score = 0.0
    m = _ISSUE_RE.match(expl)
    issue = m.group(1) if m else None
    if issue:
        score += 0.5  # leading [issue-type] present
    if _FIX_RE.search(expl):
        score += 0.25  # literal Fix: marker
    # citation only when the issue-type can structurally cite
    if issue in _NO_CITE:
        score += 0.25  # citation exempt
    elif _CITE_RE.search(expl):
        score += 0.25  # numeric marker [n]
    return min(1.0, score)


def stage_reward_score(pred: str, gold_stage: str, phase: str) -> float:
    """Apply stage scoring and the correct-error explanation format bonus."""
    ph = _norm_phase(phase)
    pred_stage = _stage(pred)
    # ---- format gate (multiplicative) ----
    if pred_stage is None or pred_stage not in VALID[ph]:
        return 0.0
    if not _EXPL_RE.search(pred):
        return 0.0
    expl = _expl(pred)
    if pred_stage == "none":
        # require the canonical "OK" sentinel for none
        if expl.upper() != "OK":
            return 0.0
    # ---- graded reward ----
    base = stage_match_score(pred_stage, gold_stage, ph)
    bonus = 0.2 * explanation_grounding(pred_stage, expl)
    if pred_stage == gold_stage and gold_stage != "none":
        return base + bonus
    return base


# ========================================
# GRPO entry point
# ========================================


def _contents(completions):
    try:
        return [c[0]["content"] for c in completions]
    except Exception:
        return completions


def stage_match_reward(completions, gold_error_stage, phase, **kwargs) -> List[float]:
    """GRPO reward. Requires per-sample `gold_error_stage` and `phase` columns.

    gold_error_stage : List[str]  e.g. ["none","retrieval","subquestion",...]
    phase            : List[str]  e.g. ["ref1","ref2",...] (or plan_retrieval/execution)
    """
    preds = _contents(completions)
    out = []
    for pred, gold, ph in zip(preds, gold_error_stage, phase):
        out.append(stage_reward_score(pred, str(gold).lower(), ph))
    return out
