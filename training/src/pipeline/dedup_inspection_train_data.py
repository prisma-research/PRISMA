#!/usr/bin/env python3
"""
Deduplicate inspection training JSONL by `id`, keeping the best sample per id.

- Groups by `id`
- Scores each candidate (task-aware heuristics)
- Keeps the best one, removes the rest (saved to *_removed_dups.jsonl)

Usage:
  python src/pipeline/dedup_inspection_train_data.py \\
    --input data/data_train/inspection/clean_ref2_strict.jsonl \\
    --task reasoning_inspector \\
    --output data/data_train/inspection/clean_ref2_dedup.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


REJECTION_KEYWORDS = [
    "cannot be determined",
    "not specified",
    "not provided",
    "no information",
    "cannot determine",
    "unable to determine",
    "not mentioned",
    "not clear",
    "unclear",
    "insufficient",
    "does not provide",
    "does not mention",
    "does not specify",
    "not available",
    "not stated",
    "cannot find",
    "not found",
    "not found in the documents",
    "not in the documents",
    "not in the provided documents",
    "not supported",
    "no evidence",
    "no clear evidence",
    "cannot answer",
    "cannot be answered",
    "unknown",
    "n/a",
]


def _norm(s: str) -> str:
    return " ".join((s or "").lower().strip().split())


def _is_rejection(answer: str) -> bool:
    if not answer:
        return True
    a = _norm(answer)
    if len(a) < 3:
        return True
    return any(k in a for k in REJECTION_KEYWORDS)


def _get_role_content(messages: List[Dict[str, Any]], role: str) -> str:
    for m in messages or []:
        if m.get("role") == role:
            return m.get("content", "") or ""
    return ""


def _extract_between(src: str, start: str, end: str) -> str:
    if start not in src:
        return ""
    tail = src.split(start, 1)[1]
    if end and end in tail:
        return tail.split(end, 1)[0].strip()
    return tail.strip()


def _contains_docs(user_text: str, needle: str) -> bool:
    if not needle:
        return False
    if "Retrieved Documents:" not in user_text:
        return False
    docs = user_text.split("Retrieved Documents:", 1)[1]
    return _norm(needle) in _norm(docs)


def _score_ref2(ex: Dict[str, Any]) -> float:
    meta = ex.get("metadata") or {}
    stage = str(meta.get("error_stage", "") or "").strip().lower()
    gt = str(meta.get("ground_truth", "") or "").strip()
    user = _get_role_content(ex.get("messages") or [], "user")
    extracted = _extract_between(user, "Extracted Answer:", "\n")

    score = 0.0

    # Prefer samples where metadata stage exists and is valid
    if stage in {"none", "reasoning", "extraction"}:
        score += 1.0
    else:
        score -= 5.0

    # Common quality signals
    if extracted:
        score -= min(len(extracted), 200) / 2000.0  # tiny penalty for verbosity

    if stage == "none":
        # Best if extracted exactly matches ground truth and is supported by docs.
        if gt and _norm(extracted) == _norm(gt):
            score += 5.0
        if gt and _contains_docs(user, gt):
            score += 2.0
        if extracted and _contains_docs(user, extracted):
            score += 1.0
        # Penalize verbose markers for none
        if any(tok in (extracted or "").lower() for tok in ["as documented", "which provides extensive details", "as described", "according to"]):
            score -= 3.0
        if "," in (extracted or "") and gt and "," not in gt and len(extracted) > len(gt) + 5:
            score -= 2.0

    elif stage == "extraction":
        # Prefer obvious extraction-pattern answers
        if any(tok in (extracted or "").lower() for tok in ["as documented", "which provides extensive details", "as described", "according to"]):
            score += 2.0
        if gt and _contains_docs(user, gt):
            score += 1.0
        if extracted and _contains_docs(user, extracted):
            score += 1.0
        if gt and _norm(extracted) == _norm(gt):
            score -= 2.0  # probably shouldn't be extraction if perfectly minimal

    elif stage == "reasoning":
        # Prefer rejection or clearly unsupported answers
        if _is_rejection(extracted):
            score += 2.0
        if extracted and not _contains_docs(user, extracted):
            score += 1.0
        if gt and _norm(extracted) == _norm(gt):
            score -= 5.0

    return score


PRONOUN_RE = re.compile(r"\b(it|they|them|he|she|him|her|their)\b", re.I)


def _score_ref1(ex: Dict[str, Any]) -> float:
    meta = ex.get("metadata") or {}
    stage = str(meta.get("error_stage", "") or "").strip().lower()
    gt = str(meta.get("ground_truth", "") or "").strip()
    user = _get_role_content(ex.get("messages") or [], "user")

    # current subquestion line
    cur_sq = ""
    for ln in (user or "").splitlines():
        if ln.lower().startswith("current subquestion"):
            cur_sq = ln.split(":", 1)[-1].strip() if ":" in ln else ln.strip()
            break

    score = 0.0
    if stage in {"none", "subquestion", "retrieval"}:
        score += 1.0
    else:
        score -= 5.0

    if stage == "none":
        if gt and _contains_docs(user, gt):
            score += 5.0
        else:
            score -= 3.0
        # prefer non-pronoun-y subquestions
        if PRONOUN_RE.search(cur_sq):
            score -= 1.0

    elif stage == "retrieval":
        # Prefer cases where gt is absent from docs
        if gt and not _contains_docs(user, gt):
            score += 4.0
        else:
            score -= 3.0

    elif stage == "subquestion":
        # Prefer clear subquestion issues (pronoun / vague)
        if PRONOUN_RE.search(cur_sq):
            score += 2.0
        if len(cur_sq.strip()) < 8:
            score += 1.0

    return score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--task", type=str, required=True, choices=["context_inspector", "reasoning_inspector"])
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--removed-dups", type=str, default="", help="Optional output for removed duplicates JSONL")
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.output)
    removed_out = Path(args.removed_dups) if args.removed_dups else out.with_suffix("").with_name(out.stem + "_removed_dups.jsonl")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with inp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            ex_id = str(ex.get("id", "") or "")
            groups[ex_id].append(ex)

    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []

    score_fn = _score_ref1 if args.task == "context_inspector" else _score_ref2

    for ex_id, lst in groups.items():
        if len(lst) == 1:
            kept.append(lst[0])
            continue
        scored = [(score_fn(ex), i, ex) for i, ex in enumerate(lst)]
        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
        best = scored[0][2]
        kept.append(best)
        for s, _, ex in scored[1:]:
            removed.append({"id": ex_id, "score": s, "kept_score": scored[0][0], "sample": ex})

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with removed_out.open("w", encoding="utf-8") as f:
        for r in removed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Input:  {inp}  total={sum(len(v) for v in groups.values())}  unique_ids={len(groups)}")
    print(f"Kept:   {len(kept)}  Removed duplicates: {len(removed)}")
    print(f"Output: {out}")
    print(f"Removed: {removed_out}")


if __name__ == "__main__":
    main()
