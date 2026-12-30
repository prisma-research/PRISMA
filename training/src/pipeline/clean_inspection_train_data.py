#!/usr/bin/env python3
"""
Clean and audit inspection GRPO training data (JSONL).

This script is intentionally strict and produces:
- A cleaned JSONL (kept samples)
- A removed JSONL (one line per removed sample with explicit reasons)
- An optional balanced cleaned JSONL (per-class equalized) for stable RL training

The main goal is to remove samples that are internally inconsistent, especially:
- Doc-visibility mismatch: solver cites Document/[sources] IDs > docs shown to the inspector
- Rejection answers labeled as `none`/`extraction` (should be reasoning)
- `none` / `extraction` labels where ground-truth cannot be found in shown docs (likely evidence mismatch)

Usage example:
  python src/pipeline/clean_inspection_train_data.py \\
    --context_inspector-in data/data_train/inspection/inspection1_train_final_clean.jsonl \\
    --reasoning_inspector-in data/data_train/inspection/inspection2_train_final_clean.jsonl \\
    --out-prefix data/data_train/inspection/clean --balance
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DOC_RE = re.compile(r"\[Doc\s+(\d+)\]", re.I)
DOC_REF_RE = re.compile(r"document\s*\[(\d+)\]", re.I)
SOURCES_RE = re.compile(r"<sources>\s*\[([^\]]*)\]\s*</sources>", re.I | re.S)
ERROR_STAGE_RE = re.compile(r"<error_stage>\s*(.*?)\s*</error_stage>", re.I | re.S)
NUM_RE = re.compile(r"\d+")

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


def normalize_text(s: str) -> str:
    """Cheap normalization for substring checks."""
    return " ".join((s or "").lower().strip().split())


def is_rejection(answer: str) -> bool:
    if not answer:
        return True
    a = normalize_text(answer)
    if len(a) < 3:
        return True
    return any(k in a for k in REJECTION_KEYWORDS)


def _read_jsonl(path: Path) -> Iterable[Tuple[int, str, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            yield i, line, json.loads(line)


def _get_message_content(messages: List[Dict[str, Any]], role: str) -> str:
    for m in messages or []:
        if m.get("role") == role:
            return m.get("content", "") or ""
    return ""


def _extract_assistant_stage(messages: List[Dict[str, Any]]) -> str:
    assistant = _get_message_content(messages, "assistant")
    m = ERROR_STAGE_RE.search(assistant or "")
    return (m.group(1).strip().lower() if m else "")


def _max_doc_in_prompt(user_text: str) -> int:
    nums = [int(x) for x in DOC_RE.findall(user_text or "")]
    return max(nums) if nums else 0


def _extract_solver_response_block(user_text: str) -> str:
    """
    Extract the 'Solver's Response' block from the user message when present.
    This dataset typically embeds it between:
      Solver's Response: ... Extracted Answer:
    """
    if "Solver's Response:" in user_text and "Extracted Answer:" in user_text:
        return user_text.split("Solver's Response:", 1)[1].split("Extracted Answer:", 1)[0]
    return ""


def _extract_extracted_answer(user_text: str) -> str:
    if "Extracted Answer:" not in user_text:
        return ""
    return user_text.split("Extracted Answer:", 1)[1].split("\n", 1)[0].strip()


def _max_doc_referenced(solver_response: str) -> int:
    nums: List[int] = []
    nums.extend(int(x) for x in DOC_REF_RE.findall(solver_response or ""))
    m = SOURCES_RE.search(solver_response or "")
    if m:
        nums.extend(int(x) for x in NUM_RE.findall(m.group(1)))
    return max(nums) if nums else 0


def _ground_truth_in_docs(user_text: str, ground_truth: str) -> bool:
    if not ground_truth:
        return False
    if "Retrieved Documents:" not in user_text:
        return False
    docs_text = user_text.split("Retrieved Documents:", 1)[1]
    return normalize_text(ground_truth) in normalize_text(docs_text)


@dataclass
class RemovedRecord:
    id: str
    type: str
    error_stage: str
    line_no: int
    reasons: List[str]


def _audit_common(ex: Dict[str, Any], *, line_no: int) -> Tuple[List[str], str, str, List[Dict[str, Any]], Dict[str, Any]]:
    reasons: List[str] = []
    ex_id = str(ex.get("id", "") or "")
    ex_type = str(ex.get("type", "") or "")
    messages = ex.get("messages")
    metadata = ex.get("metadata") or {}

    if not ex_id:
        reasons.append("missing_id")
    if not ex_type:
        reasons.append("missing_type")
    if not isinstance(messages, list) or not messages:
        reasons.append("missing_messages")
        messages = []
    if not isinstance(metadata, dict):
        reasons.append("metadata_not_dict")
        metadata = {}

    meta_stage = str(metadata.get("error_stage", "") or "").strip().lower()
    assistant_stage = _extract_assistant_stage(messages)

    # If metadata is missing but assistant tag exists, fill it in-place.
    # This is a safe normalization step: downstream training often needs metadata.error_stage.
    if not meta_stage and assistant_stage:
        metadata["error_stage"] = assistant_stage
        meta_stage = assistant_stage

    if not meta_stage:
        reasons.append("missing_error_stage(meta+assistant_missing)")

    if not assistant_stage:
        reasons.append("missing_assistant_error_stage_tag")
    elif meta_stage and assistant_stage != meta_stage:
        reasons.append(f"stage_mismatch(meta={meta_stage},assistant={assistant_stage})")

    # Always use metadata stage as authoritative label for grouping (after fill).
    return reasons, ex_id, ex_type, messages, metadata


def _audit_ref1(ex: Dict[str, Any], *, line_no: int) -> Tuple[List[str], str]:
    reasons, ex_id, ex_type, messages, metadata = _audit_common(ex, line_no=line_no)
    stage = str(metadata.get("error_stage", "") or "").strip().lower()

    if ex_type != "plan_retrieval":
        reasons.append("wrong_type_expected_plan_retrieval")
        return reasons, stage
    if stage not in {"none", "subquestion", "retrieval"}:
        reasons.append("invalid_error_stage")
        return reasons, stage

    user = _get_message_content(messages, "user")
    gt = str(metadata.get("ground_truth", "") or "").strip()

    # Strict evidence checks for ContextInspector:
    # - none: ground-truth should be present in shown docs (otherwise likely doc mismatch)
    # - retrieval: ground-truth should NOT be present in shown docs (otherwise mislabeled retrieval)
    if stage == "none" and gt and not _ground_truth_in_docs(user, gt):
        reasons.append("ref1_none_gt_not_in_docs")
    if stage == "retrieval" and gt and _ground_truth_in_docs(user, gt):
        reasons.append("ref1_retrieval_gt_found_in_docs")

    return reasons, stage


def _audit_ref2(ex: Dict[str, Any], *, line_no: int) -> Tuple[List[str], str]:
    reasons, ex_id, ex_type, messages, metadata = _audit_common(ex, line_no=line_no)
    stage = str(metadata.get("error_stage", "") or "").strip().lower()

    if ex_type != "execution":
        reasons.append("wrong_type_expected_execution")
        return reasons, stage
    if stage not in {"none", "reasoning", "extraction"}:
        reasons.append("invalid_error_stage")
        return reasons, stage

    user = _get_message_content(messages, "user")
    docs_max = _max_doc_in_prompt(user)
    if docs_max <= 0:
        reasons.append("no_docs_in_prompt")

    exec_resp = _extract_solver_response_block(user)
    mx_ref = _max_doc_referenced(exec_resp)
    if docs_max > 0 and mx_ref > docs_max:
        reasons.append(f"doc_ref_mismatch(max_ref={mx_ref},docs_max={docs_max})")

    extracted_answer = _extract_extracted_answer(user)
    if is_rejection(extracted_answer) and stage != "reasoning":
        reasons.append("rejection_mislabeled_non_reasoning")

    # For none/extraction, require ground_truth to be present in shown docs to avoid training on
    # hidden-evidence trajectories.
    gt = str(metadata.get("ground_truth", "") or "").strip()
    if stage in {"none", "extraction"} and gt and not _ground_truth_in_docs(user, gt):
        reasons.append("ref2_gt_not_in_docs_for_none_or_extraction")

    return reasons, stage


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _balance_by_stage(
    samples: List[Dict[str, Any]],
    stage_key: str,
    allowed_stages: List[str],
    seed: int,
) -> List[Dict[str, Any]]:
    by_stage: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        stage = str((s.get("metadata") or {}).get(stage_key, "") or "").strip().lower()
        by_stage[stage].append(s)

    missing = [st for st in allowed_stages if st not in by_stage]
    if missing:
        raise SystemExit(f"Cannot balance: missing stages {missing}")

    min_n = min(len(by_stage[st]) for st in allowed_stages)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for st in allowed_stages:
        lst = list(by_stage[st])
        rng.shuffle(lst)
        out.extend(lst[:min_n])
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--context_inspector-in", type=str, required=True, help="ContextInspector jsonl path")
    ap.add_argument("--reasoning_inspector-in", type=str, required=True, help="ReasoningInspector jsonl path")
    ap.add_argument("--out-prefix", type=str, required=True, help="Output prefix path (no extension)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--balance", action="store_true", help="Also write balanced outputs (per-class equal)")
    args = ap.parse_args()

    ref1_in = Path(args.ref1_in)
    ref2_in = Path(args.ref2_in)
    out_prefix = Path(args.out_prefix)

    ref1_kept: List[Dict[str, Any]] = []
    ref2_kept: List[Dict[str, Any]] = []
    ref1_removed: List[Dict[str, Any]] = []
    ref2_removed: List[Dict[str, Any]] = []

    ref1_reason_counts = Counter()
    ref2_reason_counts = Counter()
    ref1_stage_counts = Counter()
    ref2_stage_counts = Counter()

    # ContextInspector
    for line_no, _raw, ex in _read_jsonl(ref1_in):
        reasons, stage = _audit_ref1(ex, line_no=line_no)
        if reasons:
            rec = RemovedRecord(
                id=str(ex.get("id", "") or ""),
                type=str(ex.get("type", "") or ""),
                error_stage=str((ex.get("metadata") or {}).get("error_stage", "") or ""),
                line_no=line_no,
                reasons=reasons,
            )
            ref1_removed.append(rec.__dict__)
            for r in reasons:
                ref1_reason_counts[r] += 1
        else:
            ref1_kept.append(ex)
            ref1_stage_counts[stage] += 1

    # ReasoningInspector
    for line_no, _raw, ex in _read_jsonl(ref2_in):
        reasons, stage = _audit_ref2(ex, line_no=line_no)
        if reasons:
            rec = RemovedRecord(
                id=str(ex.get("id", "") or ""),
                type=str(ex.get("type", "") or ""),
                error_stage=str((ex.get("metadata") or {}).get("error_stage", "") or ""),
                line_no=line_no,
                reasons=reasons,
            )
            ref2_removed.append(rec.__dict__)
            for r in reasons:
                ref2_reason_counts[r] += 1
        else:
            ref2_kept.append(ex)
            ref2_stage_counts[stage] += 1

    # Write outputs
    ref1_out = out_prefix.with_name(out_prefix.name + "_ref1_strict.jsonl")
    ref2_out = out_prefix.with_name(out_prefix.name + "_ref2_strict.jsonl")
    ref1_removed_out = out_prefix.with_name(out_prefix.name + "_ref1_removed.jsonl")
    ref2_removed_out = out_prefix.with_name(out_prefix.name + "_ref2_removed.jsonl")
    report_out = out_prefix.with_name(out_prefix.name + "_report.json")

    _write_jsonl(ref1_out, ref1_kept)
    _write_jsonl(ref2_out, ref2_kept)
    _write_jsonl(ref1_removed_out, ref1_removed)
    _write_jsonl(ref2_removed_out, ref2_removed)

    report = {
        "inputs": {"context_inspector": str(ref1_in), "reasoning_inspector": str(ref2_in)},
        "outputs": {
            "ref1_strict": str(ref1_out),
            "ref2_strict": str(ref2_out),
            "ref1_removed": str(ref1_removed_out),
            "ref2_removed": str(ref2_removed_out),
        },
        "counts": {
            "ref1_in": len(ref1_kept) + len(ref1_removed),
            "ref1_kept": len(ref1_kept),
            "ref1_removed": len(ref1_removed),
            "ref2_in": len(ref2_kept) + len(ref2_removed),
            "ref2_kept": len(ref2_kept),
            "ref2_removed": len(ref2_removed),
        },
        "stage_counts": {"context_inspector": dict(ref1_stage_counts), "reasoning_inspector": dict(ref2_stage_counts)},
        "top_remove_reasons": {
            "context_inspector": ref1_reason_counts.most_common(30),
            "reasoning_inspector": ref2_reason_counts.most_common(30),
        },
    }

    if args.balance:
        ref1_bal = _balance_by_stage(
            ref1_kept, stage_key="error_stage", allowed_stages=["none", "subquestion", "retrieval"], seed=args.seed
        )
        ref2_bal = _balance_by_stage(
            ref2_kept, stage_key="error_stage", allowed_stages=["none", "reasoning", "extraction"], seed=args.seed
        )
        ref1_bal_out = out_prefix.with_name(out_prefix.name + "_ref1_strict_balanced.jsonl")
        ref2_bal_out = out_prefix.with_name(out_prefix.name + "_ref2_strict_balanced.jsonl")
        _write_jsonl(ref1_bal_out, ref1_bal)
        _write_jsonl(ref2_bal_out, ref2_bal)
        report["outputs"]["ref1_strict_balanced"] = str(ref1_bal_out)
        report["outputs"]["ref2_strict_balanced"] = str(ref2_bal_out)
        report["counts"]["ref1_balanced"] = len(ref1_bal)
        report["counts"]["ref2_balanced"] = len(ref2_bal)
        report["stage_counts"]["ref1_balanced"] = dict(Counter((x["metadata"]["error_stage"] for x in ref1_bal)))
        report["stage_counts"]["ref2_balanced"] = dict(Counter((x["metadata"]["error_stage"] for x in ref2_bal)))

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Strict cleaning done ===")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print("Top reasoning_inspector remove reasons:", report["top_remove_reasons"]["reasoning_inspector"][:10])


if __name__ == "__main__":
    main()
