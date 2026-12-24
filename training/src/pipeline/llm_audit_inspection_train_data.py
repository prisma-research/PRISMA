#!/usr/bin/env python3
"""
LLM-based audit for inspection training data (JSONL), in batches of 100.

Goal: use an LLM (vLLM OpenAI-compatible API) to verify whether each sample's label
(`metadata.error_stage`) is consistent with the visible documents and the prompt content.

Outputs:
- kept.jsonl: original samples kept
- removed.jsonl: removed samples with explicit reasons + LLM verdict
- audit.jsonl: per-sample audit record (keep/remove + predicted stage + confidence)

Usage (ReasoningInspector example):
  python src/pipeline/llm_audit_inspection_train_data.py \\
    --input data/data_train/inspection/clean_ref2_strict_balanced.jsonl \\
    --task reasoning_inspector \\
    --base-url http://localhost:8003 \\
    --out-prefix data/data_train/inspection/llm_checked_ref2 \\
    --batch-size 100 \\
    --max-samples 300
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


LABEL_LINE_RE = re.compile(
    r"^\s*(none|subquestion|retrieval|reasoning|extraction)\s*\|\s*([123])\s*$",
    re.I,
)
LABEL_ANY_RE = re.compile(
    r"(none|subquestion|retrieval|reasoning|extraction)\s*\|\s*([123])",
    re.I,
)
REASON_TAG_RE = re.compile(r"<reason>\s*(.*?)\s*</reason>", re.I | re.S)


class VLLMClient:
    def __init__(self, base_url: str, model_name: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.model_name = model_name or self._get_model_name()

    def _get_model_name(self) -> str:
        try:
            resp = self.session.get(f"{self.base_url}/v1/models", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if data.get("data"):
                return data["data"][0]["id"]
        except Exception:
            pass
        return "default"

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        timeout: int = 180,
        max_retries: int = 3,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        last_err: Optional[Exception] = None
        for i in range(max_retries):
            try:
                resp = self.session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                last_err = e
                time.sleep(2 * (i + 1))
        raise last_err  # type: ignore[misc]


def _get_role_content(messages: List[Dict[str, Any]], role: str) -> str:
    for m in messages or []:
        if m.get("role") == role:
            return m.get("content", "") or ""
    return ""


def _parse_label_and_conf(text: str) -> Tuple[str, int]:
    """
    Expected output: one line: "<label>|<confidence>"
    Example: "extraction|3"
    """
    s = (text or "").strip()
    m = LABEL_LINE_RE.match(s)
    if not m:
        m = LABEL_ANY_RE.search(s)
    if not m:
        return "", 1
    label = m.group(1).strip().lower()
    conf = int(m.group(2))
    return label, conf


def _parse_reason(text: str) -> str:
    m = REASON_TAG_RE.search(text or "")
    if m:
        return m.group(1).strip()
    fallback = re.search(r"<reason>\s*(.*)$", text or "", re.I | re.S)
    return fallback.group(1).strip() if fallback else (text or "").strip()


def _build_explain_prompt(task: str, *, gold: str, pred: str, compact_sample: str) -> Tuple[str, str]:
    if task == "context_inspector":
        system = """You are auditing a ContextInspector (plan+retrieval inspection) training sample.
Explain briefly why the GOLD label is wrong and why PRED is correct, using ONLY the visible documents.
Output ONLY:
<reason>one sentence, cite Doc numbers like [Doc 2] if possible</reason>
"""
    else:
        system = """You are auditing a ReasoningInspector (execution inspection) training sample.
Explain briefly why the GOLD label is wrong and why PRED is correct, using ONLY the visible documents and the extracted answer.
Output ONLY:
<reason>one sentence, cite Doc numbers like [Doc 2] if possible</reason>
"""
    user = f"""GOLD label: {gold}
PRED label: {pred}

=== SAMPLE (compact) ===
{compact_sample}
"""
    return system, user


def _build_ref1_prompt(sample: Dict[str, Any]) -> Tuple[str, str]:
    """
    Returns (system_prompt, user_prompt).
    """
    meta = sample.get("metadata") or {}
    user = _get_role_content(sample.get("messages") or [], "user")

    def _extract_between(src: str, start: str, end: str) -> str:
        if start not in src:
            return ""
        tail = src.split(start, 1)[1]
        if end and end in tail:
            return tail.split(end, 1)[0].strip()
        return tail.strip()

    # Compact parsing (reduces token noise and improves judge stability)
    oq = _extract_between(user, "Original Question:", "\n\n")
    cur_sq = ""
    for ln in (user or "").splitlines():
        if ln.lower().startswith("current subquestion"):
            cur_sq = ln.split(":", 1)[-1].strip() if ":" in ln else ln.strip()
            break
    prev = _extract_between(user, "Previous Answers:", "\n\nRetrieved Documents:")
    docs = _extract_between(user, "Retrieved Documents:", "")
    if not docs:
        docs = user

    system = """You are a strict ContextInspector (plan+retrieval inspection) label auditor.
Decide the correct error_stage using ONLY the visible content. Do NOT use outside knowledge.

Definitions:
- subquestion: subquestion is malformed/ambiguous/wrong entity/wrong placeholder/wrong logic.
- retrieval: subquestion is valid, but the visible documents do NOT contain enough evidence to answer it.
- none: subquestion is valid AND the visible documents contain enough evidence to answer it.

Output EXACTLY ONE LINE:
none|1 OR none|2 OR none|3
subquestion|1 OR subquestion|2 OR subquestion|3
retrieval|1 OR retrieval|2 OR retrieval|3

Confidence:
1 = unsure / ambiguous
2 = likely
3 = very sure
"""
    user_prompt = f"""Original Question: {oq or "(missing)"}
Current Subquestion: {cur_sq or "(missing)"}
Previous Answers:
{prev or "(none)"}

Retrieved Documents:
{docs}
"""
    return system, user_prompt


def _build_ref2_prompt(sample: Dict[str, Any]) -> Tuple[str, str]:
    meta = sample.get("metadata") or {}
    user = _get_role_content(sample.get("messages") or [], "user")

    def _extract_between(src: str, start: str, end: str) -> str:
        if start not in src:
            return ""
        tail = src.split(start, 1)[1]
        if end and end in tail:
            return tail.split(end, 1)[0].strip()
        return tail.strip()

    oq = _extract_between(user, "Original Question:", "\n\n")
    subq = _extract_between(user, "Subquestion:", "\n\n")
    docs = _extract_between(user, "Retrieved Documents:", "\n\nSolver's Response:")
    if not docs:
        docs = _extract_between(user, "Retrieved Documents:", "")
    if not docs:
        docs = user
    extracted = _extract_between(user, "Extracted Answer:", "\n")

    system = """You are a strict ReasoningInspector (execution inspection) label auditor.
Decide the correct error_stage using ONLY the visible content. Do NOT use outside knowledge.
Judge ONLY the EXTRACTED_ANSWER (ignore solver XML formatting).

Definitions:
- none: extracted answer is correct and supported by the visible documents.
- reasoning: extracted answer is wrong/unsupported/contradicts docs OR is a rejection (Not found/Unknown/...).
- extraction: answer is mostly the right fact but wrong format/too verbose/wrong granularity.

IMPORTANT extraction rules (always mark extraction if these appear in EXTRACTED_ANSWER):
- Contains commentary like: "as documented", "which provides extensive details", "as described", "according to".
- Multiple clauses/sentences, or negation commentary (\"...; X is not mentioned\").
- Adds extra container/location not asked (e.g., \"Annapolis, Maryland\" when asked for city).

Output EXACTLY ONE LINE:
none|1 OR none|2 OR none|3
reasoning|1 OR reasoning|2 OR reasoning|3
extraction|1 OR extraction|2 OR extraction|3

Confidence:
1 = unsure / ambiguous
2 = likely
3 = very sure
"""
    user_prompt = f"""Original Question: {oq or "(missing)"}
Subquestion: {subq or "(missing)"}

Retrieved Documents:
{docs}

Extracted Answer: {extracted}
"""
    return system, user_prompt


def _load_jsonl(path: Path, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if max_samples is not None and len(out) >= max_samples:
                break
    return out


def _dump_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--task", type=str, required=True, choices=["context_inspector", "reasoning_inspector"])
    ap.add_argument("--base-url", type=str, default="http://localhost:8003")
    ap.add_argument("--out-prefix", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument(
        "--remove-threshold",
        type=int,
        default=3,
        choices=[1, 2, 3],
        help="Remove if predicted label != gold AND confidence >= threshold",
    )
    ap.add_argument(
        "--explain-removed",
        action="store_true",
        help="If set, generate a one-sentence explanation for each removed sample (extra LLM calls only for removed items).",
    )
    args = ap.parse_args()

    inp = Path(args.input)
    out_prefix = Path(args.out_prefix)
    samples = _load_jsonl(inp, args.max_samples)
    client = VLLMClient(args.base_url)

    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    audits: List[Dict[str, Any]] = []

    total = len(samples)
    print(f"Loaded {total} samples from {inp}")
    print(f"Using model: {client.model_name} @ {client.base_url}")

    def build(sample: Dict[str, Any]) -> Tuple[str, str]:
        return _build_ref1_prompt(sample) if args.task == "context_inspector" else _build_ref2_prompt(sample)

    for idx, sample in enumerate(samples, 1):
        meta = sample.get("metadata") or {}
        gold = str(meta.get("error_stage", "") or "").strip().lower()
        sys_p, usr_p = build(sample)
        resp = client.generate(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            max_tokens=32,
            temperature=0.0,
            top_p=1.0,
        )
        pred, conf = _parse_label_and_conf(resp)

        # Conservative delete: only remove when mismatch AND confidence >= threshold.
        decision = "keep"
        if pred and gold and pred != gold and conf >= args.remove_threshold:
            decision = "remove"
        if not pred:
            decision = "remove"

        audit_row = {
            "id": sample.get("id", ""),
            "task": args.task,
            "gold_error_stage": gold,
            "pred_error_stage": pred,
            "confidence": conf,
            "decision": decision,
            "raw": resp,
        }

        if decision == "remove" and args.explain_removed and pred:
            esys, eusr = _build_explain_prompt(args.task, gold=gold, pred=pred, compact_sample=usr_p)
            exp = client.generate(
                [{"role": "system", "content": esys}, {"role": "user", "content": eusr}],
                max_tokens=128,
                temperature=0.0,
                top_p=1.0,
            )
            audit_row["explanation"] = _parse_reason(exp)

        audits.append(audit_row)

        if decision == "keep":
            kept.append(sample)
        else:
            removed.append({"id": sample.get("id", ""), "gold_error_stage": gold, "audit": audit_row})

        if idx % args.batch_size == 0 or idx == total:
            # batch summary
            kept_n = len(kept)
            rem_n = len(removed)
            print(f"[{idx}/{total}] kept={kept_n} removed={rem_n} (batch_size={args.batch_size})")

    kept_out = out_prefix.with_name(out_prefix.name + "_kept.jsonl")
    removed_out = out_prefix.with_name(out_prefix.name + "_removed.jsonl")
    audit_out = out_prefix.with_name(out_prefix.name + "_audit.jsonl")

    _dump_jsonl(kept_out, kept)
    _dump_jsonl(removed_out, removed)
    _dump_jsonl(audit_out, audits)

    print(f"Saved kept:   {kept_out}")
    print(f"Saved removed:{removed_out}")
    print(f"Saved audit:  {audit_out}")


if __name__ == "__main__":
    main()
