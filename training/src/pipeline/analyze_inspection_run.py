#!/usr/bin/env python3
"""Summarize final-hop scores, retries and evidence in an inspection run.

Usage:
  python src/pipeline/analyze_inspection_run.py --run-dir "$RUN_DIR"
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


DOC_LINE_RE = re.compile(r"^\[(\d+)\] ", re.M)
SOURCES_RE = re.compile(r"<sources>\s*(.*?)\s*</sources>", re.S | re.I)
NUM_RE = re.compile(r"\d+")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _max_doc_id_in_solver_prompt(solver_user_prompt: str) -> int:
    nums = [int(x) for x in DOC_LINE_RE.findall(solver_user_prompt or "")]
    return max(nums) if nums else 0


def _max_cited_doc_id(solver_response: str) -> int:
    m = SOURCES_RE.search(solver_response or "")
    if not m:
        return 0
    nums = [int(x) for x in NUM_RE.findall(m.group(1))]
    return max(nums) if nums else 0


def _bucket_ref2_explanation(expl: str) -> str:
    e = (expl or "").lower()
    if "numbered [1] to [10]" in e or "none of the retrieved documents are numbered" in e:
        return "doc_number_mismatch"
    if "not supported" in e or "not in the documents" in e or "documents do not" in e or "missing" in e:
        return "missing_evidence"
    if "too verbose" in e or "wrong format" in e or "extract" in e:
        return "extraction_format"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="", help="Run directory containing results.json/full_traces.json")
    ap.add_argument("--results", type=str, default="", help="Path to results.json")
    ap.add_argument("--traces", type=str, default="", help="Path to full_traces.json")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser() if args.run_dir else None
    results_path = Path(args.results).expanduser() if args.results else None
    traces_path = Path(args.traces).expanduser() if args.traces else None

    if run_dir:
        if not results_path:
            results_path = run_dir / "results.json"
        if not traces_path:
            traces_path = run_dir / "full_traces.json"

    if not results_path or not results_path.exists():
        raise SystemExit(f"results.json not found: {results_path}")

    results = _load_json(results_path)
    cfg = results.get("config", {})
    metrics = results.get("metrics", {})
    print("=== Headline ===")
    print(f"run: {results_path.parent}")
    if cfg:
        print(f"num_samples={cfg.get('num_samples')}  retrieval_mode={cfg.get('retrieval_mode')}  top_k={cfg.get('top_k')}")
    if metrics:
        if "no_inspection" in metrics:
            first, last = "no_inspection", "with_inspection"
        else:
            first = "initial_final_hop" if "initial_final_hop" in metrics else "before_inspection"
            last = "after_inspection"
        before, after = metrics[first], metrics[last]
        for key, values in ((first, before), (last, after)):
            print(f"{key}: EM={values['em']*100:.1f}% F1={values['f1']*100:.2f}%")
        print(f"Change in EM: {(after['em'] - before['em'])*100:+.2f} pp")
        print(f"Change in F1: {(after['f1'] - before['f1'])*100:+.2f} pp")

    if not traces_path or not traces_path.exists():
        print("\n(full_traces.json not provided / not found, skipping trace-level analysis)")
        return

    traces: List[Dict[str, Any]] = _load_json(traces_path)

    ref2_stage = Counter()
    ref2_reason_bucket = Counter()
    retries = 0
    subqs = 0
    exec_doc_count = Counter()
    cited_max = Counter()
    cited_gt_10 = 0

    for q in traces:
        for sub in q.get("subquestion_traces", []) or []:
            subqs += 1
            ex = sub.get("execution_trace") or {}
            exec_doc_count[_max_doc_id_in_solver_prompt(ex.get("user_prompt", ""))] += 1
            mx = _max_cited_doc_id(ex.get("response", ""))
            cited_max[mx] += 1
            if mx > 10:
                cited_gt_10 += 1

            if sub.get("retry_trace") is not None:
                retries += 1

            r2 = sub.get("inspection_2_trace") or {}
            stage = (r2.get("error_stage") or "none").strip().lower()
            ref2_stage[stage] += 1
            if r2.get("has_error"):
                ref2_reason_bucket[_bucket_ref2_explanation(r2.get("explanation", ""))] += 1

    print("\n=== Trace-level ===")
    print(f"questions={len(traces)}  subquestions={subqs}")
    print(f"reasoning_inspector stage distribution: {dict(ref2_stage)}")
    print(f"retries={retries}")
    print(f"solver docs >10: {sum(v for k,v in exec_doc_count.items() if k>10)}/{subqs}")
    print(f"solver max cited doc-id >10: {cited_gt_10}/{subqs}")
    print(f"reasoning_inspector error buckets: {dict(ref2_reason_bucket)}")

    print("\nTop solver doc counts:")
    for k, v in exec_doc_count.most_common(10):
        print(f"  docs={k}: {v}")

    print("\nTop solver max-cited doc-id:")
    for k, v in cited_max.most_common(10):
        print(f"  max_cited={k}: {v}")


if __name__ == "__main__":
    main()
