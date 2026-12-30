#!/usr/bin/env python3
"""Collect context and reasoning decisions for labeled questions.

Each trace includes the initial and selected answers on the final hop.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Set

from tqdm import tqdm

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src import qa_scoring  # noqa: E402
from src.pipeline.test_inspection_v35_vllm import (
    VLLMInspectionTesterV23,
    replace_answer_placeholders,
    uses_rejected_answer,
    detect_execution_guard,
    compare_answers,
    looks_like_missing_evidence,
    _doc_key,
    select_newest_docs,
    select_earliest_docs,
)
from src.retriever import load_retriever_or_client
from src.retriever.retriever import ThreeStageRetriever
from src.utils import DATA_DIR, load_config

if TYPE_CHECKING:
    from src.prism.memory_cache import MemoryCache

# Preserve existing imports of the scoring helpers.
exact_match_score = qa_scoring.exact_match_score
f1_score = qa_scoring.f1_score


# ==========================================
# Data Collector
# ==========================================


class InspectorDataCollector:
    """Real-time collector for Inspector training data with incremental save."""

    def __init__(self, output_dir: Path, max_chars_per_doc: int = 900):
        self.output_dir = output_dir
        self.max_chars_per_doc = max_chars_per_doc
        self.context_inspector_path = output_dir / "context_inspector_raw.jsonl"
        self.reasoning_inspector_path = output_dir / "reasoning_inspector_raw.jsonl"
        self.traces_path = output_dir / "full_traces.jsonl"
        self.context_inspector_file = None
        self.reasoning_inspector_file = None
        self.traces_file = None
        self.saved_ids: Dict[str, Set[str]] = {"context_inspector": set(), "reasoning_inspector": set(), "traces": set()}
        self.counts = {"context_inspector": 0, "reasoning_inspector": 0, "traces": 0}

    def open(self):
        """Open files and load existing IDs for resume support."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing_ids()
        self.context_inspector_file = open(self.context_inspector_path, "a", encoding="utf-8")
        self.reasoning_inspector_file = open(self.reasoning_inspector_path, "a", encoding="utf-8")
        self.traces_file = open(self.traces_path, "a", encoding="utf-8")

    def _load_existing_ids(self):
        """Load existing sample IDs to support resume."""
        for ref_type, path in [
            ("context_inspector", self.context_inspector_path),
            ("reasoning_inspector", self.reasoning_inspector_path),
            ("traces", self.traces_path),
        ]:
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        try:
                            data = json.loads(line)
                            self.saved_ids[ref_type].add(data["id"])
                            self.counts[ref_type] += 1
                        except (json.JSONDecodeError, KeyError):
                            pass
        if any(self.counts.values()):
            print(f"[Resume] Found existing data: Context_ref={self.counts['context_inspector']}, Reasoning_ref={self.counts['reasoning_inspector']}, Traces={self.counts['traces']}")

    def save_context_inspector(self, sample: Dict):
        """Save a Context_ref (Plan/Retrieval Inspection) sample."""
        if sample["id"] not in self.saved_ids["context_inspector"]:
            self.context_inspector_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            self.context_inspector_file.flush()
            self.saved_ids["context_inspector"].add(sample["id"])
            self.counts["context_inspector"] += 1

    def save_reasoning_inspector(self, sample: Dict):
        """Save a Reasoning_ref (Execution Inspection) sample."""
        if sample["id"] not in self.saved_ids["reasoning_inspector"]:
            self.reasoning_inspector_file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            self.reasoning_inspector_file.flush()
            self.saved_ids["reasoning_inspector"].add(sample["id"])
            self.counts["reasoning_inspector"] += 1

    def save_trace(self, trace: Dict):
        """Save a full trace for one sample."""
        if trace["id"] not in self.saved_ids["traces"]:
            self.traces_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
            self.traces_file.flush()
            self.saved_ids["traces"].add(trace["id"])
            self.counts["traces"] += 1

    def close(self):
        """Close file handles."""
        if self.context_inspector_file:
            self.context_inspector_file.close()
        if self.reasoning_inspector_file:
            self.reasoning_inspector_file.close()
        if self.traces_file:
            self.traces_file.close()

    def get_stats(self) -> Dict[str, int]:
        return dict(self.counts)


# ==========================================
# Sample Constructors
# ==========================================


def _get_doc_text(doc: Dict) -> str:
    """Extract text from document with fallbacks."""
    return doc.get("contents") or doc.get("paragraph_text") or doc.get("text") or ""


def _serialize_doc(doc: Dict) -> Dict:
    """Serialize a document for storage, preserving all fields."""
    return {
        "doc_id": doc.get("doc_id"),
        "title": doc.get("title", ""),
        "text": _get_doc_text(doc),
        "dense_score": doc.get("dense_score"),
        "sparse_score": doc.get("sparse_score"),
        "hybrid_score": doc.get("hybrid_score"),
        "rerank_score": doc.get("rerank_score"),
    }


def construct_context_inspector_sample(
    sample_id: str,
    step_idx: int,
    iteration: int,
    original_question: str,
    subquestion: str,
    documents: List[Dict],
    previous_answers: List[str],
    inspection_result: Dict,
    ground_truths: List[str],
    reason: Optional[str] = None,
) -> Dict:
    """
    Construct a Context_ref (Plan/Retrieval Inspection) training sample.

    The messages field preserves the prompt and model response.
    The metadata.documents_full contains complete documents for post-processing.
    """
    return {
        "id": f"{sample_id}_context_inspector_step{step_idx}_iter{iteration}",
        "type": "plan_retrieval",
        "messages": [
            {"role": "system", "content": inspection_result["system_prompt"]},
            {"role": "user", "content": inspection_result["user_prompt"]},
            {"role": "assistant", "content": inspection_result["response"]},
        ],
        "metadata": {
            "trace_id": sample_id,
            "step_idx": step_idx,
            "iteration": iteration,
            "model_error_stage": inspection_result["error_stage"],
            "model_explanation": inspection_result["explanation"],
            "original_question": original_question,
            "subquestion": subquestion,
            "previous_answers": list(previous_answers),
            "ground_truths": list(ground_truths),
            "doc_count": len(documents),
            "documents_full": [_serialize_doc(d) for d in documents],
            "reason": reason,
            "source": "v35_pipeline",
        },
    }


def construct_reasoning_inspector_sample(
    sample_id: str,
    step_idx: int,
    original_question: str,
    subquestion: str,
    documents: List[Dict],
    solver_response: str,
    extracted_answer: str,
    inspection_result: Dict,
    ground_truths: List[str],
    is_retry: bool = False,
    is_posthoc: bool = False,
    is_guard: bool = False,
    posthoc_round: Optional[int] = None,
) -> Dict:
    """
    Construct a Reasoning_ref (Execution Inspection) training sample.

    The messages field preserves the prompt and model response.
    The metadata contains solver outputs and complete documents.
    """
    suffix = ""
    if is_retry:
        suffix = "_retry"
    elif is_posthoc:
        suffix = f"_posthoc{posthoc_round}" if posthoc_round else "_posthoc"
    elif is_guard:
        suffix = "_guard"

    return {
        "id": f"{sample_id}_reasoning_inspector_step{step_idx}{suffix}",
        "type": "execution",
        "messages": [
            {"role": "system", "content": inspection_result["system_prompt"]},
            {"role": "user", "content": inspection_result["user_prompt"]},
            {"role": "assistant", "content": inspection_result["response"]},
        ],
        "metadata": {
            "trace_id": sample_id,
            "step_idx": step_idx,
            "model_error_stage": inspection_result["error_stage"],
            "model_explanation": inspection_result["explanation"],
            "original_question": original_question,
            "subquestion": subquestion,
            "solver_response": solver_response,
            "extracted_answer": extracted_answer,
            "ground_truths": list(ground_truths),
            "doc_count": len(documents),
            "documents_full": [_serialize_doc(d) for d in documents],
            "is_retry": is_retry,
            "is_posthoc": is_posthoc,
            "is_guard": is_guard,
            "posthoc_round": posthoc_round,
            "source": "v35_pipeline",
        },
    }


# ==========================================
# Pipeline Runner
# ==========================================


def run_sample(
    tester: VLLMInspectionTesterV23,
    retriever: ThreeStageRetriever,
    sample: Dict,
    collector: InspectorDataCollector,
    *,
    top_k: int,
    stage1_k: int,
    stage2_k: int,
    use_sparse: bool,
    use_reranker: bool,
    nprobe: int,
    hybrid_alpha: float,
    max_retrieval_expansion: int,
    max_accumulated_docs: int,
    solver_max_docs: int,
    accumulate_recent_first: bool,
    posthoc_retrieval: bool,
    posthoc_max_expansion: int,
    memory_cache: Optional["MemoryCache"] = None,  # PRISMA Memory (None = disabled)
) -> Dict:
    """
    Collect all inspection decisions for one question.

    Returns a trace dict with comprehensive statistics.
    """
    question = sample["question"]
    ground_truths = qa_scoring.reference_answers(sample)
    sample_id = sample.get("id", question)

    trace = {
        "id": sample_id,
        "question": question,
        "ground_truths": ground_truths,
        "timestamp": datetime.now().isoformat(),
        "retrieval_config": {
            "top_k": top_k,
            "stage1_k": stage1_k,
            "stage2_k": stage2_k,
            "use_sparse": use_sparse,
            "use_reranker": use_reranker,
            "hybrid_alpha": hybrid_alpha,
            "dynamic_sparse": True,
            "nprobe": nprobe,
            "max_retrieval_expansion": max_retrieval_expansion,
            "max_accumulated_docs": max_accumulated_docs,
            "solver_max_docs": solver_max_docs,
            "accumulate_recent_first": accumulate_recent_first,
            "posthoc_retrieval": posthoc_retrieval,
            "posthoc_max_expansion": posthoc_max_expansion,
        },
        "plan_trace": None,
        "subquestion_traces": [],
        "stats": {
            "plan_retrieval_errors": 0,
            "subquestion_rewrites": 0,
            "retrieval_expansions": 0,
            "execution_errors": 0,
            "solver_retries": 0,
            "execution_guard_triggers": 0,
            "posthoc_retrieval_repairs": 0,
            "missing_evidence_accepts": 0,
            "cascade_blocked": 0,
            "cascade_rewrite_used": 0,
            "answer_kept_original": 0,
            "answer_switched_to_new": 0,
            "total_retrievals": 0,
            "sparse_reranking_used": 0,
            "context_inspector_saved": 0,
            "reasoning_inspector_saved": 0,
            "memory_hits": 0,  # PRISMA Memory cache hits
        },
        "original_answer": "",
        "original_em_score": 0.0,
        "original_f1_score": 0.0,
        "final_answer": "",
        "em_score": 0.0,
        "f1_score": 0.0,
    }

    def do_retrieve(q: str) -> List[Dict]:
        docs = retriever.retrieve(
            q,
            top_k=top_k,
            nprobe=nprobe,
            stage1_k=stage1_k,
            stage2_k=stage2_k,
            hybrid_alpha=hybrid_alpha,
            use_sparse=use_sparse,
            use_reranker=use_reranker,
            dynamic_sparse=True,
        )
        trace["stats"]["total_retrievals"] += 1
        trace["stats"]["sparse_reranking_used"] += 1
        return docs

    try:
        # The collector shares one cache across this run.
        # This enables cross-question knowledge reuse

        # Plan
        plan_result = tester.plan(question)
        trace["plan_trace"] = plan_result
        subquestions = plan_result.get("subquestions") or []

        if not subquestions:
            trace["final_answer"] = ""
            qa_scoring.score_trace(trace)
            collector.save_trace(trace)
            return trace

        answers: List[str] = []

        for step_idx, subq in enumerate(subquestions):
            original_subq = subq
            subq_trace = {
                "step": step_idx + 1,
                "original_subquestion": original_subq,
                "subquestion_filled": None,
                "current_subquestion": None,
                "cascade_guard": {"triggered": False, "reason": None, "action": None},
                "cascade_rewrite_trace": None,
                "retrieval_traces": [],
                "inspection_1_traces": [],
                "subquestion_rewrite_trace": None,
                "query_rewrite_traces": [],
                "execution_trace": None,
                "inspection_2_trace": None,
                "execution_guard": None,
                "posthoc_retrieval_trace": None,
                "retry_trace": None,
                "answer_selection": {
                    "original_answer": None,
                    "retry_answer": None,
                    "final_answer": None,
                    "choice": None,
                    "choice_reason": None,
                },
            }

            # Cascade guard check
            if uses_rejected_answer(original_subq, answers):
                subq_trace["cascade_guard"]["triggered"] = True
                subq_trace["cascade_guard"]["reason"] = "rejected_placeholder"
                rw = tester.rewrite_subquestion(
                    question,
                    original_subq,
                    "A previous answer was not found in the documents. Rewrite the subquestion to avoid using that answer if possible.",
                    answers,
                )
                subq_trace["cascade_rewrite_trace"] = rw
                if rw["rewritten"] and not uses_rejected_answer(rw["rewritten"], answers):
                    subq = rw["rewritten"]
                    subq_trace["cascade_guard"]["action"] = "rewrite_used"
                    trace["stats"]["cascade_rewrite_used"] += 1
                else:
                    subq_trace["cascade_guard"]["action"] = "blocked"
                    trace["stats"]["cascade_blocked"] += 1
                    final_answer = "Not found in the documents"
                    subq_trace["answer_selection"]["final_answer"] = final_answer
                    subq_trace["answer_selection"]["choice"] = "cascade_blocked"
                    subq_trace["answer_selection"]["choice_reason"] = "rejected_placeholder"
                    answers.append(final_answer)
                    trace["subquestion_traces"].append(subq_trace)
                    break

            current_subq = replace_answer_placeholders(subq, answers)
            subq_trace["subquestion_filled"] = current_subq
            subq_trace["current_subquestion"] = current_subq

            # PRISMA Memory Check - semantic cache lookup (only if enabled)
            if memory_cache is not None:
                memory_hit = memory_cache.lookup(current_subq)
                if memory_hit:
                    # Cache hit - skip R-I-S-I pipeline
                    subq_trace["memory_hit"] = {
                        "matched_question": memory_hit["matched_question"],
                        "similarity": memory_hit["similarity"],
                        "cached_answer": memory_hit["answer"],
                        "original_step": memory_hit["original_step"],
                    }
                    subq_trace["answer_selection"] = {
                        "original_answer": memory_hit["answer"],  # Same as final (no ReasoningInspector)
                        "retry_answer": None,
                        "final_answer": memory_hit["answer"],
                        "choice": "memory_cache",
                        "choice_reason": f"semantic_match_{memory_hit['similarity']:.3f}",
                    }
                    answers.append(memory_hit["answer"])
                    trace["stats"]["memory_hits"] += 1
                    trace["subquestion_traces"].append(subq_trace)
                    continue  # Skip retrieval, inspection, execution

            # Initial retrieval
            docs = do_retrieve(current_subq)
            subq_trace["retrieval_traces"].append({"iteration": 1, "query": current_subq, "documents": docs})
            retrieval_batches = [docs]

            # ContextInspector: Plan/Retrieval Inspection
            iteration = 1
            pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, step_idx, answers)
            subq_trace["inspection_1_traces"].append(pr_ref)

            # Save ContextInspector sample
            context_inspector_sample = construct_context_inspector_sample(
                sample_id=sample_id,
                step_idx=step_idx,
                iteration=iteration,
                original_question=question,
                subquestion=current_subq,
                documents=docs,
                previous_answers=answers,
                inspection_result=pr_ref,
                ground_truths=ground_truths,
            )
            collector.save_context_inspector(context_inspector_sample)
            trace["stats"]["context_inspector_saved"] += 1

            # Handle subquestion error
            if pr_ref["has_error"] and pr_ref["error_stage"] == "subquestion":
                trace["stats"]["plan_retrieval_errors"] += 1
                trace["stats"]["subquestion_rewrites"] += 1
                rw = tester.rewrite_subquestion(question, current_subq, pr_ref["explanation"], answers)
                subq_trace["subquestion_rewrite_trace"] = rw
                if rw["rewritten"] != current_subq:
                    current_subq = rw["rewritten"]
                    subq_trace["current_subquestion"] = current_subq
                    docs = do_retrieve(current_subq)
                    subq_trace["retrieval_traces"].append({
                        "iteration": 2,
                        "query": current_subq,
                        "reason": "after_subquestion_rewrite",
                        "documents": docs,
                    })
                    retrieval_batches = [docs]
                    iteration += 1
                    pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, step_idx, answers)
                    subq_trace["inspection_1_traces"].append({**pr_ref, "reason": "after_subquestion_rewrite"})

                    # Save ContextInspector after subquestion rewrite
                    context_inspector_sample = construct_context_inspector_sample(
                        sample_id=sample_id,
                        step_idx=step_idx,
                        iteration=iteration,
                        original_question=question,
                        subquestion=current_subq,
                        documents=docs,
                        previous_answers=answers,
                        inspection_result=pr_ref,
                        ground_truths=ground_truths,
                        reason="after_subquestion_rewrite",
                    )
                    collector.save_context_inspector(context_inspector_sample)
                    trace["stats"]["context_inspector_saved"] += 1

            # Handle retrieval error with cumulative expansion
            retrieval_exhausted = False
            if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                trace["stats"]["plan_retrieval_errors"] += 1
                accumulated_docs = list(docs)
                seen = {_doc_key(d) for d in accumulated_docs}
                retrieval_iteration = 1

                while retrieval_iteration < max_retrieval_expansion:
                    trace["stats"]["retrieval_expansions"] += 1
                    retrieval_iteration += 1
                    iteration += 1

                    rwq = tester.rewrite_retrieval_query(question, current_subq, pr_ref["explanation"])
                    subq_trace["query_rewrite_traces"].append(rwq)
                    q2 = rwq["rewritten"]
                    new_docs = do_retrieve(q2)

                    # Merge unique docs
                    unique_new = []
                    for d in new_docs:
                        k = _doc_key(d)
                        if k not in seen:
                            seen.add(k)
                            unique_new.append(d)

                    retrieval_batches.append(new_docs)
                    accumulated_docs = (
                        (unique_new + accumulated_docs) if accumulate_recent_first else (accumulated_docs + unique_new)
                    )
                    if max_accumulated_docs and len(accumulated_docs) > max_accumulated_docs:
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]

                    docs = accumulated_docs
                    subq_trace["retrieval_traces"].append({
                        "iteration": iteration,
                        "query": q2,
                        "reason": f"cumulative_retrieval_round_{retrieval_iteration}",
                        "documents": new_docs,
                        "total_accumulated_docs": len(accumulated_docs),
                    })

                    pr_ref = tester.reflect_plan_retrieval(question, current_subq, docs, step_idx, answers)
                    subq_trace["inspection_1_traces"].append(pr_ref)

                    # Save ContextInspector for this retrieval iteration
                    context_inspector_sample = construct_context_inspector_sample(
                        sample_id=sample_id,
                        step_idx=step_idx,
                        iteration=iteration,
                        original_question=question,
                        subquestion=current_subq,
                        documents=docs,
                        previous_answers=answers,
                        inspection_result=pr_ref,
                        ground_truths=ground_truths,
                        reason=f"cumulative_retrieval_round_{retrieval_iteration}",
                    )
                    collector.save_context_inspector(context_inspector_sample)
                    trace["stats"]["context_inspector_saved"] += 1

                    if not pr_ref["has_error"] or pr_ref["error_stage"] != "retrieval":
                        break

                if pr_ref.get("has_error") and pr_ref.get("error_stage") == "retrieval":
                    retrieval_exhausted = True

            # Select docs for execution
            if retrieval_exhausted:
                docs = select_earliest_docs(retrieval_batches, solver_max_docs)
                selection = {"strategy": "earliest", "reason": "retrieval_still_error_after_max"}
            else:
                docs = select_newest_docs(retrieval_batches, solver_max_docs)
                selection = {"strategy": "newest", "reason": "retrieval_ok"}
            subq_trace["doc_selection"] = {
                **selection,
                "max_docs": solver_max_docs,
                "total_batches": len(retrieval_batches),
                "final_doc_count": len(docs),
            }

            # Execute
            exec_res = tester.execute(current_subq, docs)
            subq_trace["execution_trace"] = exec_res
            original_answer = exec_res["answer"]
            subq_trace["answer_selection"]["original_answer"] = original_answer

            # ReasoningInspector: Execution Inspection
            ex_ref = tester.reflect_execution(question, current_subq, docs, exec_res["response"], original_answer)
            subq_trace["inspection_2_trace"] = ex_ref

            # Save ReasoningInspector sample
            reasoning_inspector_sample = construct_reasoning_inspector_sample(
                sample_id=sample_id,
                step_idx=step_idx,
                original_question=question,
                subquestion=current_subq,
                documents=docs,
                solver_response=exec_res["response"],
                extracted_answer=original_answer,
                inspection_result=ex_ref,
                ground_truths=ground_truths,
            )
            collector.save_reasoning_inspector(reasoning_inspector_sample)
            trace["stats"]["reasoning_inspector_saved"] += 1

            missing_evidence = (
                ex_ref["has_error"]
                and ex_ref["error_stage"] == "reasoning"
                and looks_like_missing_evidence(ex_ref.get("explanation", ""))
            )
            docs_empty = not docs

            # Optional posthoc retrieval repair
            if (
                posthoc_retrieval
                and not docs_empty
                and ex_ref["has_error"]
                and ex_ref["error_stage"] == "reasoning"
                and posthoc_max_expansion > 0
            ):
                repair_rounds = 0
                accumulated_docs = list(docs)
                seen = {_doc_key(d) for d in accumulated_docs}
                posthoc_batches = [docs]
                attempts = []

                while repair_rounds < posthoc_max_expansion:
                    repair_rounds += 1
                    trace["stats"]["posthoc_retrieval_repairs"] += 1

                    rwq = tester.rewrite_retrieval_query(question, current_subq, ex_ref.get("explanation", ""))
                    q2 = rwq["rewritten"]
                    new_docs = do_retrieve(q2)

                    unique_new = []
                    for d in new_docs:
                        k = _doc_key(d)
                        if k not in seen:
                            seen.add(k)
                            unique_new.append(d)

                    posthoc_batches.append(unique_new)
                    accumulated_docs = (
                        (unique_new + accumulated_docs) if accumulate_recent_first else (accumulated_docs + unique_new)
                    )
                    if max_accumulated_docs and len(accumulated_docs) > max_accumulated_docs:
                        accumulated_docs = accumulated_docs[:max_accumulated_docs]

                    docs_for_exec = select_newest_docs(posthoc_batches, solver_max_docs)

                    repaired_exec = tester.execute(current_subq, docs_for_exec)
                    repaired_ans = repaired_exec["answer"]
                    repaired_ref = tester.reflect_execution(
                        question, current_subq, docs_for_exec, repaired_exec["response"], repaired_ans
                    )

                    attempts.append({
                        "round": repair_rounds,
                        "query": q2,
                        "rewriter": rwq,
                        "new_docs": unique_new,
                        "docs_used": len(docs_for_exec),
                        "execution_trace": repaired_exec,
                        "inspection_2_trace": repaired_ref,
                    })

                    # Save ReasoningInspector posthoc sample
                    reasoning_inspector_posthoc = construct_reasoning_inspector_sample(
                        sample_id=sample_id,
                        step_idx=step_idx,
                        original_question=question,
                        subquestion=current_subq,
                        documents=docs_for_exec,
                        solver_response=repaired_exec["response"],
                        extracted_answer=repaired_ans,
                        inspection_result=repaired_ref,
                        ground_truths=ground_truths,
                        is_posthoc=True,
                        posthoc_round=repair_rounds,
                    )
                    collector.save_reasoning_inspector(reasoning_inspector_posthoc)
                    trace["stats"]["reasoning_inspector_saved"] += 1

                    exec_res = repaired_exec
                    original_answer = repaired_ans
                    ex_ref = repaired_ref
                    missing_evidence = (
                        ex_ref["has_error"]
                        and ex_ref["error_stage"] == "reasoning"
                        and looks_like_missing_evidence(ex_ref.get("explanation", ""))
                    )
                    if not missing_evidence:
                        break

                docs = docs_for_exec
                docs_empty = not docs
                subq_trace["posthoc_retrieval_trace"] = {
                    "rounds": repair_rounds,
                    "attempts": attempts,
                    "docs_after_repair": len(docs),
                }

            # Execution guard check
            if not ex_ref["has_error"]:
                guard = detect_execution_guard(current_subq, original_answer, docs)
                if guard:
                    subq_trace["execution_guard"] = guard
                    trace["stats"]["execution_guard_triggers"] += 1
                    ex_ref = {
                        "system_prompt": ex_ref.get("system_prompt", ""),
                        "user_prompt": ex_ref.get("user_prompt", ""),
                        "response": f"<error_stage>{guard['error_stage']}</error_stage>\n<explanation>{guard['explanation']}</explanation>",
                        "error_stage": guard["error_stage"],
                        "explanation": guard["explanation"],
                        "has_error": True,
                        "guard_reason": guard["reason"],
                    }

            # Handle execution error with retry
            final_answer = original_answer
            choice = "original"
            choice_reason = "no_error_detected"

            if ex_ref["has_error"]:
                trace["stats"]["execution_errors"] += 1
                trace["stats"]["solver_retries"] += 1

                retry_res = tester.execute_with_error_feedback(
                    current_subq, docs, ex_ref["error_stage"], ex_ref["explanation"], exec_res["response"]
                )
                subq_trace["retry_trace"] = retry_res
                new_answer = retry_res["answer"]
                subq_trace["answer_selection"]["retry_answer"] = new_answer

                # Reflect on retry
                retry_ref = tester.reflect_execution(question, current_subq, docs, retry_res["response"], new_answer)

                # Save ReasoningInspector retry sample
                reasoning_inspector_retry = construct_reasoning_inspector_sample(
                    sample_id=sample_id,
                    step_idx=step_idx,
                    original_question=question,
                    subquestion=current_subq,
                    documents=docs,
                    solver_response=retry_res["response"],
                    extracted_answer=new_answer,
                    inspection_result=retry_ref,
                    ground_truths=ground_truths,
                    is_retry=True,
                )
                collector.save_reasoning_inspector(reasoning_inspector_retry)
                trace["stats"]["reasoning_inspector_saved"] += 1

                # Compare answers
                choice = compare_answers(
                    original_answer, new_answer, current_subq, docs, ex_ref["error_stage"], ex_ref["explanation"]
                )
                if choice == "B":
                    final_answer = new_answer
                    choice_reason = "retry_selected"
                    trace["stats"]["answer_switched_to_new"] += 1
                else:
                    final_answer = original_answer
                    choice_reason = "keep_original"
                    trace["stats"]["answer_kept_original"] += 1

            subq_trace["answer_selection"]["final_answer"] = final_answer
            subq_trace["answer_selection"]["choice"] = choice
            subq_trace["answer_selection"]["choice_reason"] = choice_reason

            answers.append(final_answer)

            # PRISMA Memory Store - cache this subquestion-answer pair (only if enabled)
            if memory_cache is not None:
                memory_cache.store(current_subq, final_answer, step_idx)

            trace["subquestion_traces"].append(subq_trace)

        # Compute before/after scores
        if trace["subquestion_traces"]:
            selection = trace["subquestion_traces"][-1]["answer_selection"]
            trace["original_answer"] = selection.get("original_answer") or ""
        trace["final_answer"] = answers[-1] if answers else ""
        qa_scoring.score_trace(trace)

        # Save full trace
        collector.save_trace(trace)
        return trace

    except Exception as e:
        import traceback

        trace["error"] = str(e)
        trace["traceback"] = traceback.format_exc()
        collector.save_trace(trace)
        return trace


# ==========================================
# Main
# ==========================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Inspector training traces")

    # Data paths
    parser.add_argument("--data-path", type=str, required=True, help="Labeled questions in JSONL format")
    parser.add_argument("--output-dir", type=str, default="data/output/inspector_data_v35")
    parser.add_argument("--num-samples", type=int, default=None, help="Limit samples (None = all)")

    # Retrieval config
    parser.add_argument("--retrieval-mode", type=str, default="3stage", choices=["3stage", "hybrid"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--stage1-k", type=int, default=100)
    parser.add_argument("--stage2-k", type=int, default=30)
    parser.add_argument("--nprobe", type=int, default=128)
    parser.add_argument("--hybrid-alpha", type=float, default=0.65)
    parser.add_argument("--max-retrieval-expansion", type=int, default=4)
    parser.add_argument("--max-accumulated-docs", type=int, default=20)
    parser.add_argument("--solver-max-docs", type=int, default=20)
    parser.add_argument("--accumulation-order", type=str, default="recent_first", choices=["recent_first", "append_end"])
    parser.add_argument("--no-posthoc-retrieval", action="store_true")
    parser.add_argument("--posthoc-max-expansion", type=int, default=3)

    # Inspection config
    parser.add_argument("--context-inspector-max-docs", type=int, default=20)
    parser.add_argument("--reasoning-inspector-max-docs", type=int, default=20)
    # Default 0 = no truncation, consistent with Solver (corpus avg ~631 chars)
    parser.add_argument("--ref-max-chars", type=int, default=0)

    # PRISMA Memory config (global semantic cache for subquestion-answer pairs)
    parser.add_argument("--enable-memory", action="store_true",
                        help="Enable PRISMA Memory module for semantic caching (default: disabled)")
    parser.add_argument("--memory-threshold", type=float, default=0.85,
                        help="Cosine similarity threshold for memory cache hits (default: 0.85)")
    parser.add_argument("--memory-cache-path", type=str, default="data/cache/memory_cache.pkl",
                        help="Path to save/load global memory cache (default: data/cache/memory_cache.pkl)")
    parser.add_argument("--encoder-url", type=str, default=None,
                        help="URL for encoder service (default: same as retriever-url when using server)")

    # Server URLs
    parser.add_argument("--planner-url", type=str, default="http://localhost:8001")
    parser.add_argument("--solver-url", type=str, default="http://localhost:8002")
    parser.add_argument("--inspection-url", type=str, default="http://localhost:8003")
    parser.add_argument("--use-retriever-server", action="store_true")
    parser.add_argument("--retriever-url", type=str, default="http://localhost:8010")

    # Model configuration (for tracking in results and optionally overriding model names)
    parser.add_argument("--planner-model", type=str, default=None, help="Planner model/checkpoint name")
    parser.add_argument("--solver-model", type=str, default=None, help="Solver model/checkpoint name")
    parser.add_argument("--inspector-model", type=str, default=None, help="Inspector model name")

    args = parser.parse_args()
    try:
        path = Path(project_root) / args.data_path
        samples = qa_scoring.load_labeled_samples(path, args.num_samples)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"[Data] Loaded {len(samples)} samples from {args.data_path}")

    # Setup tester
    tester = VLLMInspectionTesterV23(
        args.planner_url,
        args.solver_url,
        args.inspection_url,
        context_inspector_max_docs=args.context_inspector_max_docs,
        reasoning_inspector_max_docs=args.reasoning_inspector_max_docs,
        ref_max_chars=args.ref_max_chars,
        planner_model=args.planner_model,
        solver_model=args.solver_model,
        inspector_model=args.inspector_model,
    )

    # Check server health
    health = tester.check_health()
    if not all(health.values()):
        print(f"[Error] vLLM servers not healthy: {health}")
        print(f"Check {args.planner_url}, {args.solver_url} and {args.inspection_url}")
        raise SystemExit(1)
    print(f"[OK] All vLLM servers healthy: {health}")

    # Setup retrieval
    use_sparse = True
    if args.retrieval_mode == "3stage":
        use_reranker = True
        stage1_k = args.stage1_k
        stage2_k = args.stage2_k
    else:
        use_reranker = False
        stage1_k = args.stage1_k
        stage2_k = args.top_k

    accumulate_recent_first = args.accumulation_order == "recent_first"
    posthoc_retrieval = not args.no_posthoc_retrieval

    # Setup retriever
    if args.use_retriever_server:
        retriever = load_retriever_or_client(use_server=True, server_url=args.retriever_url)
        print(f"[Retriever] Using server at {args.retriever_url}")
    else:
        config = load_config("retriever/config")
        base_dir = Path(DATA_DIR) / config.get("dataset_name", "vector")
        index_path = str(base_dir / config.get("index_file", "faiss_index.bin"))
        metadata_path = str(base_dir / config.get("metadata_file", "passages_metadata.jsonl"))
        config_path = str(base_dir / config.get("config_file", "index_config.json"))
        sparse_path = str(base_dir / config.get("sparse_file", "sparse_weights.npz"))
        if not Path(sparse_path).exists():
            sparse_path = None
            print("[Retriever] Sparse matrix not found, using dynamic sparse")
        else:
            print(f"[Retriever] Found precomputed sparse matrix: {sparse_path}")

        retriever_device = str(config.get("device") or "cuda:0")
        if retriever_device == "cuda":
            retriever_device = "cuda:0"
        reranker_model = (
            config.get("reranker_model")
            or (config.get("retrieval_params", {}) or {}).get("reranker_model")
            or "BAAI/bge-reranker-v2-m3"
        )
        retriever = ThreeStageRetriever(
            index_path=index_path,
            metadata_path=metadata_path,
            config_path=config_path,
            sparse_path=sparse_path,
            encoder_model=config.get("encoder_model"),
            reranker_model=reranker_model,
            device=retriever_device,
        )
        print(f"[Retriever] ThreeStageRetriever loaded (encoder_type={retriever.encoder_type})")

    # Setup PRISMA Memory (global semantic cache) - only if enabled
    memory_cache = None
    memory_cache_path = None
    if args.enable_memory:
        from src.prism.memory_cache import MemoryCache

        memory_cache_path = os.path.join(project_root, args.memory_cache_path)

        # Determine encoder source
        if hasattr(retriever, 'encoder') and retriever.encoder is not None:
            # Local mode: reuse encoder from local retriever
            memory_cache = MemoryCache.from_file(
                path=memory_cache_path,
                encoder=retriever.encoder,
                similarity_threshold=args.memory_threshold,
            )
            encoder_info = "local encoder"
        else:
            # Server mode: use encoder_url (default to retriever server)
            encoder_url = args.encoder_url or args.retriever_url
            memory_cache = MemoryCache.from_file(
                path=memory_cache_path,
                encoder_url=encoder_url,
                similarity_threshold=args.memory_threshold,
            )
            encoder_info = f"encoder_url={encoder_url}"

        cache_size = len(memory_cache)
        if cache_size > 0:
            print(f"[Memory] Loaded {cache_size} cached entries from {args.memory_cache_path}")
        print(f"[Memory] PRISMA Memory enabled ({encoder_info}, threshold={args.memory_threshold})")

    # Setup output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = Path(project_root) / args.output_dir / timestamp
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"[Output] Saving to {out_dir}")

    # Setup collector
    collector = InspectorDataCollector(out_dir, max_chars_per_doc=args.ref_max_chars)
    collector.open()

    # Run pipeline
    traces: List[Dict] = []
    total_stats = {
        "plan_retrieval_errors": 0,
        "subquestion_rewrites": 0,
        "retrieval_expansions": 0,
        "execution_errors": 0,
        "solver_retries": 0,
        "execution_guard_triggers": 0,
        "posthoc_retrieval_repairs": 0,
        "missing_evidence_accepts": 0,
        "cascade_blocked": 0,
        "cascade_rewrite_used": 0,
        "answer_kept_original": 0,
        "answer_switched_to_new": 0,
        "total_retrievals": 0,
        "sparse_reranking_used": 0,
        "context_inspector_saved": 0,
        "reasoning_inspector_saved": 0,
        "memory_hits": 0,  # PRISMA Memory cache hits
    }
    success_count = 0
    error_count = 0

    try:
        for sample in tqdm(samples, desc="Collecting"):
            trace = run_sample(
                tester,
                retriever,
                sample,
                collector,
                top_k=args.top_k,
                stage1_k=stage1_k,
                stage2_k=stage2_k,
                use_sparse=use_sparse,
                use_reranker=use_reranker,
                nprobe=args.nprobe,
                hybrid_alpha=args.hybrid_alpha,
                max_retrieval_expansion=args.max_retrieval_expansion,
                max_accumulated_docs=args.max_accumulated_docs,
                solver_max_docs=args.solver_max_docs,
                accumulate_recent_first=accumulate_recent_first,
                posthoc_retrieval=posthoc_retrieval,
                posthoc_max_expansion=args.posthoc_max_expansion,
                memory_cache=memory_cache,  # PRISMA Memory (None if disabled)
            )
            traces.append(trace)

            # Aggregate stats
            for k in total_stats:
                total_stats[k] += trace.get("stats", {}).get(k, 0)

            if "error" not in trace:
                success_count += 1
            else:
                error_count += 1

    finally:
        collector.close()
        # Save PRISMA Memory cache for future runs
        if memory_cache is not None and memory_cache_path is not None:
            memory_cache.save(memory_cache_path)
            print(f"[Memory] Saved {len(memory_cache)} cached entries to {args.memory_cache_path}")

    qa_scoring.require_complete(traces, out_dir)
    # Compare the initial and selected answers on the final hop.
    em_before = [t["original_em_score"] for t in traces]
    f1_before = [t["original_f1_score"] for t in traces]
    em_after = [t["em_score"] for t in traces]
    f1_after = [t["f1_score"] for t in traces]

    improved = sum(1 for i in range(len(traces)) if em_after[i] > em_before[i])
    regressed = sum(1 for i in range(len(traces)) if em_after[i] < em_before[i])
    unchanged = len(traces) - improved - regressed

    # Save summary
    collector_stats = collector.get_stats()
    summary = {
        "config": {
            "data_path": args.data_path,
            "num_samples": len(samples),
            "models": tester.model_names(),
            "retrieval_mode": args.retrieval_mode,
            "top_k": args.top_k,
            "stage1_k": stage1_k,
            "stage2_k": stage2_k,
            "use_sparse": use_sparse,
            "use_reranker": use_reranker,
            "hybrid_alpha": args.hybrid_alpha,
            "nprobe": args.nprobe,
            "max_retrieval_expansion": args.max_retrieval_expansion,
            "max_accumulated_docs": args.max_accumulated_docs,
            "solver_max_docs": args.solver_max_docs,
            "accumulation_order": args.accumulation_order,
            "context_inspector_max_docs": args.context_inspector_max_docs,
            "reasoning_inspector_max_docs": args.reasoning_inspector_max_docs,
            "ref_max_chars": args.ref_max_chars,
            "posthoc_retrieval": posthoc_retrieval,
            "posthoc_max_expansion": args.posthoc_max_expansion,
            "planner_url": args.planner_url,
            "solver_url": args.solver_url,
            "inspection_url": args.inspection_url,
            "use_retriever_server": args.use_retriever_server,
            "retriever_url": args.retriever_url,
            "enable_memory": args.enable_memory,
            "memory_threshold": args.memory_threshold if args.enable_memory else None,
            "memory_cache_path": args.memory_cache_path if args.enable_memory else None,
        },
        "collection_stats": {
            "context_inspector_samples": collector_stats["context_inspector"],
            "reasoning_inspector_samples": collector_stats["reasoning_inspector"],
            "trace_samples": collector_stats["traces"],
            "success_count": success_count,
            "error_count": error_count,
        },
        "metrics": {
            "initial_final_hop": {
                "em": sum(em_before) / len(em_before) if em_before else 0.0,
                "f1": sum(f1_before) / len(f1_before) if f1_before else 0.0,
            },
            "after_inspection": {
                "em": sum(em_after) / len(em_after) if em_after else 0.0,
                "f1": sum(f1_after) / len(f1_after) if f1_after else 0.0,
            },
            "final_hop_changes": {
                "improved": improved,
                "regressed": regressed,
                "unchanged": unchanged,
            },
        },
        "stats": total_stats,
        "timestamp": timestamp,
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Print results
    before = summary["metrics"]["initial_final_hop"]
    after = summary["metrics"]["after_inspection"]
    impact = summary["metrics"]["final_hop_changes"]
    em_delta = (after["em"] - before["em"]) * 100
    f1_delta = (after["f1"] - before["f1"]) * 100

    print(f"\n{'='*60}")
    print("Collection complete.")
    print(f"{'='*60}")
    print(f"ContextInspector samples: {collector_stats['context_inspector']}")
    print(f"ReasoningInspector samples: {collector_stats['reasoning_inspector']}")
    print(f"Full traces:  {collector_stats['traces']}")
    print(f"Success rate: {success_count}/{len(samples)} ({100*success_count/len(samples):.1f}%)")
    print(f"{'='*60}")
    print(f"Initial final hop answer:   EM={before['em']*100:.1f}%  F1={before['f1']*100:.2f}%")
    print(f"Selected final hop answer:  EM={after['em']*100:.1f}%  F1={after['f1']*100:.2f}%")
    print(f"{'='*60}")
    print(f"Delta:        EM={em_delta:+.1f}%  F1={f1_delta:+.2f}%")
    print(f"Impact:       {impact['improved']} improved, {impact['regressed']} regressed, {impact['unchanged']} unchanged")
    print(f"{'='*60}")
    print(f"Stats: {total_stats}")
    print(f"{'='*60}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
