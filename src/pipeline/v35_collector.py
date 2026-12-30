"""Collect each retrieval, inspection and answer selection."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, List, Optional, TextIO

from src.pipeline.algorithm1 import (
    MemoryCache,
    VLLMReflectionTesterV23,
    _answer_quality_score_for_extraction,
    _doc_key,
    answer_supported,
    answer_supported_with_binding,
    detect_execution_guard,
    is_rejection,
    is_specific_entity,
    looks_like_missing_evidence,
    REJECTION_KEYWORDS,
    select_earliest_docs,
    select_newest_docs,
)
from src.reflector.prompts.execution_reflection_v23 import (
    ExecutionReflectionV23Prompt,
    _doc_text,
)
from src.retriever.client import RetrieverClient
from src.trace_dependencies import has_failed_bridge, replace_answer_placeholders


def uses_rejected_answer(text: str, answers: List[str]) -> bool:
    return has_failed_bridge(text, answers, REJECTION_KEYWORDS)


class ReflectorDataCollector:
    """Record questions, model exchanges, passages and run metadata."""

    def __init__(self, context: TextIO, reasoning: TextIO, traces: TextIO):
        self.context = context
        self.reasoning = reasoning
        self.traces = traces

    def save_context_inspector(self, sample: dict) -> None:
        print(json.dumps(sample, ensure_ascii=False), file=self.context)

    def save_reasoning_inspector(self, sample: dict) -> None:
        print(json.dumps(sample, ensure_ascii=False), file=self.reasoning)

    def save_trace(self, trace: dict) -> None:
        print(json.dumps(trace, ensure_ascii=False), file=self.traces, flush=True)


class V35ExecutionPrompt(ExecutionReflectionV23Prompt):
    """Use the two original question labels in the Inspector request."""

    def get_user_prompt(self, **kwargs) -> str:
        original_question: str = kwargs["original_question"]
        subquestion: str = kwargs["subquestion"]
        documents: List[Dict] = kwargs.get("documents", []) or []
        executor_response: str = kwargs.get("executor_response", "") or ""
        extracted_answer: str = kwargs.get("extracted_answer", "") or ""

        # Documents (keep numbering consistent with executor: [1], [2], ...)
        doc_texts = []
        docs_to_show = (
            documents if self.max_docs is None else documents[: self.max_docs]
        )
        for i, doc in enumerate(docs_to_show, 1):
            title = (doc.get("title") or "").strip()
            text = _doc_text(doc).strip()
            if self.max_chars_per_doc and len(text) > self.max_chars_per_doc:
                text = text[: self.max_chars_per_doc]
            if title:
                doc_texts.append(f"[{i}] {title}: {text}")
            else:
                doc_texts.append(f"[{i}] {text}")
        docs_str = "\n".join(doc_texts) if doc_texts else "(No documents)"

        return f"""Original Question: {original_question}

Subquestion: {subquestion}

Retrieved Documents:
{docs_str}

Executor's Response:
{executor_response}

Extracted Answer: {extracted_answer}

Evaluate the reasoning and answer quality."""


def compare_answers(
    original: str,
    new: str,
    question: str,
    documents: List[Dict],
    error_type: str,
    error_explanation: str,
) -> str:
    """
    Conservative selection:
    - Only replace a rejection with a supported non-rejection.
    - Never replace a specific supported answer with a rejection.
    - Prefer the answer that is explicitly supported by docs when only one is.
    - Prefer answers supported WITH the correct entity binding.
    - For extraction errors, prefer the more minimal / cleaner answer.
    - For reasoning errors, prefer a supported non-rejection when available.
    """
    orig_is_rejection = is_rejection(original)
    new_is_rejection = is_rejection(new)
    orig_is_specific = is_specific_entity(original)

    orig_bound = answer_supported_with_binding(original, question, documents)
    new_bound = answer_supported_with_binding(new, question, documents)

    orig_sup = answer_supported(original, documents)
    new_sup = answer_supported(new, documents)

    if orig_is_rejection:
        if new_is_rejection:
            return "A"
        return "B" if new_sup else "A"

    if new_is_rejection:
        if orig_sup or orig_is_specific:
            return "A"
        if looks_like_missing_evidence(error_explanation) and not orig_sup:
            return "B"
        return "A"

    if orig_bound and not new_bound:
        return "A"
    if new_bound and not orig_bound:
        return "B"

    if orig_sup and not new_sup:
        return "A"
    if new_sup and not orig_sup:
        return "B"

    if error_type == "reasoning" and (new_bound or new_sup) and not new_is_rejection:
        return "B"

    if error_type == "extraction":
        return (
            "B"
            if _answer_quality_score_for_extraction(new)
            > _answer_quality_score_for_extraction(original)
            else "A"
        )

    if looks_like_missing_evidence(error_explanation) and not new_sup and orig_sup:
        return "A"

    # Default: be conservative for reasoning errors (do no harm)
    return "A"


def _get_doc_text(doc: Dict) -> str:
    """Extract text from document with fallbacks."""
    return doc.get("contents") or doc.get("paragraph_text") or doc.get("text") or ""


def _serialize_doc(doc: Dict) -> Dict:
    """Store the document ID, title, text and stage scores."""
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
    reflection_result: Dict,
    reason: Optional[str] = None,
) -> Dict:
    """
    Record a context inspection.

    The messages field preserves the prompt and model response.
    The metadata.documents_full contains complete documents for post-processing.
    """
    return {
        "id": f"{sample_id}_context_inspector_step{step_idx}_iter{iteration}",
        "type": "plan_retrieval",
        "messages": [
            {"role": "system", "content": reflection_result["system_prompt"]},
            {"role": "user", "content": reflection_result["user_prompt"]},
            {"role": "assistant", "content": reflection_result["response"]},
        ],
        "metadata": {
            "trace_id": sample_id,
            "step_idx": step_idx,
            "iteration": iteration,
            "model_error_stage": reflection_result["error_stage"],
            "model_explanation": reflection_result["explanation"],
            "original_question": original_question,
            "subquestion": subquestion,
            "previous_answers": list(previous_answers),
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
    reflection_result: Dict,
    is_retry: bool = False,
    is_posthoc: bool = False,
    is_guard: bool = False,
    posthoc_round: Optional[int] = None,
) -> Dict:
    """
    Record a reasoning inspection.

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
            {"role": "system", "content": reflection_result["system_prompt"]},
            {"role": "user", "content": reflection_result["user_prompt"]},
            {"role": "assistant", "content": reflection_result["response"]},
        ],
        "metadata": {
            "trace_id": sample_id,
            "step_idx": step_idx,
            "model_error_stage": reflection_result["error_stage"],
            "model_explanation": reflection_result["explanation"],
            "original_question": original_question,
            "subquestion": subquestion,
            "solver_response": solver_response,
            "extracted_answer": extracted_answer,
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
    tester: VLLMReflectionTesterV23,
    retriever: RetrieverClient,
    question: str,
    sample_id: str,
    collector: ReflectorDataCollector,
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
    Run the collector on one question and save all inspection calls.

    Returns a trace dict with comprehensive statistics.
    """
    trace = {
        "id": sample_id,
        "question": question,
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
        "final_answer": "",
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
            include_metadata=True,
        )
        trace["stats"]["total_retrievals"] += 1
        trace["stats"]["sparse_reranking_used"] += 1
        return docs

    # The collector shares one cache across this run.

    # Plan
    plan_result = tester.plan(question)
    trace["plan_trace"] = plan_result
    subquestions = plan_result.get("subquestions") or []

    if not subquestions:
        trace["final_answer"] = ""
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
            "reflection_1_traces": [],
            "subquestion_rewrite_trace": None,
            "query_rewrite_traces": [],
            "execution_trace": None,
            "reflection_2_trace": None,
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
                    "original_answer": memory_hit[
                        "answer"
                    ],  # Same as final (no ReasoningInspector)
                    "retry_answer": None,
                    "final_answer": memory_hit["answer"],
                    "choice": "memory_cache",
                    "choice_reason": f"semantic_match_{memory_hit['similarity']:.3f}",
                }
                answers.append(memory_hit["answer"])
                trace["stats"]["memory_hits"] += 1
                trace["subquestion_traces"].append(subq_trace)
                continue  # Skip retrieval, reflection, execution

        # Initial retrieval
        docs = do_retrieve(current_subq)
        subq_trace["retrieval_traces"].append(
            {"iteration": 1, "query": current_subq, "documents": docs}
        )
        retrieval_batches = [docs]

        # ContextInspector: Plan/Retrieval Inspection
        iteration = 1
        pr_ref = tester.reflect_plan_retrieval(
            question, current_subq, docs, step_idx, answers
        )
        subq_trace["reflection_1_traces"].append(pr_ref)

        # Save ContextInspector sample
        context_inspector_sample = construct_context_inspector_sample(
            sample_id=sample_id,
            step_idx=step_idx,
            iteration=iteration,
            original_question=question,
            subquestion=current_subq,
            documents=docs,
            previous_answers=answers,
            reflection_result=pr_ref,
        )
        collector.save_context_inspector(context_inspector_sample)
        trace["stats"]["context_inspector_saved"] += 1

        # Handle subquestion error
        if pr_ref["has_error"] and pr_ref["error_stage"] == "subquestion":
            trace["stats"]["plan_retrieval_errors"] += 1
            trace["stats"]["subquestion_rewrites"] += 1
            rw = tester.rewrite_subquestion(
                question, current_subq, pr_ref["explanation"], answers
            )
            subq_trace["subquestion_rewrite_trace"] = rw
            if rw["rewritten"] != current_subq:
                current_subq = rw["rewritten"]
                subq_trace["current_subquestion"] = current_subq
                docs = do_retrieve(current_subq)
                subq_trace["retrieval_traces"].append(
                    {
                        "iteration": 2,
                        "query": current_subq,
                        "reason": "after_subquestion_rewrite",
                        "documents": docs,
                    }
                )
                retrieval_batches = [docs]
                iteration += 1
                pr_ref = tester.reflect_plan_retrieval(
                    question, current_subq, docs, step_idx, answers
                )
                subq_trace["reflection_1_traces"].append(
                    {**pr_ref, "reason": "after_subquestion_rewrite"}
                )

                # Save ContextInspector after subquestion rewrite
                context_inspector_sample = construct_context_inspector_sample(
                    sample_id=sample_id,
                    step_idx=step_idx,
                    iteration=iteration,
                    original_question=question,
                    subquestion=current_subq,
                    documents=docs,
                    previous_answers=answers,
                    reflection_result=pr_ref,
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

                rwq = tester.rewrite_retrieval_query(
                    question, current_subq, pr_ref["explanation"]
                )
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
                    (unique_new + accumulated_docs)
                    if accumulate_recent_first
                    else (accumulated_docs + unique_new)
                )
                if (
                    max_accumulated_docs
                    and len(accumulated_docs) > max_accumulated_docs
                ):
                    accumulated_docs = accumulated_docs[:max_accumulated_docs]

                docs = accumulated_docs
                subq_trace["retrieval_traces"].append(
                    {
                        "iteration": iteration,
                        "query": q2,
                        "reason": f"cumulative_retrieval_round_{retrieval_iteration}",
                        "documents": new_docs,
                        "total_accumulated_docs": len(accumulated_docs),
                    }
                )

                pr_ref = tester.reflect_plan_retrieval(
                    question, current_subq, docs, step_idx, answers
                )
                subq_trace["reflection_1_traces"].append(pr_ref)

                # Save ContextInspector for this retrieval iteration
                context_inspector_sample = construct_context_inspector_sample(
                    sample_id=sample_id,
                    step_idx=step_idx,
                    iteration=iteration,
                    original_question=question,
                    subquestion=current_subq,
                    documents=docs,
                    previous_answers=answers,
                    reflection_result=pr_ref,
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
            selection = {
                "strategy": "earliest",
                "reason": "retrieval_still_error_after_max",
            }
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
        ex_ref = tester.reflect_execution(
            question, current_subq, docs, exec_res["response"], original_answer
        )
        subq_trace["reflection_2_trace"] = ex_ref

        # Save ReasoningInspector sample
        reasoning_inspector_sample = construct_reasoning_inspector_sample(
            sample_id=sample_id,
            step_idx=step_idx,
            original_question=question,
            subquestion=current_subq,
            documents=docs,
            solver_response=exec_res["response"],
            extracted_answer=original_answer,
            reflection_result=ex_ref,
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

                rwq = tester.rewrite_retrieval_query(
                    question, current_subq, ex_ref.get("explanation", "")
                )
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
                    (unique_new + accumulated_docs)
                    if accumulate_recent_first
                    else (accumulated_docs + unique_new)
                )
                if (
                    max_accumulated_docs
                    and len(accumulated_docs) > max_accumulated_docs
                ):
                    accumulated_docs = accumulated_docs[:max_accumulated_docs]

                docs_for_exec = select_newest_docs(posthoc_batches, solver_max_docs)

                repaired_exec = tester.execute(current_subq, docs_for_exec)
                repaired_ans = repaired_exec["answer"]
                repaired_ref = tester.reflect_execution(
                    question,
                    current_subq,
                    docs_for_exec,
                    repaired_exec["response"],
                    repaired_ans,
                )

                attempts.append(
                    {
                        "round": repair_rounds,
                        "query": q2,
                        "rewriter": rwq,
                        "new_docs": unique_new,
                        "docs_used": len(docs_for_exec),
                        "execution_trace": repaired_exec,
                        "reflection_2_trace": repaired_ref,
                    }
                )

                # Save ReasoningInspector posthoc sample
                reasoning_inspector_posthoc = construct_reasoning_inspector_sample(
                    sample_id=sample_id,
                    step_idx=step_idx,
                    original_question=question,
                    subquestion=current_subq,
                    documents=docs_for_exec,
                    solver_response=repaired_exec["response"],
                    extracted_answer=repaired_ans,
                    reflection_result=repaired_ref,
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
                current_subq,
                docs,
                ex_ref["error_stage"],
                ex_ref["explanation"],
                exec_res["response"],
            )
            subq_trace["retry_trace"] = retry_res
            new_answer = retry_res["answer"]
            subq_trace["answer_selection"]["retry_answer"] = new_answer

            # Reflect on retry
            retry_ref = tester.reflect_execution(
                question, current_subq, docs, retry_res["response"], new_answer
            )

            # Save ReasoningInspector retry sample
            reasoning_inspector_retry = construct_reasoning_inspector_sample(
                sample_id=sample_id,
                step_idx=step_idx,
                original_question=question,
                subquestion=current_subq,
                documents=docs,
                solver_response=retry_res["response"],
                extracted_answer=new_answer,
                reflection_result=retry_ref,
                is_retry=True,
            )
            collector.save_reasoning_inspector(reasoning_inspector_retry)
            trace["stats"]["reasoning_inspector_saved"] += 1

            # Compare answers
            choice = compare_answers(
                original_answer,
                new_answer,
                current_subq,
                docs,
                ex_ref["error_stage"],
                ex_ref["explanation"],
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

    # Save both answers for separate offline scoring
    if trace["subquestion_traces"]:
        last_st = trace["subquestion_traces"][-1]
        original_answer = last_st.get("answer_selection", {}).get("original_answer", "")
        trace["original_answer"] = original_answer
    else:
        trace["original_answer"] = ""

    trace["final_answer"] = answers[-1] if answers else ""

    # Save full trace
    collector.save_trace(trace)
    return trace
