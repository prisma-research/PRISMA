"""Run question-only PRISMA inference against local HTTP services."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Iterator

from src.pipeline import algorithm1, prisma_synthesis
from src.pipeline.memoize import DEFAULT_MEMORY_THRESHOLD, CrossQuestionMemory
from src.records import unique_keys
from src.retriever.client import RetrieverClient


OPTIONS = dict(
    top_k=10,
    stage1_k=100,
    stage2_k=30,
    use_sparse=True,
    use_reranker=True,
    nprobe=128,
    hybrid_alpha=0.65,
    max_retrieval_expansion=4,
    max_accumulated_docs=20,
    solver_max_docs=20,
    accumulate_recent_first=True,
    posthoc_retrieval=True,
    posthoc_max_expansion=4,
)
SERVICES = ("planner", "solver", "inspector", "retriever")


def endpoint(role: str) -> str:
    """Use a different localhost port for each role."""
    return f"http://127.0.0.1:{32701 + SERVICES.index(role)}"


class Pipeline:
    """One ordered run. Optional Memory is local to this instance."""

    def __init__(
        self,
        urls: dict[str, str],
        seed: int = 42,
        *,
        posthoc_max_expansion: int = OPTIONS["posthoc_max_expansion"],
        enable_memory: bool = False,
        memory_threshold: float = DEFAULT_MEMORY_THRESHOLD,
        final_review: bool = True,
    ):
        if posthoc_max_expansion not in (3, 4):
            raise ValueError("Choose 3 or 4 post-answer repairs")
        if not 0 <= memory_threshold <= 1:
            raise ValueError("Expected a cosine threshold in [0, 1]")
        self.options = dict(OPTIONS, posthoc_max_expansion=posthoc_max_expansion)
        self.seed = seed
        self.final_review = final_review
        self.tester = algorithm1.VLLMReflectionTesterV23(
            urls["planner"],
            urls["solver"],
            urls["inspector"],
            context_inspector_max_docs=20,
            reasoning_inspector_max_docs=20,
            ref_max_chars=0,
        )
        self.tester.meter = self
        clients = (
            self.tester.planner_client,
            self.tester.executor_client,
            self.tester.reflection_client,
        )
        for role, client in zip(SERVICES[:3], clients, strict=True):
            if client.model_name != role:
                raise RuntimeError(
                    f"Expected --served-model-name {role} at {urls[role]}, "
                    f"received {client.model_name!r}. Check /v1/models."
                )
            client.seed_for = self._seed_for
        self.retriever = RetrieverClient(urls["retriever"].rstrip("/"))
        self.memory = (
            CrossQuestionMemory(urls["retriever"], memory_threshold)
            if enable_memory
            else None
        )

    def close(self) -> None:
        """Discard cached answers and release the HTTP sessions."""
        if self.memory is not None:
            self.memory.close()
        self.retriever.session.close()
        self.tester.planner_client.session.close()
        self.tester.executor_client.session.close()
        self.tester.reflection_client.session.close()

    def _seed_for(self, stage: str) -> int:
        """Derive request seeds independently of input ordering and worker count."""
        key = (self.step, stage)
        self.counts[key] += 1
        fields = [self.seed, self.uid, *key, self.counts[key]]
        raw = json.dumps(fields, separators=(",", ":")).encode()
        return int(hashlib.sha256(raw).hexdigest()[:8], 16) & 0x7FFFFFFF

    def predict(self, question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a nonempty question")
        memory = self.memory
        before = len(memory) if memory is not None else 0
        with memory.question() if memory is not None else nullcontext():
            result = self._predict(question)
            if memory is not None and memory.hits != result["memory_hits"]:
                raise RuntimeError("Inconsistent memory hit count")
        result.update(
            memory_threshold=memory.threshold if memory is not None else None,
            memory_lookups=memory.lookups if memory is not None else 0,
            memory_stores=len(memory) - before if memory is not None else 0,
        )
        return result

    def _predict(self, question: str) -> dict:
        self.step = 0
        self.uid = hashlib.sha256(question.encode()).hexdigest()
        self.counts = Counter()
        trace = algorithm1.run_with_full_trace_v23(
            self.tester,
            self.retriever,
            question,
            self.uid,
            memory_cache=self.memory,
            **self.options,
        )
        if "error" in trace:
            raise RuntimeError(trace["error"])
        hops = trace["subquestion_traces"]
        if self.final_review:
            review = prisma_synthesis.recover(
                question, hops, self.tester.executor_client.generate
            )
        else:
            initial = (
                (hops[-1]["answer_selection"].get("final_answer") or "") if hops else ""
            )
            review = {
                "initial": initial,
                "answer": initial,
                "flags": prisma_synthesis.risk(hops, question),
                "called": False,
            }
        if trace["final_answer"] != review["initial"]:
            raise RuntimeError("Inconsistent final hop")
        return {
            "question": question,
            "answer": review["answer"],
            "initial": review["initial"],
            "reviewed": review["called"],
            "flags": review["flags"],
            "steps": len(hops),
            "model_calls": self.counts.total(),
            "retrievals": trace["stats"]["total_retrievals"],
            "memory_hits": trace["stats"]["memory_hits"],
        }


def read_questions(path: Path) -> Iterator[str]:
    """Read only question text. Labels and evaluation metadata are rejected."""
    seen = set()
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            row = json.loads(line, object_pairs_hook=unique_keys)
            if (
                not isinstance(row, dict)
                or set(row) != {"question"}
                or not isinstance(row["question"], str)
                or not row["question"].strip()
            ):
                raise ValueError(f"{path} line {i} needs exactly one question string")
            if row["question"] in seen:
                raise ValueError(f"{path} line {i} contains a duplicate question")
            seen.add(row["question"])
            yield row["question"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question", help="One English question")
    group.add_argument("--input", type=Path, help="Question-only JSONL")
    parser.add_argument("--output", type=Path, help="New JSONL file (default stdout)")
    parser.add_argument("--seed", type=int, default=42)
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument(
        "--enable-memory",
        action="store_true",
        help="Reuse hop answers from earlier questions in this run",
    )
    memory.add_argument(
        "--no-memory",
        dest="enable_memory",
        action="store_false",
        help="Disable Memory (default)",
    )
    parser.set_defaults(enable_memory=False)
    parser.add_argument(
        "--memory-threshold",
        type=float,
        help=(
            "Minimum cosine similarity with --enable-memory "
            f"(default {DEFAULT_MEMORY_THRESHOLD})"
        ),
    )
    review_group = parser.add_mutually_exclusive_group()
    review_group.add_argument(
        "--final-review",
        dest="final_review",
        action="store_true",
        help="Enable selective final-answer review after the last hop (default)",
    )
    review_group.add_argument(
        "--no-final-review",
        dest="final_review",
        action="store_false",
        help="Return the last hop answer directly without final-answer review",
    )
    parser.set_defaults(final_review=True)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="Record elapsed_s per question and print the run summary to stderr",
    )
    parser.add_argument(
        "--posthoc-max-expansion",
        type=int,
        choices=(3, 4),
        default=OPTIONS["posthoc_max_expansion"],
        help="Post-answer repair limit per hop (default 4)",
    )
    for role in SERVICES:
        parser.add_argument(f"--{role}", default=endpoint(role))
    args = parser.parse_args()
    if args.memory_threshold is not None:
        if not args.enable_memory:
            parser.error("--memory-threshold requires --enable-memory")
        if not 0 <= args.memory_threshold <= 1:
            parser.error("--memory-threshold must be in [0, 1]")
    else:
        args.memory_threshold = DEFAULT_MEMORY_THRESHOLD
    questions = list(read_questions(args.input)) if args.input else [args.question]
    if not questions or not all(q.strip() for q in questions):
        parser.error("Provide at least one nonempty question")
    urls = {role: getattr(args, role) for role in SERVICES}
    pipeline = Pipeline(
        urls,
        args.seed,
        posthoc_max_expansion=args.posthoc_max_expansion,
        enable_memory=args.enable_memory,
        memory_threshold=args.memory_threshold,
        final_review=args.final_review,
    )
    with ExitStack() as stack:
        stack.callback(pipeline.close)
        out = sys.stdout
        if args.output:
            out = stack.enter_context(args.output.open("x", encoding="utf-8"))
        totals = Counter()
        for q in questions:
            if args.measure:
                start = time.perf_counter()
            prediction = pipeline.predict(q)
            if args.measure:
                prediction["elapsed_s"] = time.perf_counter() - start
                for key in (
                    "elapsed_s",
                    "memory_hits",
                    "memory_lookups",
                    "memory_stores",
                    "retrievals",
                    "model_calls",
                ):
                    totals[key] += prediction[key]
            print(json.dumps(prediction, ensure_ascii=False), file=out, flush=True)
    if args.measure:
        lookups = totals["memory_lookups"]
        summary = dict(
            totals,
            questions=len(questions),
            mean_elapsed_s=totals["elapsed_s"] / len(questions),
            memory_threshold=args.memory_threshold if args.enable_memory else None,
            memory_hit_rate=totals["memory_hits"] / lookups if lookups else None,
        )
        print(json.dumps(summary, allow_nan=False), file=sys.stderr)


if __name__ == "__main__":
    main()
