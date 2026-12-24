"""Collect PRISMA retrieval and inspection traces from HTTP servers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from itertools import islice
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pipeline.algorithm1 import VLLMReflectionTesterV23
from src.pipeline.memoize import Memoize
from src.pipeline.v35_collector import (
    ReflectorDataCollector,
    V35ExecutionPrompt,
    run_sample,
)
from src.records import unique_keys
from src.retriever.client import RetrieverClient


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-path", required=True, type=Path)
    parser.add_argument(
        "--num-samples", type=int, help="First N questions in file order"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/output/reflector_data_v35")
    )
    parser.add_argument("--retrieval-mode", choices=["3stage"], default="3stage")
    # The distribution's server checks these values on every request.
    for flag, value in (
        ("stage1-k", 100),
        ("stage2-k", 30),
        ("top-k", 10),
        ("nprobe", 128),
    ):
        parser.add_argument("--" + flag, type=int, choices=[value], default=value)
    parser.add_argument("--hybrid-alpha", type=float, choices=[0.65], default=0.65)
    parser.add_argument("--max-retrieval-expansion", type=int, default=4)
    parser.add_argument("--posthoc-max-expansion", type=int, default=4)
    parser.add_argument("--max-accumulated-docs", type=int, default=20)
    parser.add_argument(
        "--solver-max-docs", "--executor-max-docs", type=int, default=20
    )
    parser.add_argument(
        "--context-inspector-max-docs",
        "--parse-inspector-max-docs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--reasoning-inspector-max-docs",
        "--proof-inspector-max-docs",
        type=int,
        default=20,
    )
    parser.add_argument("--ref-max-chars", type=int, default=0)
    parser.add_argument(
        "--enable-memory", action="store_true", help="Start an empty cache for this run"
    )
    parser.add_argument(
        "--memory-threshold",
        type=float,
        help="Cosine threshold, default 0.85 when enabled",
    )
    parser.add_argument("--use-retriever-server", action="store_true", required=True)
    parser.add_argument("--planner-url", default="http://127.0.0.1:32701")
    parser.add_argument("--executor-url", default="http://127.0.0.1:32702")
    parser.add_argument("--reflection-url", default="http://127.0.0.1:32703")
    parser.add_argument("--retriever-url", default="http://127.0.0.1:32704")
    args = parser.parse_args(argv)
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("--num-samples must be positive")
    if (
        min(
            args.max_retrieval_expansion,
            args.max_accumulated_docs,
            args.solver_max_docs,
            args.context_inspector_max_docs,
            args.reasoning_inspector_max_docs,
        )
        < 1
    ):
        parser.error("Retrieval and document limits must be positive")
    if min(args.posthoc_max_expansion, args.ref_max_chars) < 0:
        parser.error("Posthoc and character limits must be nonnegative")
    if args.memory_threshold is not None:
        if not args.enable_memory or not 0 <= args.memory_threshold <= 1:
            parser.error("A threshold requires --enable-memory and a value in [0, 1]")
    elif args.enable_memory:
        args.memory_threshold = 0.85
    return args


def read_questions(path: Path, limit: int | None) -> list[str]:
    """Project native MuSiQue records to question text before opening clients."""
    questions = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(islice(stream, limit), 1):
            row = json.loads(line, object_pairs_hook=unique_keys)
            question = row.get("question") if isinstance(row, dict) else None
            if (
                not isinstance(question, str)
                or not question.strip()
                or question in seen
            ):
                raise ValueError(f"Invalid or duplicate question at line {number}")
            questions.append(question)
            seen.add(question)
    if not questions or (limit is not None and len(questions) != limit):
        raise ValueError(
            f"Expected {limit or 'at least one'} questions, found {len(questions)}"
        )
    return questions


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    questions = read_questions(args.data_path, args.num_samples)
    tester = VLLMReflectionTesterV23(
        args.planner_url,
        args.executor_url,
        args.reflection_url,
        context_inspector_max_docs=args.context_inspector_max_docs,
        reasoning_inspector_max_docs=args.reasoning_inspector_max_docs,
        ref_max_chars=args.ref_max_chars,
    )
    tester.execution_reflection_prompt = V35ExecutionPrompt(
        max_docs=args.reasoning_inspector_max_docs, max_chars_per_doc=args.ref_max_chars
    )
    if not all(tester.check_health().values()):
        raise RuntimeError("Check the Planner, Solver and Inspector model servers")
    retriever = RetrieverClient(args.retriever_url.rstrip("/"))
    options = dict(
        top_k=args.top_k,
        stage1_k=args.stage1_k,
        stage2_k=args.stage2_k,
        use_sparse=True,
        use_reranker=True,
        hybrid_alpha=args.hybrid_alpha,
        nprobe=args.nprobe,
        max_retrieval_expansion=args.max_retrieval_expansion,
        max_accumulated_docs=args.max_accumulated_docs,
        solver_max_docs=args.solver_max_docs,
        accumulate_recent_first=True,
        posthoc_retrieval=True,
        posthoc_max_expansion=args.posthoc_max_expansion,
    )
    directory = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    print(directory, flush=True)
    config = dict(
        options,
        data_path=args.data_path.name,
        num_samples=len(questions),
        questions_sha256=hashlib.sha256(
            ("\n".join(questions) + "\n").encode()
        ).hexdigest(),
        retrieval_mode=args.retrieval_mode,
        use_retriever_server=args.use_retriever_server,
        context_inspector_max_docs=args.context_inspector_max_docs,
        reasoning_inspector_max_docs=args.reasoning_inspector_max_docs,
        ref_max_chars=args.ref_max_chars,
        enable_memory=args.enable_memory,
        memory_threshold=args.memory_threshold,
        cache_scope="run" if args.enable_memory else "off",
    )
    totals = Counter()
    with ExitStack() as stack:

        def output(name: str):
            return stack.enter_context((directory / name).open("x", encoding="utf-8"))

        collector = ReflectorDataCollector(
            output("context_inspector_raw.jsonl"),
            output("reasoning_inspector_raw.jsonl"),
            output("full_traces.jsonl"),
        )
        predictions = output("predictions.jsonl")
        memory = None
        if args.enable_memory:
            memory = Memoize(args.retriever_url, args.memory_threshold)
            stack.callback(memory.close)
        for i, question in enumerate(questions, 1):
            trace = run_sample(
                tester,
                retriever,
                question,
                str(i),
                collector,
                memory_cache=memory,
                **options,
            )
            totals.update(trace["stats"])
            row = {"question": question, "answer": trace["final_answer"]}
            print(json.dumps(row, ensure_ascii=False), file=predictions, flush=True)
    summary = {"config": config, "stats": dict(totals), "completed": len(questions)}
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return directory


if __name__ == "__main__":
    main()
