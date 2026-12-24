"""Read labeled training examples and score them with the offline PRISMA scorer."""

import json
from itertools import islice
from pathlib import Path
from runpy import run_path

# The repository and training directory both have a package named src. Load
# the standalone scorer by path so training never shadows the inference package.
_ROOT = Path(__file__).resolve().parents[2]
_scorer = run_path(str(_ROOT / "score.py"))
normalize_answer = _scorer["normalize_answer"]
score_pair = _scorer["score_pair"]
unique_keys = run_path(str(_ROOT / "src/records.py"))["unique_keys"]


def reference_answers(sample: dict) -> list[str]:
    """Read a labeled training record with optional answer aliases."""
    fields = [
        key
        for key in ("answers", "answer", "ground_truth")
        if sample.get(key) is not None
    ]
    if len(fields) > 1:
        raise ValueError("ambiguous reference fields, supply only one answer format")
    refs = []
    for key in [*fields, "answer_aliases"]:
        values = sample.get(key)
        if values is None:
            continue
        if key != "answers" and isinstance(values, str):
            values = [values]
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"invalid {key}, expected a list of strings")
        refs.extend(value for value in values if normalize_answer(value))
    if not refs:
        raise ValueError("no nonempty reference after normalization")
    return list(dict.fromkeys(refs))


def load_labeled_samples(path: Path, limit: int | None = None) -> list[dict]:
    """Validate the requested JSONL rows before starting any model calls."""
    if limit is not None and limit <= 0:
        raise ValueError("--num-samples must be positive")
    samples = []
    seen_ids = set()
    seen_questions = set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(islice(stream, limit), 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                question = row.get("question")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("missing or invalid question")
                if question in seen_questions:
                    raise ValueError("duplicate question")
                sid = row.get("id")
                if sid is None or (isinstance(sid, str) and not sid.strip()):
                    sid = f"row-{number}"
                if type(sid) not in (int, str):
                    raise ValueError("expected a string or integer id")
                # Inspector decision IDs are built from the string form.
                if str(sid) in seen_ids:
                    raise ValueError(f"duplicate id {sid!r}")
                refs = reference_answers(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number} {exc}") from exc
            samples.append({"id": sid, "question": question, "answers": refs})
            seen_ids.add(str(sid))
            seen_questions.add(question)
    if not samples:
        raise ValueError(f"{path} is empty")
    return samples


def score_answer(prediction: str, ground_truths: str | list[str]) -> dict:
    """Accept legacy single references while using the final offline metrics."""
    refs = [ground_truths] if isinstance(ground_truths, str) else ground_truths
    return score_pair(prediction, refs)


def exact_match_score(prediction: str, ground_truths: str | list[str]) -> float:
    """Return normalized exact match against the available references."""
    return float(score_answer(prediction, ground_truths)["em"])


def f1_score(prediction: str, ground_truths: str | list[str]) -> float:
    """Return the best normalized token F1 over all valid references."""
    return score_answer(prediction, ground_truths)["f1"]


def score_trace(trace: dict) -> None:
    """Score both selected answers without consulting intermediate candidates."""
    refs = trace["ground_truths"]
    # A blocked hop has no Solver output before inspection.
    original = trace.get("original_answer")
    before = score_pair("" if original is None else original, refs)
    after = score_pair(trace["final_answer"], refs)
    trace.update(
        original_em_score=float(before["em"]),
        original_f1_score=before["f1"],
        em_score=float(after["em"]),
        f1_score=after["f1"],
    )


def require_complete(traces: list[dict], output_dir: Path) -> None:
    """Keep failed requests separate from answered questions and empty plans."""
    failures = [
        {"id": row["id"], "error": row["error"]} for row in traces if "error" in row
    ]
    if failures:
        path = output_dir / "failed_requests.json"
        path.write_text(json.dumps(failures, ensure_ascii=False, indent=2) + "\n")
        raise RuntimeError(f"{len(failures)}/{len(traces)} requests failed. See {path}")
