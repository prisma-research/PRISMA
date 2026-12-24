"""Offline PRISMA scoring with nonempty answer checks."""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from statistics import mean

_PUNCT = str.maketrans({c: " " for c in string.punctuation + "´"})
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Normalize punctuation, articles and whitespace."""
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def score_pair(prediction: str, references: list[str]) -> dict:
    """Score against nonempty normalized answers; reject unscorable questions."""
    if not isinstance(prediction, str):
        raise ValueError("answer must be a string")
    if (
        not isinstance(references, list)
        or not references
        or not all(isinstance(ref, str) for ref in references)
    ):
        raise ValueError("answers must be a nonempty list of strings")
    targets = [normalize_answer(ref).split() for ref in references]
    if not any(targets):
        raise ValueError("no nonempty reference after normalization")
    tokens = normalize_answer(prediction).split()
    if not tokens:
        return {"em": 0, "f1": 0.0}
    counts = Counter(tokens)
    best = 0.0
    for target in targets:
        if not target:
            continue
        if tokens == target:
            return {"em": 1, "f1": 1.0}
        common = sum((counts & Counter(target)).values())
        if common:
            precision, recall = common / len(tokens), common / len(target)
            best = max(best, 2 * precision * recall / (precision + recall))
    return {"em": 0, "f1": best}


def _read(path: Path, field: str) -> dict:
    # The training utilities also use score_pair with their own src package.
    from src.records import unique_keys

    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            location = f"{path}:{number}"
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location} invalid JSON") from exc
            if not isinstance(row, dict) or field not in row:
                raise ValueError(f"{location} missing {field}")
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{location} missing or invalid question")
            if question in records:
                raise ValueError(f"{location} duplicate question")
            if (field == "answer" and "answers" in row) or (
                field == "answers" and "answer" in row
            ):
                raise ValueError(f"{location} keep references out of predictions")
            records[question] = row[field]
    if not records:
        raise ValueError(f"{path} is empty")
    return records


def score_files(gold: Path, predictions: Path) -> dict:
    """Require a one-to-one question match, then report EM and F1 as percentages."""
    if gold.samefile(predictions):
        raise ValueError("gold and predictions must be separate files")
    refs = _read(gold, "answers")
    answers = _read(predictions, "answer")
    if refs.keys() != answers.keys():
        missing = len(refs.keys() - answers.keys())
        extra = len(answers.keys() - refs.keys())
        raise ValueError(f"question mismatch: {missing} missing, {extra} unexpected")
    scores = [score_pair(answers[q], refs[q]) for q in refs]
    correct = sum(s["em"] for s in scores)
    return {
        "n": len(scores),
        "correct": correct,
        "em": 100 * correct / len(scores),
        "f1": 100 * mean(s["f1"] for s in scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(score_files(args.gold, args.predictions)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
