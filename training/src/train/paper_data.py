"""Prepare auditable GRPO inputs from preprocessed training candidates."""

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.qa_scoring import reference_answers  # noqa: E402

TABLE = ROOT / "cfg" / "training.json"
BUDGETS = json.loads(TABLE.read_text(encoding="utf-8"))["agents"]
STAGES = {"none", "subquestion", "retrieval", "reasoning", "extraction"}


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: empty JSONL record")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            yield row


def clean_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def question_key(row):
    """Extract the original question, excluding documents and subquestions."""
    for key in ("original_question", "question", "query"):
        if row.get(key):
            return clean_text(row[key])
    if "messages" in row:
        text = row["messages"][-1]["content"]
        match = re.search(
            r"<(original_question|question)>(.*?)</\1>", text, re.I | re.S
        )
        if match:
            return clean_text(match[2])
        match = re.search(r"^\s*original question:\s*(.+)$", text, re.I | re.M)
        if match:
            return clean_text(match[1])
    raise ValueError("Include the original_question field for overlap checks")


def validate_row(role, row):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected system and user messages")
    for message, expected in zip(messages, ("system", "user")):
        if not isinstance(message, dict) or message.get("role") != expected:
            raise ValueError(f"Expected {expected} message")
        clean_text(message.get("content"))
    if role == "Planner":
        clean_text(row.get("question"))
        count = row.get("gold_subquestion_count")
        if type(count) is not int or count < 1:
            raise ValueError("Expected positive gold_subquestion_count")
    elif role == "Solver":
        answers, ids = row.get("answers"), row.get("supporting_ids")
        if not isinstance(answers, list) or not answers:
            raise ValueError("Expected reference answers")
        for answer in answers:
            clean_text(answer)
        reference_answers({"answers": answers})
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or i < 1 for i in ids)
            or ids != sorted(set(ids))
        ):
            raise ValueError("Expected sorted, unique one-based supporting_ids")
    elif role == "Inspector":
        stage = row.get("gold_error_stage")
        if stage not in STAGES or row.get("gold_has_error") is not (stage != "none"):
            raise ValueError("Invalid or inconsistent Inspector labels")
    else:
        raise ValueError(f"Unknown role {role}")


def validated(role, path):
    for number, row in enumerate(rows(path), 1):
        try:
            validate_row(role, row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        yield row


def validate_input(role, path):
    """Check the complete on-disk input before a default training job starts."""
    expected = BUDGETS[role]["prompts"]
    count = sum(1 for _ in validated(role, path))
    if count != expected:
        raise ValueError(f"{role} expects {expected} prompts, found {count} in {path}")


def prepare(role, source, output, held_out=(), seed=42):
    """Sample without replacement, independently of model scores."""
    expected = BUDGETS[role]["prompts"]
    blocked = {question_key(row) for path in held_out for row in rows(path)}
    candidates, removed = [], 0
    for n, row in enumerate(validated(role, source)):
        if blocked and question_key(row) in blocked:
            removed += 1
        else:
            candidates.append(n)
    if len(candidates) < expected:
        raise ValueError(
            f"{role} needs {expected} prompts, only {len(candidates)} eligible"
        )
    if len(candidates) > expected:
        candidates = random.Random(seed).sample(candidates, expected)
    selected = set(candidates)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with output.open("xb") as stream:
        try:
            for n, row in enumerate(rows(source)):
                if n in selected:
                    record = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                    stream.write(record)
                    digest.update(record)
            stream.flush()
            validate_input(role, output)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return dict(
        role=role,
        prompts=expected,
        excluded=removed,
        seed=seed,
        sha256=digest.hexdigest(),
        output=str(output),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=BUDGETS)
    parser.add_argument("source", type=Path, help="Preprocessed training JSONL")
    parser.add_argument(
        "--held-out",
        type=Path,
        action="append",
        default=[],
        help="Exclude questions from a held-out JSONL (repeatable)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = (
        args.output or ROOT / "data/data_train/paper" / f"{args.role.lower()}.jsonl"
    )
    print(json.dumps(prepare(args.role, args.source, target, args.held_out, args.seed)))


if __name__ == "__main__":
    main()
