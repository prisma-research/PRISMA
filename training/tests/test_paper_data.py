"""Offline checks for training input selection and the retrieved evidence."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from scripts.inspector.convert_to_grpo_format import convert_sample
from src.retriever.retriever import ThreeStageRetriever
from src.train.paper_data import prepare, question_key, validate_input, validate_row


def decision(question, stage="none"):
    return convert_sample(
        {
            "prompt": "Audit the evidence.",
            "context": "Passages and candidate answer",
            "original_question": question,
            "error_stage": stage,
        }
    )


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_inspector_exclusions_and_budget(tmp_path):
    raw = tmp_path / "candidates.jsonl"
    blocked = tmp_path / "held_out.jsonl"
    output = tmp_path / "train.jsonl"
    write_rows(blocked, [{"question": "Q 0"}])
    write_rows(
        raw, [decision("Ｑ    0")] + [decision(f"Q {i}") for i in range(1, 2643)]
    )
    result = prepare("Inspector", raw, output, [blocked])
    assert result["prompts"] == 2642
    assert result["excluded"] == 1
    assert result["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    validate_input("Inspector", output)
    with output.open() as stream:
        assert all(question_key(json.loads(row)) != "q 0" for row in stream)
    with pytest.raises(FileExistsError):
        prepare("Inspector", raw, output)


def test_reproducible_subsample(tmp_path):
    raw = tmp_path / "candidates.jsonl"
    write_rows(raw, (decision(f"Q {i}", "retrieval") for i in range(2700)))
    first = prepare("Inspector", raw, tmp_path / "a.jsonl")
    second = prepare("Inspector", raw, tmp_path / "b.jsonl")
    assert first["sha256"] == second["sha256"]
    with (tmp_path / "a.jsonl").open() as stream:
        selected = {question_key(json.loads(row)) for row in stream}
    assert len(selected) == 2642


def test_inspector_short_input_fails_without_padding(tmp_path):
    raw, output = tmp_path / "input", tmp_path / "output"
    write_rows(raw, [decision("Q?")])
    with pytest.raises(ValueError, match="only 1 eligible"):
        prepare("Inspector", raw, output)
    with pytest.raises(ValueError, match="expects 2642"):
        validate_input("Inspector", raw)
    assert not output.exists()


def test_stage_and_question_checks():
    with pytest.raises(ValueError, match="stage"):
        decision("Q?", "other")
    row = decision("Q?", "reasoning")
    validate_row("Inspector", row)
    row["gold_has_error"] = False
    with pytest.raises(ValueError, match="Inspector labels"):
        validate_row("Inspector", row)
    del row["original_question"]
    with pytest.raises(ValueError, match="original_question"):
        question_key(row)
    row["messages"][1]["content"] = "<question>Who   wrote it?</question>"
    assert question_key(row) == "who wrote it?"


def test_expert_training_records():
    messages = decision("Q?")["messages"]
    planner = dict(messages=messages, question="Q?", gold_subquestion_count=2)
    solver = dict(messages=messages, answers=["Paris"], supporting_ids=[1, 3])
    validate_row("Planner", planner)
    validate_row("Solver", solver)
    with pytest.raises(ValueError, match="gold_subquestion_count"):
        validate_row("Planner", dict(planner, gold_subquestion_count=0))
    with pytest.raises(ValueError, match="supporting_ids"):
        validate_row("Solver", dict(solver, supporting_ids=[0, 1]))


@pytest.fixture
def retriever():
    instance = object.__new__(ThreeStageRetriever)
    instance.passages = [{"text": "A"}, {"text": "B"}]
    instance.reranker = Mock()
    return instance


CANDIDATES = [(0, 1.0, 1.0, 1.0), (1, 0.5, 0.5, 0.5)]


def test_cross_encoder_ranking(retriever):
    retriever.reranker.compute_score.return_value = [0.1, 0.9]
    assert retriever._stage3_reranking("query", CANDIDATES, 1)[0]["doc_id"] == 1
    retriever.reranker.compute_score.return_value = 0.6
    assert (
        retriever._stage3_reranking("query", CANDIDATES[:1], 1)[0]["rerank_score"]
        == 0.6
    )


@pytest.mark.parametrize("scores", [[0.1], [float("nan"), 0.5], [1.0, float("inf")]])
def test_invalid_scores_fail(retriever, scores):
    retriever.reranker.compute_score.return_value = scores
    with pytest.raises(ValueError, match="finite"):
        retriever._stage3_reranking("query", CANDIDATES, 1)


def test_cross_encoder_error_propagates(retriever):
    retriever.reranker.compute_score.side_effect = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        retriever._stage3_reranking("query", CANDIDATES, 1)
