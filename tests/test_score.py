"""Regression tests for offline scoring."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score import score_files, score_pair  # noqa: E402


def test_v35_normalization_and_aliases():
    assert score_pair("The RED´sea!", ["blue", "red-sea"]) == {"em": 1, "f1": 1.0}
    assert score_pair("", ["No"]) == {"em": 0, "f1": 0.0}
    assert score_pair("red red blue", ["black", "red green"])["f1"] == 0.4
    assert score_pair("east west", ["west east"]) == {"em": 0, "f1": 1.0}


@pytest.mark.parametrize("answer", ["", "?", "the", "*", "a"])
def test_empty_normalized_answer_never_earns_credit(answer):
    assert score_pair(answer, ["*", "the", "valid"]) == {"em": 0, "f1": 0.0}
    assert score_pair("valid", ["*", "valid"]) == {"em": 1, "f1": 1.0}
    with pytest.raises(ValueError, match="nonempty reference"):
        score_pair(answer, ["", "An", "*"])


def test_repeated_key_rejected(tmp_path):
    ref = write(tmp_path / "gold", {"question": "Q", "answers": ["Blue"]})
    out = tmp_path / "pred"
    out.write_text('{"question":"Q","answer":"Red","answer":"Blue"}\n')
    with pytest.raises(ValueError, match="duplicate JSON field"):
        score_files(ref, out)


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_join_by_question_and_percentages(tmp_path):
    gold = write(
        tmp_path / "gold",
        {"question": "Q1", "answers": ["red bus"]},
        {"question": "Q2", "answers": ["yes"]},
    )
    predictions = write(
        tmp_path / "pred",
        {"question": "Q2", "answer": "Yes", "calls": 2},
        {"question": "Q1", "answer": "red car"},
    )
    assert score_files(gold, predictions) == {
        "n": 2,
        "correct": 1,
        "em": 50.0,
        "f1": 75.0,
    }


def test_no_oracle_selection_of_intermediate_or_reported_scores(tmp_path):
    gold = write(tmp_path / "gold", {"question": "Q", "answers": ["France"]})
    pred = write(
        tmp_path / "pred",
        {"question": "Q", "answer": "Italy", "initial": "France", "em": 1, "f1": 1},
    )
    assert score_files(gold, pred) == {"n": 1, "correct": 0, "em": 0.0, "f1": 0.0}


def test_fail_closed_on_invalid_pairs(tmp_path):
    ref = {"question": "Q1", "answers": ["X"]}
    pred = {"question": "Q1", "answer": "X"}
    gold = write(tmp_path / "gold", ref)
    path = tmp_path / "pred"
    with pytest.raises(ValueError, match="separate"):
        score_files(gold, gold)
    for rows, reason in [
        ([], "empty"),
        ([pred, pred], "duplicate"),
        ([dict(pred, question="Q2")], "1 missing, 1 unexpected"),
        ([pred, dict(pred, question="Q2")], "0 missing, 1 unexpected"),
        ([dict(pred, answers=["X"])], "keep reference"),
        ([{"question": "Q1"}], "missing answer"),
        ([dict(pred, answer=None)], "string"),
    ]:
        with pytest.raises(ValueError, match=reason):
            score_files(gold, write(path, *rows))
    with pytest.raises(ValueError, match="duplicate"):
        score_files(write(gold, ref, ref), write(path, pred))
    with pytest.raises(ValueError, match="nonempty"):
        score_files(write(gold, dict(ref, answers=[])), path)
    with pytest.raises(ValueError, match="1 missing, 0 unexpected"):
        score_files(write(gold, ref, dict(ref, question="Q2")), path)
