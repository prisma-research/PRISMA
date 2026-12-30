"""Exercise the scored training utilities without a model server or GPU."""

import json
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

from scripts.inspector import compute_trajectory_outcomes as outcomes
from src.pipeline import collect_inspector_data_latest as collector
from src.pipeline import test_inspection_v35_vllm as inspection
from src.preprocess.dataset.pipeline_dataset_generator import convert_to_pipeline_format
from src.qa_scoring import load_labeled_samples, reference_answers, score_trace

ROOT = Path(__file__).resolve().parents[2]
ROOT_SCORE = run_path(str(ROOT / "score.py"))["score_pair"]


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"answers": ["Paris", "Paris", ""]}, ["Paris"]),
        ({"answer": "France", "answer_aliases": "Paris"}, ["France", "Paris"]),
        ({"ground_truth": ["Paris", "France"]}, ["Paris", "France"]),
        ({"answer": "Paris", "answer_aliases": None}, ["Paris"]),
        ({"ground_truth": "Paris", "answer_aliases": ["the"]}, ["Paris"]),
    ],
)
def test_gold_formats(row, expected):
    assert reference_answers(row) == expected


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"answers": []},
        {"answers": ["", "*", "THE"]},
        {"answers": "Paris"},
        {"answers": ["Paris", None]},
        {"answer": "Rome", "answers": ["Paris"]},
        {"answer": "Rome", "answer_aliases": 12},
    ],
)
def test_invalid_labels_fail_with_location(tmp_path, row):
    path = write_rows(tmp_path / "bad", {"question": "Q", **row})
    with pytest.raises(ValueError, match="bad:1 "):
        load_labeled_samples(path)


@pytest.mark.parametrize(
    "prediction, refs",
    [
        ("Paris", ["Paris"]),
        ("", ["Paris", ""]),
        ("the", ["*", "Paris"]),
        ("The RED´sea!", ["blue", "red-sea"]),
        ("red red blue", ["black", "red green"]),
        ("east west", ["west east"]),
    ],
)
def test_scoring_parity_and_no_oracle_selection(prediction, refs):
    expected = ROOT_SCORE(prediction, refs)
    for module in (collector, inspection):
        assert module.exact_match_score(prediction, refs) == expected["em"]
        assert module.f1_score(prediction, refs) == expected["f1"]
        with pytest.raises(ValueError, match="nonempty"):
            module.exact_match_score("", [""])
    trace = {
        "ground_truths": refs,
        "original_answer": None,
        "final_answer": prediction,
        "retry_answer": refs[0],
        "em_score": 1,
    }
    score_trace(trace)
    assert trace["original_em_score"] == trace["original_f1_score"] == 0
    assert (trace["em_score"], trace["f1_score"]) == (expected["em"], expected["f1"])


def test_row_ids_and_limit(tmp_path):
    first = {"question": "Q1", "answers": ["Paris"]}
    second = dict(first, question="Q2")
    path = write_rows(tmp_path / "data", first, second, dict(first, id=0))
    rows = load_labeled_samples(path, 2)
    assert rows[0]["id"] != rows[1]["id"]
    with pytest.raises(ValueError, match="duplicate question"):
        load_labeled_samples(path)
    write_rows(path, dict(first, id=0), dict(second, id="0"))
    with pytest.raises(ValueError, match="duplicate id"):
        load_labeled_samples(path)
    path.write_text('{"question":"Q","answer":"Paris","answer":"London"}\n')
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_labeled_samples(path)


@pytest.mark.parametrize("module", [collector, inspection])
def test_reject_unlabeled_before_connecting(module, tmp_path, monkeypatch, capsys):
    path = write_rows(tmp_path / "data", {"question": "Q"})
    monkeypatch.setattr(sys, "argv", ["tool", "--data-path", str(path)])
    tester = Mock()
    monkeypatch.setattr(module, "VLLMInspectionTesterV23", tester)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert "nonempty reference" in capsys.readouterr().err
    tester.assert_not_called()


@pytest.mark.parametrize("module", [collector, inspection])
def test_generator_to_summary(module, tmp_path, monkeypatch):
    def row(question):
        return {
            "messages": [{}, {"content": f"<question>{question}</question>"}],
            "answers": ["unseen alias", "Paris"],
        }

    source = write_rows(tmp_path / "source", row("Capital?"), row("Empty plan?"))
    dataset = tmp_path / "gold"
    assert convert_to_pipeline_format(str(source), str(dataset), "tiny") == 2
    client = Mock()
    client.check_health.return_value = {"planner": True}
    client.model_names.return_value = {"planner": "p", "solver": "s", "inspector": "i"}
    client.plan.side_effect = [{"subquestions": ["Capital?"]}, {"subquestions": []}]
    client.execute.return_value = {"answer": "The Paris.", "response": "response"}
    result = {
        "system_prompt": "system",
        "user_prompt": "user",
        "response": "ok",
        "error_stage": "none",
        "explanation": "",
        "has_error": False,
    }
    client.reflect_plan_retrieval.return_value = result
    client.reflect_execution.return_value = result
    factory = Mock(return_value=client)
    retriever = Mock()
    retriever.retrieve.return_value = []
    monkeypatch.setattr(module, "VLLMInspectionTesterV23", factory)
    monkeypatch.setattr(module, "load_retriever_or_client", lambda **kw: retriever)
    out = tmp_path / "out"
    flags = [
        "--context-inspector-max-docs",
        "11",
        "--reasoning-inspector-max-docs",
        "12",
    ]
    if module is inspection:
        flags[2] = "--reasoning_inspector-max-docs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tool",
            "--data-path",
            str(dataset),
            "--output-dir",
            str(out),
            "--use-retriever-server",
            *flags,
        ],
    )
    module.main()
    assert factory.call_args.kwargs["context_inspector_max_docs"] == 11
    assert factory.call_args.kwargs["reasoning_inspector_max_docs"] == 12
    assert "unseen alias" not in str(client.mock_calls + retriever.mock_calls)
    dest = next(out.iterdir())
    if module is collector:
        path = dest / "full_traces.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        summary = json.loads((dest / "summary.json").read_text())
        mapping = outcomes.compute_outcomes_from_traces(
            path, dest / "context_inspector_raw.jsonl"
        )
        assert list(mapping.values()) == [
            {"exact_match": True, "final_answer": "The Paris."}
        ]
    else:
        rows = json.loads((dest / "full_traces.json").read_text())
        summary = json.loads((dest / "results.json").read_text())
    assert [r["id"] for r in rows] == [0, 1]
    assert all("error" not in r for r in rows)
    assert [(r["em_score"], r["f1_score"]) for r in rows] == [(1, 1), (0, 0)]
    assert summary["metrics"]["after_inspection"] == {"em": 0.5, "f1": 0.5}


def test_trace_postprocessing_requires_real_answers_and_matching_ids(tmp_path):
    inspection_row = {
        "id": "i",
        "metadata": {"trace_id": 1, "model_error_stage": "none"},
    }
    refs = write_rows(tmp_path / "refs", inspection_row)
    row = {"id": 1, "final_answer": "", "ground_truths": ["Paris"], "em_score": 1}
    path = write_rows(tmp_path / "traces", row)
    compute = outcomes.compute_outcomes_from_traces
    assert compute(path, refs)["i"]["exact_match"] is False
    with pytest.raises(ValueError, match="no trace"):
        compute(write_rows(path, dict(row, id=2)), refs)
    with pytest.raises(ValueError, match="duplicate trace"):
        compute(write_rows(path, row, row), refs)
    with pytest.raises(ValueError, match="nonempty"):
        compute(write_rows(path, dict(row, ground_truths=[""])), refs)
