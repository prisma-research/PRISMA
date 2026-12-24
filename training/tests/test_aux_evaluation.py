"""Offline regression tests for Planner evaluation and training examples."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

from scripts.analysis.create_improved_training_data import create_hard_negatives
from src.eval import planner_eval
from src.preprocess.dataset import dataset_generator, dataset_generator_sft
from src.preprocess.dataset.planner_dataset_generator import (
    convert_solver_to_planner_format,
)
from src.preprocess.prompts import SolverPrompt
from src.preprocess.prompts.planner import PlannerPrompt
from src.preprocess.utils.supporting_facts import supporting_document_ids

PLAN = (
    "<reasoning>Look up the city.</reasoning>"
    "<subquestions><subquestion>Which city?</subquestion></subquestions>"
)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def no_judge(*args, **kwargs):
    pytest.fail("Attempted to use the judge")


@pytest.mark.parametrize("batch", [False, True])
def test_planner_inference_only_never_calls_judge(monkeypatch, batch):
    monkeypatch.setattr(planner_eval, "get_judge_evaluation", no_judge)
    monkeypatch.setattr(planner_eval, "get_judge_scores_batch", no_judge)
    planner = planner_eval.PlannerEvaluator()
    scored = planner.evaluate_predictions(
        [{"response": PLAN}],
        [{"question": "Q?", "id": "q1"}],
        {"use_judge": False, "use_batch_judge": batch},
    )
    assert scored["summary"] == {"total_samples": 1, "format_accuracy": 1.0}
    assert scored["detailed_scores"][0]["id"] == "q1"


@pytest.mark.parametrize(
    "results, rows",
    [
        ([], []),
        ([], [{"question": "Q?"}]),
        ([{"response": PLAN}], []),
        ([{}], [{"question": "Q?"}]),
        ([{"response": PLAN, "id": "x"}], [{"question": "Q?", "id": "y"}]),
        ([{"response": PLAN, "question": "X?"}], [{"question": "Y?"}]),
        ([{"response": PLAN}] * 2, [{"question": "Q?", "id": "same"}] * 2),
    ],
)
def test_planner_validates_alignment_before_judging(monkeypatch, results, rows):
    monkeypatch.setattr(planner_eval, "get_judge_scores_batch", no_judge)
    with pytest.raises(ValueError):
        planner_eval.PlannerEvaluator().evaluate_predictions(
            results, rows, {"use_batch_judge": True}
        )


def test_planner_both_judge_modes_and_incomplete_judging(monkeypatch):
    planner = planner_eval.PlannerEvaluator()
    results, data = [{"response": PLAN}], [{"question": "Q?"}]
    judge = {"overall_score": 0.75, "parsed_scores": {}, "error": None}
    monkeypatch.setattr(planner_eval, "get_judge_evaluation", lambda q, p: judge)
    monkeypatch.setattr(
        planner_eval,
        "_call_llm_judge_batch",
        lambda *a, **kw: [{"subquestion_quality": 0.75}],
    )
    for batch in (True, False):
        scores = planner.evaluate_predictions(results, data, {"use_batch_judge": batch})
        assert scores["summary"]["judge_avg_overall_score"] == 0.75
    monkeypatch.setattr(planner_eval, "get_judge_scores_batch", lambda *a: [])
    with pytest.raises(ValueError, match="one Planner judge"):
        planner.evaluate_predictions(results, data, {"use_batch_judge": True})
    monkeypatch.setattr(
        planner_eval, "get_judge_evaluation", lambda q, p: {"error": "unreachable"}
    )
    with pytest.raises(RuntimeError, match="unreachable"):
        planner.evaluate_predictions(results, data)


def test_batch_cannot_truncate_questions():
    with pytest.raises(ValueError):
        planner_eval.get_judge_scores_batch([], ["Q?"])


def test_swift_receives_only_inference_options(tmp_path, monkeypatch):
    monkeypatch.setattr(planner_eval, "get_judge_evaluation", no_judge)
    planner = planner_eval.PlannerEvaluator(project_root=str(tmp_path))
    monkeypatch.setattr(planner, "setup_environment", lambda: None)
    config = {
        "model": "local",
        "val_dataset": "questions.jsonl",
        "use_judge": False,
        "template_version": "v1",
    }
    monkeypatch.setattr(planner, "load_config", lambda: dict(config))
    swift = ModuleType("swift.llm")
    swift.InferArguments = dict
    monkeypatch.setitem(sys.modules, "swift.llm", swift)
    with pytest.raises(FileNotFoundError, match="Dataset"):
        planner.run()
    write_rows(tmp_path / config["val_dataset"], [{"question": "Q?"}])
    swift.infer_main = lambda args: None
    with pytest.raises(FileNotFoundError, match="Result"):
        planner.run()

    def infer_main(args):
        assert "use_judge" not in args and "template_version" not in args
        path = Path(args["result_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_rows(path, [{"response": PLAN}])
        return path

    swift.infer_main = infer_main
    summary = planner.run().with_name("evaluation_summary.json")
    assert json.loads(summary.read_text()) == {"total_samples": 1, "format_accuracy": 1}


@pytest.mark.parametrize("generator", [dataset_generator, dataset_generator_sft])
def test_solver_supervision_uses_title_before_shared_sentence(tmp_path, generator):
    fact = {"title": "Rome", "contents": "The capital."}
    row = {
        "question": "Which city?",
        "question_type": "bridge",
        "answer_labels": ["Rome"],
        "metadata": {
            "retrieval_contexts": [dict(fact, title="Other"), fact],
            "supporting_facts": [fact, fact],
        },
    }
    source = write_rows(tmp_path / "examples.jsonl", [row])
    rows = generator.load_and_process_data(source, SolverPrompt(), None, "example")
    assert rows[0]["supporting_ids"] == [2]


def test_evidence_rejects_ambiguous_and_wrong_passages():
    first = {"title": "Rome", "contents": "The capital.", "doc_id": 11}
    second = dict(first, doc_id=12)
    contexts = [first, second]
    assert supporting_document_ids(contexts, [second], "demo", "Q?") == [2]
    for fact in (
        {"contents": "The capital."},
        dict(second, title="Other"),
        dict(second, contents="Missing."),
    ):
        with pytest.raises(ValueError):
            supporting_document_ids(contexts, [fact], "demo", "Q?")


def test_count_source_separates_annotations_from_estimates(tmp_path):
    questions = ["First?", "Second?", "Third?"]
    rows = [
        {"messages": [{}, {"content": f"<question>{q}</question>"}]}
        for q in questions
    ]
    source = write_rows(tmp_path / "input.jsonl", rows)
    annotations = write_rows(
        tmp_path / "annotations.jsonl",
        [
            {"id": 0, "question": "First?", "subquestions": ["A?", "B?", "C?"]},
            {"id": 1, "question": "Third?", "subquestions": []},
        ],
    )
    data = convert_solver_to_planner_format(source, PlannerPrompt(), annotations)
    assert [row["gold_subquestion_count"] for row in data] == [3, 2, 2]
    assert [row["subquestion_count_source"] for row in data] == [
        "annotated",
        "heuristic",
        "heuristic",
    ]


def test_hard_negatives_preserve_source_and_use_only_the_extracted_answer():
    original = {
        "messages": [
            {"role": "system", "content": "Review."},
            {"role": "user", "content": "Document: A, B\nExtracted Answer: Dr. Smith"},
        ],
        "gold_has_error": False,
        "gold_error_stage": "none",
    }
    before = deepcopy(original)
    other = deepcopy(original)
    other["messages"][-1]["content"] = "Document: Dr. X, Y\nExtracted Answer: Rome"
    (negative,) = create_hard_negatives([original, other])
    assert original == before
    assert negative["messages"][0] != original["messages"][0]
    assert negative["messages"][1] is not original["messages"][1]
    original["messages"][-1]["role"] = "assistant"
    with pytest.raises(ValueError, match="role user"):
        create_hard_negatives([original])
