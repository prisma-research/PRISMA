"""Exercise the Solver and template evaluators without starting inference."""

from pathlib import Path
from runpy import run_path

import pytest

from src.eval import evaluate_multi_templates as templates
from src.eval import solver_eval
from src.eval.rewards import solver_rewards
from src.solver import run_eval
from src.train.paper_data import validate_row

ROOT = Path(__file__).resolve().parents[2]
score_pair = run_path(str(ROOT / "score.py"))["score_pair"]


def response(text):
    return f"<plan>x</plan><gold_docs>[1]</gold_docs><reason>x</reason><answer>{text}</answer>"


@pytest.mark.parametrize(
    "answer, refs",
    [
        ("", ["", "valid"]),
        ("a", ["the", "valid"]),
        ("*", ["?", "valid"]),
        ("The RED´sea!", ["blue", "red-sea"]),
        ("red red blue", ["black", "red green"]),
        ("east west", ["west east"]),
        ("r", "Rome"),
        ("Rome", "Rome"),
    ],
)
def test_solver_and_template_scores_agree_with_offline(answer, refs):
    expected = score_pair(answer, [refs] if isinstance(refs, str) else refs)
    for module in (templates, solver_eval):
        assert module.exact_match_score(answer, refs) == expected["em"]
        assert module.f1_score(answer, refs) == expected["f1"]
    for scorer in (templates, solver_eval.SolverEvaluator()):
        scores = scorer.get_all_scores(
            response(answer), refs, [1], template_version="v1"
        )
        assert scores["em_score"] == scores["accuracy_score"] == expected["em"]
        assert scores["f1_score"] == expected["f1"]


@pytest.mark.parametrize("refs", [[], [""], ["*", "an"], [None], None])
def test_invalid_references_are_not_scored(refs):
    for module in (templates, solver_eval):
        for metric in (module.exact_match_score, module.f1_score):
            with pytest.raises(ValueError):
                metric("", refs)
    for scorer in (templates, solver_eval.SolverEvaluator()):
        with pytest.raises(ValueError):
            scorer.get_all_scores(response(""), refs, [1])


def test_reward_format_rules_are_independent_of_em():
    answer_tag = "<answer>The Blue!</answer>"
    refs = ["the", "blue"]
    assert templates.accuracy_score(answer_tag, refs) == 1
    assert solver_rewards.accuracy_score(answer_tag, refs, "v1") == 0
    assert solver_rewards.accuracy_score(answer_tag, refs, "grpo") == 1
    assert solver_rewards.accuracy_score(answer_tag * 2, refs, "grpo") == 0
    assert solver_rewards.accuracy_score(response("the"), refs, "v1") == 0


def test_solver_entrypoint_uses_concrete_evaluator(monkeypatch):
    monkeypatch.setattr(solver_eval.SolverEvaluator, "run", lambda self: self)
    evaluator = run_eval.main()
    assert evaluator.component_type == "solver"
    assert evaluator.config_name == "solver/eval"


def test_solver_summary_cannot_silently_drop_predictions():
    solver = solver_eval.SolverEvaluator()
    row = {"answer": "City of Paris", "answer_aliases": "Paris", "supporting_ids": [1]}
    prediction = {"response": response("Paris")}
    for outputs, inputs in [([], [row]), ([prediction], []), ([], [])]:
        with pytest.raises(ValueError):
            solver.evaluate_predictions(outputs, inputs)
    summary = solver.evaluate_predictions([prediction, {"response": ""}], [row, row])[
        "summary"
    ]
    assert summary["total_samples"] == 2
    assert summary["avg_em_score"] == summary["avg_f1_score"] == 0.5


def test_training_references_must_include_a_scorable_answer():
    row = {
        "messages": [
            {"role": "system", "content": "Answer from the evidence."},
            {"role": "user", "content": "Which city?"},
        ],
        "supporting_ids": [1],
        "answers": ["*", "the"],
    }
    with pytest.raises(ValueError, match="nonempty reference"):
        validate_row("Solver", row)
    validate_row("Solver", dict(row, answers=["the", "Rome"]))


def test_solver_evaluates_default_grpo_and_explicit_templates():
    solver = solver_eval.SolverEvaluator()
    grpo = "<reasoning>See [1]</reasoning><sources>[1]</sources><answer>Rome</answer>"
    row = {"answers": ["Rome"], "supporting_ids": [1]}
    results = [{"response": grpo}, {"response": response("Rome")}]
    data = [row, dict(row, template_version="v1")]
    scored = solver.evaluate_predictions(results, data)
    assert [s["template_version"] for s in scored["detailed_scores"]] == ["grpo", "v1"]
    for scores in (
        solver.get_all_scores(grpo, ["Rome"], [1]),
        templates.get_all_scores(grpo, ["Rome"], [1], template_version="grpo"),
        *scored["detailed_scores"],
    ):
        assert scores["em_score"] == scores["f1_score"] == 1
        assert scores["format_score"] == 1
        assert scores["accuracy_score"] == scores["relevance_score"] == 1
    assert scored["summary"]["bonus_rate"] == 1
    forced = solver.evaluate_predictions(results, data, {"template_version": "v1"})
    assert forced["summary"]["format_accuracy"] == 0.5
    assert forced["summary"]["avg_em_score"] == 1
    with pytest.raises(ValueError, match="Unknown template"):
        solver.evaluate_predictions(results, data, {"template_version": "invalid"})


@pytest.mark.parametrize(
    "sources, expected", [("[Doc_1]", 1), ("[1,2]", 0.5), ("[2]", 0), ("[true]", 0)]
)
def test_grpo_template_and_training_use_same_sources(sources, expected):
    answer = (
        f"<reasoning>See [1]</reasoning><sources>{sources}</sources><answer>Rome</answer>"
    )
    assert solver_rewards.relevance_score(answer, [1], "grpo") == expected
    assert templates.relevance_score(answer, [1], "grpo") == expected


def test_grpo_extra_prefix_affects_only_format_and_bonus():
    prediction = (
        "Extra prose\n"
        "<reasoning>See [1]</reasoning><sources>[Doc_1]</sources><answer>Rome</answer>"
    )
    scores = solver_eval.SolverEvaluator().get_all_scores(
        prediction, ["Rome"], [1], template_version="grpo"
    )
    assert scores["format_score"] == scores["bonus_score"] == 0
    assert scores["em_score"] == scores["f1_score"] == 1
    assert scores["accuracy_score"] == scores["relevance_score"] == 1
