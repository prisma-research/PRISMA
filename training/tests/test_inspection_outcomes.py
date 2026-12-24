"""Do not confuse stage estimates with observed trajectory outcomes."""

import json
import sys
from unittest.mock import Mock

import pytest

from scripts.inspector import annotate_with_judge as annotate
from scripts.inspector import compute_trajectory_outcomes as compute
from src.inspector.judge import Ref1QualityJudgePrompt, Ref2QualityJudgePrompt


@pytest.fixture()
def example():
    return {
        "id": "item",
        "messages": [],
        "metadata": {
            "model_error_stage": "none",
            "original_question": "Which stop?",
            "subquestion": "Name the stop.",
            "ground_truths": ["Red Square"],
        },
    }


@pytest.mark.parametrize("prompt", [Ref1QualityJudgePrompt, Ref2QualityJudgePrompt])
def test_judge_prompt_labels_stage_estimates(prompt, example):
    render = prompt().get_user_prompt
    estimate = annotate.compute_outcomes_heuristic([example])["item"]
    assert estimate == {"estimated_match": True}
    assert "EM=" not in render(sample=example, outcome=estimate)
    assert "Stage-based estimate=True" in render(sample=example, outcome=estimate)
    actual = {"exact_match": False, "final_answer": ""}
    assert "EM=False" in render(sample=example, outcome=actual)
    with pytest.raises(ValueError):
        render(sample=example, outcome={**actual, **estimate})


def test_estimate_file_is_distinct_from_actual_em(tmp_path, example, monkeypatch):
    data = tmp_path / "input"
    data.write_text(json.dumps(example))
    out = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compute",
            "--inspections",
            str(data),
            "--output",
            str(out),
            "--heuristic",
        ],
    )
    compute.main()
    assert json.loads(out.read_text()) == {"item": {"estimated_match": True}}


@pytest.mark.parametrize("source", ["missing", "estimate", "actual", "invalid"])
def test_annotation_checks_the_source_before_calling_judge(
    source, tmp_path, example, monkeypatch, capsys
):
    data = tmp_path / "context_inspector_raw"
    data.write_text(json.dumps(example))
    output = tmp_path / "output"
    args = ["annotate", "--inspections", str(data), "--output", str(output)]
    if source == "estimate":
        args.append("--heuristic")
    if source in ("actual", "invalid"):
        file = tmp_path / "results"
        answer = "the red-square" if source == "actual" else ""
        file.write_text(
            json.dumps({"item": {"exact_match": True, "final_answer": answer}})
        )
        args.extend(["--outcomes", str(file)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("LOCAL_JUDGE_URL", "http://localhost")
    judge = Mock(return_value=[{"quality": "good"}])
    monkeypatch.setattr(annotate, "call_inspection_judge_batch", judge)
    if source in ("invalid", "missing"):
        with pytest.raises(SystemExit) as exc:
            annotate.main()
        assert exc.value.code == 2
        judge.assert_not_called()
        assert not output.exists()
        return
    annotate.main()
    label = "estimated_match" if source == "estimate" else "exact_match"
    assert json.loads(output.read_text())["outcome_source"] == label
    assert ("EM outcomes" in capsys.readouterr().out) == (source == "actual")
