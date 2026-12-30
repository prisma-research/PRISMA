"""Offline regression checks for the released Inspector trajectory and settings."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.inspector import grpo_released as released


def row(i, stage="none"):
    return {
        "id": f"{i:04d}",
        "phase": "ref1",
        "gold_error_stage": stage,
        "messages": [
            {"role": "system", "content": "Check the current step."},
            {"role": "user", "content": f"Question {i}"},
        ],
    }


def run_cli(*args, cwd):
    return subprocess.run(
        [sys.executable, str(Path(released.__file__).resolve()), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_released_defaults(tmp_path):
    result = run_cli("--dry-run", cwd=tmp_path)
    result.check_returncode()
    cfg = json.loads(result.stdout)
    assert cfg["reward_funcs"] == ["stage_match_reward"]
    assert cfg["expected_prompts"] == 2642
    assert cfg["max_none"] == 900
    assert cfg["num_gpus"] == 1
    assert cfg["num_train_epochs"] == 1.0 and cfg["max_steps"] == 200
    assert cfg["per_device_train_batch_size"] == cfg["num_generations"] == 8
    assert cfg["gradient_accumulation_steps"] == 4
    assert cfg["generation_batch_size"] == 32
    assert cfg["learning_rate"] == 3e-6
    assert cfg["loss_type"] == "dapo" and cfg["beta"] == 0.0
    assert cfg["optim"] == "adafactor"
    assert cfg["lr_scheduler_type"] == "linear" and cfg["warmup_steps"] == 0
    assert cfg["max_completion_length"] == 200
    assert cfg["use_vllm"] is cfg["push_to_hub"] is False


def test_check_data_and_require_local_sft(tmp_path):
    source = tmp_path / "audits.jsonl"
    with source.open("w") as stream:
        for i in reversed(range(2643)):
            print(json.dumps(row(i, "none" if i <= 900 else "retrieval")), file=stream)
    result = run_cli("--check-data", "--dataset", source, cwd=tmp_path)
    result.check_returncode()
    assert json.loads(result.stdout) == {"prompts": 2642, "none": 900, "errors": 1742}
    rows = released.select_prompts(source, max_none=900, expected_prompts=2642)
    assert [r["id"] for r in rows] == [f"{i:04d}" for i in range(2643) if i != 900]
    result = run_cli("--dataset", source, cwd=tmp_path)
    assert result.returncode != 0 and "--model" in result.stderr
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize(
    "rows,pattern",
    [
        ([row(1)], "Expected 2642"),
        ([row(1), row(1)], "unique"),
        ([row(1, "extraction")], "gold_error_stage"),
        ([dict(row(1), phase="typo")], "unknown phase"),
        ([dict(row(1), messages=[])], "system and user"),
    ],
)
def test_reject_bad_input(rows, pattern, tmp_path):
    source = tmp_path / "annotations.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        released.select_prompts(source, max_none=900, expected_prompts=2642)


def test_phase_aware_reward():
    def completion(stage, explanation="OK"):
        text = f"<error_stage>{stage}</error_stage><explanation>{explanation}</explanation>"
        return [{"role": "assistant", "content": text}]

    scores = released.reward.stage_match_reward(
        completions=[
            completion("none"),
            completion("none"),
            completion("retrieval", "[entity-absent] Missing X. Fix: retrieve X."),
            completion("subquestion", "bad query"),
            completion("reasoning", "wrong answer"),
            completion("retrieval", "form another query"),
            completion("none", "it seems fine"),
            completion("reasoning", "wrong phase"),
        ],
        gold_error_stage=[
            "none",
            "retrieval",
            "retrieval",
            "retrieval",
            "extraction",
            "none",
            "none",
            "retrieval",
        ],
        phase=["ref1", "ref1", "ref1", "ref1", "ref2", "ref1", "ref1", "ref1"],
    )
    assert scores == [1.0, -1.0, 1.2, 0.4, 0.6, 0.2, 0.0, 0.0]
