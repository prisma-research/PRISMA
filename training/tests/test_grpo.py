"""Offline checks for the GRPO launchers and role-specific rewards."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.eval.rewards import inspector_rewards, solver_rewards


ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads((ROOT / "cfg/training.json").read_text("utf-8"))


@pytest.mark.parametrize(
    "role,steps", [("Planner", 266), ("Solver", 312), ("Inspector", 200)]
)
def test_grpo_dry_run(role, steps, tmp_path):
    """Run each shell wrapper outside the repository, without data or GPUs."""
    script = ROOT / "scripts" / role.lower() / "grpo.sh"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    output = subprocess.check_output(
        ["bash", str(script), "--dry-run"],
        cwd=tmp_path,
        env=env,
        text=True,
        timeout=30,
    )
    cfg = json.loads(output)
    shared, agent = TABLE["shared"], TABLE["agents"][role]
    assert cfg["push_to_hub"] is False
    for key in ("epsilon", "temperature", "top_k", "top_p"):
        assert cfg[key] == shared[key]
    assert cfg["learning_rate"] == agent["learning_rate"]
    assert cfg["max_steps"] == agent["steps"] == steps
    assert cfg["num_train_epochs"] == agent["epochs"]
    assert cfg["beta"] == agent["kl_beta"]
    assert cfg["num_generations"] == agent["sampled"] == agent["used"] == 8
    assert cfg["num_gpus"] == agent["gpus"]
    assert cfg["per_device_train_batch_size"] == agent["batch_per_device"]
    assert cfg["gradient_accumulation_steps"] == agent["gradient_accumulation"]
    assert cfg["max_completion_length"] == agent["max_completion_length"]
    batch = cfg["num_gpus"] * cfg["per_device_train_batch_size"]
    assert batch * cfg["gradient_accumulation_steps"] == agent["global_batch"]
    losses = {"sequence_mean": "grpo", "global_token_mean": "dapo"}
    assert cfg["loss_type"] == losses[agent["aggregation"]]

    if role == "Inspector":
        assert cfg["expected_prompts"] == agent["prompts"] == 2642
        assert cfg["max_none"] == agent["max_none"] == 900
        assert cfg["generation_batch_size"] == agent["global_batch"] == 32
        assert steps * agent["global_batch"] == agent["effective_samples"] == 6400
        assert cfg["optim"] == agent["optimizer"] == "adafactor"
        assert cfg["lr_scheduler_type"] == agent["lr_scheduler"] == "linear"
        assert cfg["warmup_steps"] == agent["warmup_steps"] == 0
        assert cfg["reward_funcs"] == ["stage_match_reward"]
        return

    assert cfg["model"] == f"Qwen/{shared['base_model']}-2507"
    assert cfg["rlhf_type"] == shared["algorithm"].lower()
    assert cfg["train_type"] == "full" and shared["full_parameter"]
    assert cfg["dataset"] == f"data/data_train/paper/{role.lower()}.jsonl"
    assert cfg["split_dataset_ratio"] == 0
    assert cfg["lr_scheduler_type"] == agent["lr_scheduler"] == "cosine"
    assert cfg["warmup_ratio"] == agent["warmup_ratio"] == 0.1

    rewards = dict(zip(cfg["reward_funcs"], cfg["reward_weights"], strict=True))
    weights = agent["reward"]
    assert rewards.pop("format_reward") == weights["format"]
    if role == "Planner":
        assert cfg["judge_model"] == shared["judge"]
        assert rewards.pop("subquestion_count_reward") == weights["count"]
        assert rewards == {
            "qualifiers_preservation_reward": weights["judge"],
            "entity_boxing_reward": weights["judge"],
            "disambiguation_reward": weights["judge"],
            "decomposition_logic_reward": weights["judge"],
        }
    else:
        assert cfg["template_version"] == "grpo"
        assert rewards == {
            "accuracy_reward": weights["accuracy"],
            "relevance_reward": weights["relevance"],
        }


def test_inspector_stage_requires_exact_match():
    text = "<error_stage>retrieval</error_stage><explanation>Missing</explanation>"
    completions = [text, [{"role": "assistant", "content": text}], "<invalid/>"]
    stages = ["retrieval", "reasoning", "none"]
    assert inspector_rewards.stage_match_reward(completions, stages) == [1, 0, 0]
    with pytest.raises(ValueError):
        inspector_rewards.stage_match_reward([text], ["unknown"])


@pytest.mark.parametrize(
    "stage,counts,expected",
    [
        ("none", [0, 1, 3, 4], [0, 1, 1, 0]),
        ("reasoning", [14, 15, 50, 51], [0, 1, 1, 0]),
    ],
)
def test_inspector_length_limits(stage, counts, expected):
    outputs = [f"<explanation>{'word ' * n}</explanation>" for n in counts]
    labels = [stage] * len(outputs)
    assert inspector_rewards.preferred_length_reward(outputs, labels) == expected


def test_solver_citations_and_answer_are_scored_independently():
    citations = ["[Doc_4], [Doc_2]", "[4,2]", "[Doc_2]", "[3]", "[2,]"]
    outputs = [
        f"<reasoning>See above</reasoning><sources>{ids}</sources>"
        "<answer>Rome!</answer>"
        for ids in citations
    ]
    assert solver_rewards.relevance_reward(
        outputs, supporting_ids=[[2, 4]] * len(outputs), template_version="grpo"
    ) == [1, 1, 0.5, 0, 0]
    outputs += ["<answer>Rome</answer>", "<answer>Rome</answer><answer>Milan</answer>"]
    assert solver_rewards.accuracy_reward(
        outputs, answers=[["rome"]] * len(outputs), template_version="grpo"
    ) == [1, 1, 1, 1, 1, 1, 0]
    assert solver_rewards.format_reward(
        [outputs[0], outputs[-2]], template_version="grpo"
    ) == [1, 0]
