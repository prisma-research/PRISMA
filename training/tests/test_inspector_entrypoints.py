"""Check Inspector training launcher defaults."""

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def config(script, *args):
    return json.loads(
        subprocess.check_output(
            ["bash", f"scripts/inspector/{script}.sh", *args, "--dry-run"],
            cwd=ROOT,
            timeout=30,
        )
    )


def test_inspector_launchers():
    sft, grpo = config("sft"), config("grpo")
    assert sft["optimizer_steps"] == 617
    assert sft["examples"] == 4937
    assert sft["learning_rate"] == 1e-5
    assert grpo["reward_funcs"] == ["stage_match_reward"]
    assert grpo["learning_rate"] == 3e-6
    assert grpo["max_steps"] == 200
    assert grpo["max_none"] == 900
    assert grpo["expected_prompts"] == 2642
    assert grpo["generation_batch_size"] == 32
    assert grpo["generation_batch_size"] * grpo["max_steps"] == 6400
    assert len(config("grpo", "--paper")["reward_funcs"]) == 3
