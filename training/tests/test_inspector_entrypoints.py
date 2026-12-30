"""Check Inspector training launcher defaults and GRPO data conversion."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.inspector.convert_to_grpo_format import convert_sample
from scripts.inspector.grpo_released import select_prompts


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
    assert sorted(p.name for p in (ROOT / "cfg/inspector").glob("grpo*.yaml")) == [
        "grpo.yaml"
    ]


def test_convert_to_grpo_format_compatible_with_released_selector(tmp_path):
    raw = tmp_path / "audited.jsonl"
    out = tmp_path / "grpo.jsonl"
    records = [
        {
            "id": "r1_err",
            "phase": "ref1",
            "prompt": "Audit context.",
            "context": "Subquestion and docs",
            "error_stage": "retrieval",
        },
        {
            "id": "r2_none",
            "type": "reasoning_inspector",
            "prompt": "Audit reasoning.",
            "context": "Draft answer and docs",
            "error_stage": "none",
        },
        {
            "prompt": "Audit reasoning.",
            "context": "Draft answer and docs",
            "error_stage": "extraction",
        },
    ]
    raw.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    subprocess.check_call(
        [
            sys.executable,
            "scripts/inspector/convert_to_grpo_format.py",
            "--input",
            str(raw),
            "--output",
            str(out),
        ],
        cwd=ROOT,
        timeout=30,
    )
    selected = select_prompts(out, max_none=1, expected_prompts=3)
    assert [row["id"] for row in selected] == ["r1_err", "r2_none", "sample_000003"]
    assert [row["phase"] for row in selected] == ["ref1", "ref2", "ref2"]


def test_convert_sample_rejects_mismatched_phase_and_stage():
    with pytest.raises(ValueError, match="incompatible"):
        convert_sample(
            {
                "id": "bad_1",
                "phase": "ref1",
                "prompt": "Audit context.",
                "context": "Docs",
                "error_stage": "reasoning",
            }
        )
