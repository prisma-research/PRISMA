"""CPU checks for the optional command-line tools."""

import json
from pathlib import Path
import subprocess

import pytest
import yaml

from src.pipeline import test_inspection_v35_vllm as inspection
from src.planner.client import replace_answer_placeholders
from src.qa_scoring import require_complete

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("component", ["planner", "solver", "inspector"])
def test_sft_preview_precedes_gpu_setup(tmp_path, component):
    launcher = "sft_swift.sh" if component == "inspector" else "sft.sh"
    command = ["bash", str(ROOT / "scripts" / component / launcher)]
    preset = yaml.safe_load((ROOT / "cfg" / component / "sft.yaml").read_text())
    preview = subprocess.check_output(
        command + ["--dry-run"], cwd=tmp_path, text=True, timeout=20
    )
    assert json.loads(preview) == preset
    assert preset["eval_strategy"] == "no"
    invalid = subprocess.run(command + ["--typo"], cwd=tmp_path, timeout=10)
    assert invalid.returncode == 2


def test_bridge_substitution():
    query = "Compare [Answer1], [ANSWER_2] and [answer3]"
    assert replace_answer_placeholders(query, ["No", "42", "UK"]) == "Compare No, 42 and UK"
    assert not inspection.uses_rejected_answer(query, ["No", "42", "UK"])
    assert inspection.uses_rejected_answer(query, ["Not found in the documents", "42", "UK"])
    assert replace_answer_placeholders("[Answer1]", ["[Answer2]", "Rome"]) == "[Answer2]"


def test_auto_discovery_and_missing_service(monkeypatch):
    client = inspection.VLLMClient
    monkeypatch.setattr(client, "list_models", lambda self: ["test/model"])
    assert client("http://test.invalid").model_name == "test/model"
    assert not client("http://test.invalid", "wrong").check_health()
    monkeypatch.setattr(client, "list_models", lambda self: [])
    with pytest.raises(RuntimeError, match="No model"):
        client("http://test.invalid")


def test_incomplete_run_has_no_metrics(tmp_path):
    rows = [{"id": 0, "em_score": 0.0}, {"id": 1, "error": "timeout"}]
    with pytest.raises(RuntimeError, match="1/2 requests failed"):
        require_complete(rows, tmp_path)
    assert json.loads((tmp_path / "failed_requests.json").read_text()) == rows[1:]


def test_inference_only_presets_disable_both_judge_modes():
    for name in ("eval_inference_only", "eval_sft_80"):
        cfg = yaml.safe_load((ROOT / "cfg/planner" / f"{name}.yaml").read_text())
        assert cfg["use_judge"] is cfg["use_batch_judge"] is False
