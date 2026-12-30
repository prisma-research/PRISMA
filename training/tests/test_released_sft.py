"""Offline tests for the Inspector warm start using synthetic data only."""

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

from scripts.inspector import sft_released as sft


def example():
    return {
        "messages": [
            {"role": "system", "content": "Audit."},
            {"role": "user", "content": "Candidate answer."},
            {
                "role": "assistant",
                "content": "<error_stage>none</error_stage><explanation>OK</explanation>",
            },
        ]
    }


def test_released_sft_dry_run(tmp_path):
    script = Path(sft.__file__).resolve()
    command = [sys.executable, str(script), "--dry-run"]
    cfg = json.loads(subprocess.check_output(command, cwd=tmp_path))
    assert cfg["examples"] == 4937 and cfg["num_train_epochs"] == 2
    assert cfg["checkpoint"] == "checkpoint-617"
    assert cfg["gradient_accumulation_steps"] == 16 and cfg["max_length"] == 4096
    assert cfg["learning_rate"] == 1e-5 and not cfg["inputs_checked"]
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    data = tmp_path / "sft.jsonl"
    output = tmp_path / "new"
    data.write_text((json.dumps(example()) + "\n") * 4937)
    command += [
        "--model",
        str(base),
        "--dataset",
        str(data),
        "--output-dir",
        str(output),
    ]
    assert json.loads(subprocess.check_output(command, cwd=tmp_path))["inputs_checked"]
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        sft.validate_paths(base, data, output)
    data.write_text(json.dumps(example()))
    with pytest.raises(ValueError, match="4937"):
        sft.validate_paths(base, data, tmp_path / "fresh")


def test_update_boundaries(monkeypatch):
    monkeypatch.setattr(random, "shuffle", lambda _: None)
    schedule = list(sft.batches(list(range(4937))))
    assert [i for i, (start, _, _) in enumerate(schedule) if start] == [0, 4937]
    assert sum(update for _, _, update in schedule) == 617
    assert schedule[4943] == (False, 6, True)
    assert not schedule[-1][-1]


class ToyTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "prompt" if add_generation_prompt else "promptXYZ"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": list(map(ord, text))}


def test_prompt_mask_and_target_preservation(tmp_path):
    data = tmp_path / "sft.jsonl"
    data.write_text(json.dumps(example()))
    ids, labels = sft.build_examples(ToyTokenizer(), data, 5)[0]
    assert ids == list(map(ord, "ptXYZ"))
    assert labels == [-100, -100] + list(map(ord, "XYZ"))
    with pytest.raises(ValueError, match="context"):
        sft.build_examples(ToyTokenizer(), data, 3)


def test_invalid_target_or_role(tmp_path):
    data = tmp_path / "sft.jsonl"
    row = example()
    row["messages"][-1]["content"] = "unstructured reply"
    data.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="target"):
        list(sft.read_messages(data))
    row["messages"][-1]["role"] = "user"
    data.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="assistant"):
        list(sft.read_messages(data))
