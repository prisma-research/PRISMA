"""Check the model manifest and weight verifier without downloading models."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import check_weights


def test_checkpoint_manifest():
    manifest = Path(check_weights.__file__).with_name("checkpoints.json")
    spec = json.loads(manifest.read_bytes())
    release = spec["public_release"]
    assert release["repo"] == "Ameame1002/PRISMA"
    weights = release["sha256"]
    metadata = release["metadata_sha256"]
    assert len(weights) == 5
    assert len(metadata) == 25
    assert weights.keys().isdisjoint(metadata)
    assert {Path(name).parent for name in weights} == {
        Path(f"PRISMA-{role}-Qwen3-4B") for role in ("Planner", "Solver", "Inspector")
    }
    for digest in (*weights.values(), *metadata.values()):
        assert len(digest) == 64
        int(digest, 16)


def test_metadata_verification(tmp_path):
    path = tmp_path / "tokenizer_config.json"
    spec = {path.name: sha256(b"{}").hexdigest()}
    with pytest.raises(ValueError, match="Missing"):
        check_weights.verify_metadata(tmp_path, spec)
    path.write_bytes(b"{}")
    assert check_weights.verify_metadata(tmp_path, spec) == 1
    path.write_bytes(b'{"padding_side":"right"}')
    with pytest.raises(ValueError, match="changed"):
        check_weights.verify_metadata(tmp_path, spec)


def test_weight_tool_detects_changed_and_extra_tensors(tmp_path):
    path = tmp_path / "role/model.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"example")
    spec = {"role/model.safetensors": sha256(b"example").hexdigest()}
    assert check_weights.verify(tmp_path, spec) == spec
    path.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Different"):
        check_weights.verify(tmp_path, spec)
    path.write_bytes(b"example")
    path.with_name("extra.safetensors").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        check_weights.verify(tmp_path, spec)
