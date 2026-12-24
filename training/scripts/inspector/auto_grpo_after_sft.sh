#!/usr/bin/env bash
# Optional ms-swift continuation. The released TRL run uses grpo.sh directly.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# An explicit model overrides automatic checkpoint discovery.
for arg in "$@"; do
    case "$arg" in
        --model|--model=*|--help|-h)
            exec bash scripts/inspector/grpo.sh --paper "$@" ;;
    esac
done

checkpoint="$(python - <<'PY'
from pathlib import Path
import json
import sys

root = Path("checkpoints/Qwen3-4B-Instruct-Inspector-SFT")
states = root.rglob("checkpoint-*/trainer_state.json")
for state in sorted(states, key=lambda p: p.stat().st_mtime_ns, reverse=True):
    meta = json.loads(state.read_text())
    if meta.get("global_step", 0) < meta.get("max_steps", 1):
        continue
    checkpoint = state.parent
    if (checkpoint / "config.json").exists() and (
        any(checkpoint.glob("model*.safetensors")) or any(checkpoint.glob("pytorch_model*.bin"))
    ):
        print(checkpoint)
        break
else:
    sys.exit(f"No completed SFT checkpoint in {root}. Supply --model PATH.")
PY
)"
exec bash scripts/inspector/grpo.sh --paper --model "$checkpoint" "$@"
