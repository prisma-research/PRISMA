"""Run Inspector GRPO from an explicit local SFT checkpoint and audited JSONL."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "cfg/inspector/grpo.yaml"

# Load the original reward without importing the separate evaluation stack.
spec = importlib.util.spec_from_file_location(
    "inspector_stage_reward", ROOT / "src/eval/rewards/inspector_stage_reward.py"
)
reward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reward)


def select_prompts(path: Path, max_none: int, expected_prompts: int) -> list[dict]:
    """Keep all errors and the first no-error rows in ascending string ID order."""
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            prefix = f"{path}:{number}"
            if not isinstance(row, dict):
                raise ValueError(f"{prefix}: expected an object")
            key, phase, stage = (
                row.get("id"),
                row.get("phase"),
                row.get("gold_error_stage"),
            )
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"{prefix}: expected a unique nonempty string id")
            if not isinstance(phase, str) or phase not in reward.VALID:
                raise ValueError(f"{prefix}: unknown phase")
            if not isinstance(stage, str) or stage not in reward.VALID[phase]:
                raise ValueError(f"{prefix}: invalid gold_error_stage for {phase}")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 2:
                raise ValueError(f"{prefix}: expected system and user messages")
            for msg, role in zip(messages, ("system", "user")):
                if (
                    not isinstance(msg, dict)
                    or msg.get("role") != role
                    or not isinstance(msg.get("content"), str)
                    or not msg["content"].strip()
                ):
                    raise ValueError(f"{prefix}: invalid {role} message")
            rows[key] = row

    selected = []
    kept_none = 0
    for key in sorted(rows):
        row = rows[key]
        if row["gold_error_stage"] == "none":
            if kept_none >= max_none:
                continue
            kept_none += 1
        selected.append(row)
    if len(selected) != expected_prompts or kept_none != max_none:
        raise ValueError(
            f"Expected {expected_prompts} prompts including {max_none} no-error "
            f"examples after selection, got {len(selected)} including {kept_none}"
        )
    return selected


def train(model: Path, output: Path, rows: list[dict], settings: dict) -> None:
    """Run a single local worker with full-parameter updates."""
    if not (model / "config.json").is_file() or not any(
        model.glob("model*.safetensors")
    ):
        raise ValueError("Supply a local SFT checkpoint with config.json and weights")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The released profile requires one worker")
    # Restrict the process before importing CUDA, respecting the caller's mask.
    os.environ["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(
        ","
    )[0]
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one visible CUDA device")
    dataset = Dataset.from_dict(
        {
            "prompt": [row["messages"] for row in rows],
            "gold_error_stage": [row["gold_error_stage"] for row in rows],
            "phase": [row["phase"] for row in rows],
        }
    )
    output.mkdir(parents=True, exist_ok=False)
    trainer = GRPOTrainer(
        model=str(model.resolve()),
        reward_funcs=[reward.stage_match_reward],
        args=GRPOConfig(output_dir=str(output), **settings),
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(str(output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the released settings"
    )
    mode.add_argument(
        "--check-data", action="store_true", help="Validate rows without training"
    )
    parser.add_argument("--dataset", type=Path, help="Audited Inspector training JSONL")
    parser.add_argument(
        "--model", type=Path, help="Local Inspector SFT checkpoint directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "checkpoints/Inspector-GRPO-200"
    )
    args = parser.parse_args()
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    if args.dataset is None:
        parser.error("--dataset is required")
    if not args.check_data and args.model is None:
        parser.error("--model must point to a local Inspector SFT checkpoint")
    if settings.pop("num_gpus") != 1 or settings.pop("reward_funcs") != [
        "stage_match_reward"
    ]:
        parser.error("The released profile uses one GPU and stage_match_reward")
    try:
        rows = select_prompts(
            args.dataset, settings.pop("max_none"), settings.pop("expected_prompts")
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.check_data:
        count_none = sum(row["gold_error_stage"] == "none" for row in rows)
        print(
            json.dumps(
                {
                    "prompts": len(rows),
                    "none": count_none,
                    "errors": len(rows) - count_none,
                }
            )
        )
        return
    train(args.model, args.output_dir, rows, settings)


if __name__ == "__main__":
    main()
