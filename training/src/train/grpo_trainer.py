"""Shared entry point for PRISMA's ms-swift GRPO jobs."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _read_preset(name: str) -> tuple[Path, dict]:
    """Accept a preset name or a YAML file path relative to training/."""
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if not path.is_absolute() and path.parts[0] != "cfg":
        path = ROOT / "cfg" / path
    path = path.resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("rlhf_type") != "grpo":
        raise ValueError(f"Expected a GRPO configuration in {path}")
    if len(config["reward_funcs"]) != len(config["reward_weights"]):
        raise ValueError("Specify one weight per reward")
    return path, config


def _select_gpus(count: int) -> None:
    """Use the first requested devices in the caller's CUDA visibility mask."""
    if not isinstance(count, int) or count < 1:
        raise ValueError("num_gpus must be positive")
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = (
        [str(i) for i in range(count)]
        if mask is None
        else [part.strip() for part in mask.split(",")][:count]
    )
    if (
        len(devices) != count
        or len(set(devices)) != count
        or any(d in ("", "-1") for d in devices)
    ):
        raise ValueError(f"Select {count} distinct GPUs with CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)


def _reward_map(role: str, config: dict) -> dict:
    """Resolve functions only inside a training worker."""
    module = importlib.import_module(f"src.eval.rewards.{role.lower()}_rewards")
    for key in ("batch_reward_workers", "judge_model", "template_version"):
        if key in config:
            getattr(module, f"set_{key}")(config.pop(key))
    retriever = config.pop("retriever_server", None)
    if retriever:
        os.environ.setdefault("RETRIEVER_SERVER_URL", retriever["url"])
    funcs = {}
    for name in config["reward_funcs"]:
        if name == "retrieval_recall_reward":
            from src.eval.rewards.retriever_rewards import retrieval_recall_reward

            funcs[name] = retrieval_recall_reward
        else:
            funcs[name] = getattr(module, name)
    return funcs


class GRPOTrainer:
    """Prepare a role's reward functions and invoke ms-swift in this process."""

    def __init__(self, config_name: str, reward_func_map: dict, project_root=None):
        self.config_name = config_name
        self.reward_func_map = reward_func_map
        self.project_root = str(project_root or ROOT)

    def prepare_reward_functions(self, config: dict) -> dict:
        config = dict(config)
        config["reward_funcs"] = [
            self.reward_func_map[name] for name in config["reward_funcs"]
        ]
        if isinstance(config["dataset"], str):
            config["dataset"] = [config["dataset"]]
        config.pop("num_gpus", None)
        return config

    def run(self, config: dict | None = None):
        from src.utils import setup_training_env

        setup_training_env(self.project_root)
        if config is None:
            _, config = _read_preset(self.config_name)
            role = Path(self.config_name).parent.name.capitalize()
            _reward_map(role, config)
        from swift.llm.train.rlhf import RLHFArguments, rlhf_main

        args = RLHFArguments(**self.prepare_reward_functions(config))
        return rlhf_main(args)


def launch(role: str) -> None:
    """Dispatch a single-node job, or report settings without loading any models."""
    script = Path(sys.argv[0]).resolve()
    os.chdir(ROOT)
    preset = f"{role.lower()}/grpo"
    if role == "Inspector":
        preset = "inspector/grpo_paper"
    parser = argparse.ArgumentParser(description=f"PRISMA {role} GRPO training")
    if role == "Inspector":
        parser.add_argument("--paper", action="store_true", help="Use arXiv v3 rewards")
    parser.add_argument("--config", default=preset, help="Preset under cfg/ or YAML path")
    parser.add_argument("--model", help="Override the initial model or local checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Print settings and exit")
    args = parser.parse_args()
    path, config = _read_preset(args.config)
    if args.model:
        config["model"] = args.model
    count = config["num_gpus"]
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return

    _select_gpus(count)
    if path == ROOT / "cfg" / f"{preset}.yaml":
        from src.train.paper_data import validate_input

        validate_input(role, ROOT / config["dataset"])
    if "LOCAL_RANK" not in os.environ:
        # Use torchrun for a single worker too, so DeepSpeed sees a rank and port.
        port = os.environ.get("MASTER_PORT", "29504")
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={count}",
                f"--master-port={port}",
                str(script),
                *sys.argv[1:],
            ],
        )
    if int(os.getenv("WORLD_SIZE", "1")) != count:
        raise ValueError(f"{role} preset requires {count} training processes")
    rewards = _reward_map(role, config)
    GRPOTrainer(args.config, rewards).run(config)
