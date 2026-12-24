#!/usr/bin/env python3
"""Run the released Inspector by default, or the arXiv v3 reference via --paper."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    if "--paper" in sys.argv[1:] or any(
        arg == "--config" or arg.startswith("--config=") for arg in sys.argv[1:]
    ):
        from src.train.grpo_trainer import launch

        launch("Inspector")
        return

    from scripts.inspector.grpo_released import main as run_released

    run_released()


if __name__ == "__main__":
    main()
