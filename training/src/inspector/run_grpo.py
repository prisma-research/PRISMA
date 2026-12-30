#!/usr/bin/env python3
"""Run the released 200-step Inspector GRPO procedure."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    from scripts.inspector.grpo_released import main as run_released

    run_released()


if __name__ == "__main__":
    main()
