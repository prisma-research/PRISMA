#!/usr/bin/env python3
"""Start Planner GRPO training using the shared launcher."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.train.grpo_trainer import launch


if __name__ == "__main__":
    launch("Planner")
