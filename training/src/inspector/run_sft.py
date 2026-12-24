#!/usr/bin/env python3
"""Run the inspector ms-swift SFT preset."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.train.sft_trainer import run_sft


def main():
    return run_sft("inspector", str(ROOT))


if __name__ == "__main__":
    main()
