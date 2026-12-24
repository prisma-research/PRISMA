#!/usr/bin/env python3
"""
Solver Evaluation Entry Point.

This script runs the solver evaluation using SolverEvaluator.
"""

import argparse
import os
import sys

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.eval import SolverEvaluator  # noqa: E402


def main(config_name: str = "solver/eval"):
    """Run solver evaluation for a preset under cfg/."""
    evaluator = SolverEvaluator(config_name=config_name, project_root=project_root)
    return evaluator.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a Solver preset")
    parser.add_argument("--config", default="solver/eval", help="Preset name under cfg/")
    main(parser.parse_args().config)
