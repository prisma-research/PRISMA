#!/usr/bin/env python3
"""
Planner Evaluation Entry Point.

This script runs the planner evaluation using the general Evaluator class.

Usage:
    python src/planner/run_eval.py                                    # Uses default config
    python src/planner/run_eval.py --config planner/eval_base  # Uses local judge
"""

import os
import sys
import argparse

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.eval.planner_eval import PlannerEvaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Planner Evaluation")
    parser.add_argument(
        "--config",
        type=str,
        default="planner/eval",
        help="Config file name (without .yaml extension). Default: planner/eval"
    )
    return parser.parse_args()


def main():
    """Run planner evaluation."""
    args = parse_args()

    evaluator = PlannerEvaluator(
        config_name=args.config,
        project_root=project_root
    )
    return evaluator.run()


if __name__ == '__main__':
    main()
