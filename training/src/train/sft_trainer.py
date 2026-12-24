"""
General SFT Trainer for Prisma.

This module provides a reusable SFT training class that can be used for
training different components (solver, planner, etc.) with different configs.
"""

import argparse
import json
import os
import sys


class SFTTrainer:
    """
    General SFT trainer that handles environment setup, config loading, and training.

    This class encapsulates the SFT training logic and can be reused for different
    components by providing different configs.
    """

    def __init__(self, config_name: str, project_root: str = None):
        """
        Initialize SFT trainer.

        Args:
            config_name: Name of the config file (without .yaml extension)
            project_root: Path to project root (auto-detected if not provided)
        """
        self.config_name = config_name

        # Auto-detect project root if not provided
        if project_root is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.project_root = os.path.dirname(os.path.dirname(script_dir))
        else:
            self.project_root = project_root

    def setup_environment(self):
        """Set up training environment variables and paths."""
        from src.utils import setup_training_env
        setup_training_env(self.project_root)

    def load_config(self):
        """Load training configuration from YAML file."""
        from src.utils import load_config
        config = load_config(self.config_name)
        if not config:
            raise ValueError(f"Failed to load config: {self.config_name}")
        return config

    def run(self):
        """
        Run SFT training.

        Returns:
            Training result from sft_main
        """
        # Setup environment
        self.setup_environment()

        # Load config
        config = self.load_config()

        # Import Swift SFT
        from swift.llm import sft_main, TrainArguments

        # Create TrainArguments directly from config
        args = TrainArguments(**config)

        # Run training
        try:
            result = sft_main(args)
            return result
        except KeyboardInterrupt:
            sys.exit(130)
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise


def run_sft(component: str, project_root: str):
    """Validate the CLI before importing the training backend."""
    parser = argparse.ArgumentParser(description=f"{component} supervised training")
    parser.add_argument("--dry-run", action="store_true", help="Print the SFT preset and exit")
    args = parser.parse_args()
    trainer = SFTTrainer(f"{component}/sft", project_root)
    if args.dry_run:
        print(json.dumps(trainer.load_config(), indent=2))
        return
    return trainer.run()
