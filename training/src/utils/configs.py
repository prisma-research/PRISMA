import os
import sys
from typing import Any, Dict

from dotenv import load_dotenv
from loguru import logger
import yaml

from src.utils.constants import CFG_DIR

load_dotenv()


def load_config(config_path="default_config") -> Dict[str, Any]:
    # Try both .yaml and .yml extensions
    for ext in [".yaml", ".yml"]:
        full_path = os.path.join(CFG_DIR, f"{config_path}{ext}")
        if os.path.exists(full_path):
            try:
                with open(full_path, "r") as config_file:
                    return yaml.safe_load(config_file)
            except yaml.YAMLError as e:
                logger.error(f"Error parsing config file: {e}")
                return {}

    # If neither extension works
    logger.warning(
        f"Config file not found at {CFG_DIR}/{config_path}.[yaml|yml]. Using default configuration."
    )
    return {}

def get_project_root():
    """Get the project root directory."""
    # Works from any script in src/solver/ or src/utils/
    current = os.path.dirname(os.path.abspath(__file__))
    # Go up from src/utils to project root
    return os.path.dirname(os.path.dirname(current))


def setup_training_env(project_root):
    """Set up common environment variables for training."""
    os.environ['PYTHONPATH'] = f"{project_root}:{os.environ.get('PYTHONPATH', '')}"
    os.environ['VLLM_ATTENTION_BACKEND'] = 'FLASH_ATTN'
    os.environ['VLLM_USE_TRITON_FLASH_ATTN'] = '0'
    if 'PYTORCH_CUDA_ALLOC_CONF' in os.environ:
        del os.environ['PYTORCH_CUDA_ALLOC_CONF']

    # Add project root to sys.path
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
