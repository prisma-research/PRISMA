#!/usr/bin/env python3
"""
Common utility functions for training scripts.
"""

import os
import sys


def get_project_root():
    """Get the project root directory."""
    current = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(current))


def setup_training_env(project_root):
    """Set up common environment variables for training."""
    os.environ['PYTHONPATH'] = f"{project_root}:{os.environ.get('PYTHONPATH', '')}"
    os.environ['VLLM_ATTENTION_BACKEND'] = 'FLASH_ATTN'
    os.environ['VLLM_USE_TRITON_FLASH_ATTN'] = '0'
    if 'PYTORCH_CUDA_ALLOC_CONF' in os.environ:
        del os.environ['PYTORCH_CUDA_ALLOC_CONF']

    if project_root not in sys.path:
        sys.path.insert(0, project_root)
