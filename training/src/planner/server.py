#!/usr/bin/env python3
"""
Planner Server - Swift deploy wrapper with config support.

This server wraps swift deploy to serve the planner model,
loading configuration from YAML files.

Usage:
    python src/planner/server.py
    python src/planner/server.py --config planner/server
    python src/planner/server.py --port 8001 --model Qwen/Qwen3-4B-Instruct-2507
"""

import argparse
import os
import subprocess
import sys

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.utils import load_config


def build_deploy_command(config: dict) -> list:
    """
    Build the swift deploy command from config.

    Args:
        config: Configuration dictionary with:
            - model_path: (optional) Full path to model checkpoint
            - model: Model name (used if model_path not provided)

    Returns:
        List of command arguments
    """
    cmd = ["swift", "deploy"]

    # Model path - prefer model_path if provided, otherwise use model
    model = config.get("model_path") or config.get("model")
    if model:
        # Make relative paths absolute
        if not model.startswith("/") and not model.startswith("Qwen"):
            model = os.path.join(project_root, model)
        cmd.extend(["--model", model])

    # Server settings
    if config.get("port"):
        cmd.extend(["--port", str(config["port"])])
    if config.get("host"):
        cmd.extend(["--host", config["host"]])

    # Inference backend
    if config.get("infer_backend"):
        cmd.extend(["--infer_backend", config["infer_backend"]])

    # Model settings
    if config.get("torch_dtype"):
        cmd.extend(["--torch_dtype", config["torch_dtype"]])
    if config.get("use_hf"):
        cmd.extend(["--use_hf", str(config["use_hf"])])

    # vLLM settings
    if config.get("vllm_tensor_parallel_size"):
        cmd.extend(["--vllm_tensor_parallel_size", str(config["vllm_tensor_parallel_size"])])
    if config.get("vllm_max_model_len"):
        cmd.extend(["--vllm_max_model_len", str(config["vllm_max_model_len"])])
    if config.get("vllm_max_num_seqs"):
        cmd.extend(["--vllm_max_num_seqs", str(config["vllm_max_num_seqs"])])
    if config.get("vllm_gpu_memory_utilization"):
        cmd.extend(["--vllm_gpu_memory_utilization", str(config["vllm_gpu_memory_utilization"])])
    if config.get("vllm_enable_prefix_caching"):
        cmd.extend(["--vllm_enable_prefix_caching", str(config["vllm_enable_prefix_caching"])])

    return cmd


def main():
    parser = argparse.ArgumentParser(description="Planner Server")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="planner/server",
        help="Config file name (without .yaml extension)"
    )
    parser.add_argument("--port", type=int, help="Override server port")
    parser.add_argument("--model", type=str, help="Override model path")
    parser.add_argument("--cuda-devices", type=str, help="Override CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if not config:
        print(f"Error: Could not load config '{args.config}'")
        sys.exit(1)

    # Override with command line args
    if args.port:
        config["port"] = args.port
    if args.model:
        config["model"] = args.model

    # Set CUDA_VISIBLE_DEVICES
    cuda_devices = args.cuda_devices or config.get("cuda_visible_devices")
    if cuda_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_devices)

    # Set environment variables
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["VLLM_USE_TRITON_FLASH_ATTN"] = "0"
    os.environ["USE_HF"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"

    # Build and run command
    cmd = build_deploy_command(config)

    print("=" * 60)
    print("Starting Planner Server")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Model: {config.get('model')}")
    print(f"Port: {config.get('port')}")
    print(f"CUDA devices: {os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}")
    print(f"Command: {' '.join(cmd)}")
    print("=" * 60)

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running swift deploy: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nServer stopped by user")
        sys.exit(0)


if __name__ == "__main__":
    main()
