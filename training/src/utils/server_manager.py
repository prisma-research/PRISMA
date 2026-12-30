"""
Server lifecycle management utilities.

This module provides functions for checking, launching, and managing
model servers (vLLM/swift deploy and FastAPI retriever).
"""

import os
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional

import requests

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.planner.server import build_deploy_command


def check_vllm_server_ready(port: int, timeout: int = 5) -> bool:
    """
    Check if a vLLM server is ready at given port.

    Args:
        port: The port to check
        timeout: Request timeout in seconds

    Returns:
        True if server is responding, False otherwise
    """
    try:
        resp = requests.get(f"http://localhost:{port}/v1/models", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def check_retriever_server_ready(port: int, timeout: int = 5) -> bool:
    """
    Check if retriever server is ready at given port.

    Args:
        port: The port to check
        timeout: Request timeout in seconds

    Returns:
        True if server is responding, False otherwise
    """
    try:
        resp = requests.get(f"http://localhost:{port}/health", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def wait_for_server(
    port: int,
    check_fn: Callable[[int], bool],
    name: str,
    timeout: int = 300,
    interval: int = 2,
) -> bool:
    """
    Wait for a server to become ready.

    Args:
        port: The port to check
        check_fn: Function to check server readiness
        name: Server name for logging
        timeout: Maximum wait time in seconds
        interval: Check interval in seconds

    Returns:
        True if server became ready, False if timeout
    """
    print(f"  Waiting for {name} (port {port})...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        if check_fn(port):
            print(" Ready!")
            return True
        time.sleep(interval)
        print(".", end="", flush=True)
    print(" TIMEOUT")
    return False


def launch_vllm_server(
    config: Dict,
    log_file: str,
    cuda_devices: Optional[str] = None,
) -> subprocess.Popen:
    """
    Launch a vLLM server using swift deploy.

    Args:
        config: Server configuration dict (model, port, vllm settings, etc.)
        log_file: Log file name (will be created in logs/ directory)
        cuda_devices: CUDA_VISIBLE_DEVICES value (optional)

    Returns:
        subprocess.Popen object for the launched server
    """
    cmd = build_deploy_command(config)

    env = os.environ.copy()
    env["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    env["VLLM_USE_TRITON_FLASH_ATTN"] = "0"
    env["USE_HF"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    if cuda_devices:
        env["CUDA_VISIBLE_DEVICES"] = cuda_devices

    # Ensure logs directory exists
    logs_dir = os.path.join(project_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    log_path = os.path.join(logs_dir, log_file)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=project_root,
            start_new_session=True,  # Detach from parent
        )

    print(f"  Started with PID {proc.pid}, logging to {log_path}")
    return proc


def launch_retriever_server(
    port: int = 8010,
    device: str = "cpu",
    log_file: str = "retriever_server.log",
    config: str = "retriever/config",
) -> subprocess.Popen:
    """
    Launch the retriever FastAPI server.

    Args:
        port: Server port
        device: Device for encoder (cpu/cuda)
        log_file: Log file name

    Returns:
        subprocess.Popen object for the launched server
    """
    cmd = [
        sys.executable, "-u", "src/retriever/server.py",
        "--port", str(port),
        "--device", device,
        "--config", config,
    ]

    # Ensure logs directory exists
    logs_dir = os.path.join(project_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    log_path = os.path.join(logs_dir, log_file)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=project_root,
            start_new_session=True,
        )

    print(f"  Started with PID {proc.pid}, logging to {log_path}")
    return proc


def ensure_servers_running(config: Dict) -> List[subprocess.Popen]:
    """
    Launch required servers based on config if not already running.

    Reads server configuration from config dict:
    - server_launch.enabled: Whether to auto-launch servers
    - server_launch.retriever: Retriever server config
    - server_launch.judge: Judge model server config
    - server_launch.planner_defaults: Default settings for planner servers
    - planners: Dict of planner configs with launch settings

    Args:
        config: Configuration dictionary

    Returns:
        List of launched subprocess.Popen objects
    """
    processes = []
    server_config = config.get("server_launch", {})

    if not server_config.get("enabled", True):
        print("Server auto-launch disabled in config")
        return processes

    # 1. Retriever server
    retriever_cfg = server_config.get("retriever", {})
    retriever_port = retriever_cfg.get("port", 8010)
    if not check_retriever_server_ready(retriever_port):
        print(f"[1] Launching Retriever Server (port {retriever_port})...")
        proc = launch_retriever_server(
            port=retriever_port,
            device=retriever_cfg.get("device", "cpu"),
            config=retriever_cfg.get("config", "retriever/config"),
        )
        processes.append(proc)
        if not wait_for_server(retriever_port, check_retriever_server_ready, "Retriever", timeout=300):
            cleanup_servers(processes)
            raise RuntimeError(f"Retriever failed to start on port {retriever_port}")
    else:
        print(f"[1] Retriever Server already running (port {retriever_port})")

    # 2. Judge server (if configured)
    judge_cfg = server_config.get("judge", {})
    if judge_cfg and judge_cfg.get("model"):
        judge_port = judge_cfg.get("port", 8000)
        if not check_vllm_server_ready(judge_port):
            print(f"[2] Launching Judge Server (port {judge_port})...")
            proc = launch_vllm_server(
                config=judge_cfg,
                log_file="judge_server.log",
                cuda_devices=judge_cfg.get("cuda_devices"),
            )
            processes.append(proc)
            if not wait_for_server(judge_port, check_vllm_server_ready, "Judge", timeout=300):
                print(f"  WARNING: Judge server may not be ready")
        else:
            print(f"[2] Judge Server already running (port {judge_port})")

    # 3. Planner servers (sequential launch for GPU memory)
    planners = config.get("planners", {})
    planner_defaults = server_config.get("planner_defaults", {})

    for idx, (name, planner_cfg) in enumerate(planners.items(), start=3):
        port = planner_cfg.get("port")
        if not port:
            print(f"[{idx}] Skipping {name} Planner (no port configured)")
            continue

        if not check_vllm_server_ready(port):
            print(f"[{idx}] Launching {name} Planner (port {port})...")
            # Merge planner config with defaults
            launch_cfg = {**planner_defaults, **planner_cfg}
            proc = launch_vllm_server(
                config=launch_cfg,
                log_file=f"{name}_planner_server.log",
                cuda_devices=planner_cfg.get("cuda_devices"),
            )
            processes.append(proc)
            # Wait before launching next (sequential for GPU memory)
            if not wait_for_server(port, check_vllm_server_ready, f"{name} Planner", timeout=300):
                print(f"  WARNING: {name} Planner server may not be ready")
        else:
            print(f"[{idx}] {name} Planner already running (port {port})")

    return processes


def cleanup_servers(processes: List[subprocess.Popen]):
    """
    Terminate launched server processes.

    Args:
        processes: List of subprocess.Popen objects to terminate
    """
    for proc in processes:
        if proc.poll() is None:  # Still running
            print(f"  Terminating PID {proc.pid}...")
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print(f"  Force killing PID {proc.pid}...")
                proc.kill()
