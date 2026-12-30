#!/usr/bin/env python3
"""
Retry failed planner inference cases.

This script identifies samples where planner inference failed (empty subquestions)
and reruns them with reduced concurrency and retry logic.

Usage:
    python src/retriever/retry_failures.py \
        --output-dir "$RUN_DIR" \
        --planner grpo \
        --dataset musique
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any

import requests
from tqdm import tqdm

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.retriever.run_eval import (
    PLANNERS,
    PLANNER_SYSTEM_PROMPT,
    parse_planner_output,
    format_score,
    check_server_ready,
)


def load_planner_outputs(output_dir: str, planner: str, dataset: str) -> List[Dict]:
    """Load existing planner outputs from new structure: {output_dir}/{planner}/{dataset}/planner.jsonl"""
    path = os.path.join(output_dir, planner, dataset, 'planner.jsonl')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Planner outputs not found: {path}")

    outputs = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                outputs.append(json.loads(line))
    return outputs


def save_planner_outputs(outputs: List[Dict], output_dir: str, planner: str, dataset: str):
    """Save updated planner outputs to new structure: {output_dir}/{planner}/{dataset}/planner.jsonl"""
    path = os.path.join(output_dir, planner, dataset, 'planner.jsonl')

    # Backup original
    backup_path = path + '.backup'
    if os.path.exists(path) and not os.path.exists(backup_path):
        os.rename(path, backup_path)

    with open(path, 'w') as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')

    print(f"Saved updated outputs to: {path}")


def identify_failures(outputs: List[Dict]) -> List[int]:
    """Identify indices of failed planner outputs (empty subquestions)."""
    failures = []
    for i, o in enumerate(outputs):
        if not o.get('subquestions'):
            failures.append(i)
    return failures


def retry_planner_inference(
    outputs: List[Dict],
    failure_indices: List[int],
    planner_name: str,
    max_workers: int = 4,
    max_retries: int = 5,
    base_delay: float = 3.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
) -> List[Dict]:
    """
    Retry planner inference for failed samples.

    Args:
        outputs: Full list of planner outputs
        failure_indices: Indices of samples to retry
        planner_name: Name of planner to use
        max_workers: Number of concurrent workers (reduced from normal)
        max_retries: Maximum retry attempts per sample
        base_delay: Initial delay between retries
        max_delay: Maximum delay between retries
        backoff_factor: Exponential backoff multiplier
    """
    config = PLANNERS[planner_name]
    port = config["port"]
    base_url = f"http://localhost:{port}/v1"

    if not check_server_ready(port):
        raise RuntimeError(f"Planner server not ready at port {port}")

    def process_single(idx: int) -> tuple:
        question = outputs[idx]['question']

        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"<question>{question}</question>"}
        ]

        response = ""
        last_error = None

        # Retry loop with exponential backoff
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": config["model"],
                        "messages": messages,
                        "max_tokens": 512,
                        "temperature": 0.7,
                        "top_p": 0.9,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                response = resp.json()['choices'][0]['message']['content']

                # Check if response is valid
                reasoning, subquestions = parse_planner_output(response)
                if subquestions:
                    break  # Success
                else:
                    # Got response but no subquestions parsed - still retry
                    last_error = "Empty subquestions in response"
                    if attempt < max_retries:
                        delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                        time.sleep(delay)

            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                    time.sleep(delay)
                else:
                    print(f"Failed idx {idx} after {max_retries + 1} attempts: {e}")

        reasoning, subquestions = parse_planner_output(response)

        return idx, {
            'question': question,
            'response': response,
            'reasoning': reasoning,
            'subquestions': subquestions,
            'format_score': format_score(response),
        }

    print(f"Retrying {len(failure_indices)} failed samples with {max_workers} workers...")
    print(f"Retry config: max_retries={max_retries}, base_delay={base_delay}s, backoff={backoff_factor}x")

    success_count = 0
    updated_outputs = list(outputs)  # Copy

    with ThreadPoolExecutor(max_workers=max_workers) as solver:
        futures = {solver.submit(process_single, idx): idx for idx in failure_indices}

        with tqdm(total=len(failure_indices), desc="Retrying") as pbar:
            for future in as_completed(futures):
                idx, result = future.result()
                updated_outputs[idx] = result
                if result['subquestions']:
                    success_count += 1
                pbar.update(1)

    print(f"\nRetry complete: {success_count}/{len(failure_indices)} recovered")

    return updated_outputs


def main():
    parser = argparse.ArgumentParser(description="Retry failed planner inference")
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        required=True,
        help="Path to evaluation output directory"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        required=True,
        choices=['musique', 'hotpotqa', 'two_wiki', 'singlehop'],
        help="Dataset name"
    )
    parser.add_argument(
        "--planner", "-p",
        type=str,
        required=True,
        choices=['base', 'ckpt133'],
        help="Planner name"
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        help="Number of concurrent workers (default: 4)"
    )
    parser.add_argument(
        "--max-retries", "-r",
        type=int,
        default=5,
        help="Maximum retry attempts per sample (default: 5)"
    )
    args = parser.parse_args()

    # Load existing outputs
    print(f"Loading existing planner outputs...")
    outputs = load_planner_outputs(args.output_dir, args.planner, args.dataset)
    print(f"Loaded {len(outputs)} samples")

    # Identify failures
    failures = identify_failures(outputs)
    print(f"Found {len(failures)} failures ({len(failures)/len(outputs)*100:.1f}%)")

    if not failures:
        print("No failures to retry!")
        return 0

    # Retry failures
    updated_outputs = retry_planner_inference(
        outputs,
        failures,
        args.planner,
        max_workers=args.workers,
        max_retries=args.max_retries,
    )

    # Check remaining failures
    remaining_failures = identify_failures(updated_outputs)
    print(f"Remaining failures: {len(remaining_failures)} ({len(remaining_failures)/len(outputs)*100:.1f}%)")

    # Save updated outputs
    save_planner_outputs(updated_outputs, args.output_dir, args.planner, args.dataset)

    # Print summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Total samples: {len(outputs)}")
    print(f"Original failures: {len(failures)}")
    print(f"Recovered: {len(failures) - len(remaining_failures)}")
    print(f"Still failing: {len(remaining_failures)}")

    if remaining_failures:
        print(f"\nRemaining failure indices (first 20): {remaining_failures[:20]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
