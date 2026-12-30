#!/usr/bin/env python3
"""
Pipeline Runner: Plan -> Retrieve -> Execute

Runs the full pipeline without evaluation:
1. Question -> Planner -> Subquestions
2. For each subquestion: Retrieve documents -> Solver -> Answer
3. Replace [ANSWER_X] placeholders iteratively
4. Save all intermediate results for later evaluation

Usage:
    python src/pipeline/run_pipeline.py
    python src/pipeline/run_pipeline.py --config pipeline/eval
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, List
from tqdm import tqdm

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.utils import load_config
from src.planner import (
    PlannerClient,
    replace_answer_placeholders,
    check_planner_server_ready,
)
from src.solver import SolverClient, check_solver_server_ready
from src.retriever import load_retriever


def run_pipeline_for_sample(
    sample: Dict,
    planner_client: PlannerClient,
    solver_client: SolverClient,
    retriever,
    top_k: int = 10,
) -> Dict:
    """
    Run the full pipeline for a single sample.

    Args:
        sample: Dict with id, question, answers, supporting_ids
        planner_client: Client for planner model
        solver_client: Client for solver model
        retriever: Document retriever
        top_k: Number of documents to retrieve

    Returns:
        Result dict with all intermediate and final results (no evaluation scores)
    """
    question = sample["question"]
    ground_truth_answers = sample.get("answers", [])
    supporting_facts = sample.get("supporting_facts", [])

    result = {
        "id": sample["id"],
        "question": question,
        "ground_truth_answers": ground_truth_answers,
        "supporting_facts": supporting_facts,
    }

    # Step 1: Call planner
    planner_result = planner_client.plan(question)
    result["planner_response"] = planner_result["response"]
    result["planner_reasoning"] = planner_result["reasoning"]
    result["subquestions"] = planner_result["subquestions"]

    # Step 2: Process each subquestion
    subquestion_results = []
    answers = []

    for i, subq in enumerate(result["subquestions"]):
        subq_result = {"index": i, "original": subq}

        # Replace placeholders with previous answers
        resolved_subq = replace_answer_placeholders(subq, answers)
        subq_result["resolved"] = resolved_subq

        # Retrieve documents
        docs = retriever.retrieve(resolved_subq, top_k=top_k)
        subq_result["retrieved_count"] = len(docs)
        # Store retrieved doc IDs for reference
        subq_result["retrieved_doc_ids"] = [doc.get("id", "") for doc in docs]
        # Store full retrieved documents (title, text, score)
        subq_result["retrieved_docs"] = [
            {
                "id": doc.get("id", ""),
                "title": doc.get("title", ""),
                "text": doc.get("text", ""),
                "score": doc.get("score", 0.0),
            }
            for doc in docs
        ]

        # Call solver
        solver_result = solver_client.execute(resolved_subq, docs)
        subq_result["solver_response"] = solver_result["response"]
        subq_result["answer"] = solver_result["answer"]
        answers.append(solver_result["answer"])

        subquestion_results.append(subq_result)

    result["subquestion_results"] = subquestion_results

    # Step 3: Final answer is the last subquestion's answer
    result["final_answer"] = answers[-1] if answers else ""

    return result


def run_pipeline(config: Dict, resume_dir: str = None) -> str:
    """
    Run full pipeline on the dataset.

    Args:
        config: Configuration dictionary
        resume_dir: Optional directory to resume from (containing partial results)

    Returns:
        Output directory path
    """
    # Handle resume or create new output directory
    if resume_dir:
        output_dir = resume_dir
        if not os.path.isabs(output_dir):
            output_base = config.get("output_dir", "data/output/pipeline")
            if not os.path.isabs(output_base):
                output_base = os.path.join(project_root, output_base)
            output_dir = os.path.join(output_base, resume_dir)
        print(f"Resuming from: {output_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_base = config.get("output_dir", "data/output/pipeline")
        if not os.path.isabs(output_base):
            output_base = os.path.join(project_root, output_base)
        output_dir = os.path.join(output_base, timestamp)
        os.makedirs(output_dir, exist_ok=True)

        # Save config
        config_path = os.path.join(output_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
            f.flush()
        print(f"Config saved to: {config_path}")

    # Check servers are ready
    planner_url = f"http://localhost:{config.get('planner_port', 8001)}/v1"
    solver_url = f"http://localhost:{config.get('solver_port', 8002)}/v1"

    print("Checking servers...")
    if not check_planner_server_ready(planner_url):
        raise RuntimeError(f"Planner server not ready at {planner_url}")
    if not check_solver_server_ready(solver_url):
        raise RuntimeError(f"Solver server not ready at {solver_url}")
    print("Both servers ready!")

    # Initialize clients
    planner_client = PlannerClient(
        base_url=planner_url,
        temperature=config.get("temperature", 0.7),
        max_tokens=config.get("max_new_tokens", 512),
    )
    solver_client = SolverClient(
        base_url=solver_url,
        temperature=config.get("temperature", 0.7),
        max_tokens=config.get("max_new_tokens", 512),
    )

    # Initialize retriever
    print("Loading retriever...")
    retriever = load_retriever()
    print(f"Retriever loaded with {retriever.index.ntotal} vectors")

    # Load dataset
    eval_dataset = config.get("eval_dataset")
    if not os.path.isabs(eval_dataset):
        eval_dataset = os.path.join(project_root, eval_dataset)

    print(f"Loading dataset: {eval_dataset}")
    samples = []
    with open(eval_dataset, "r") as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    print(f"Loaded {len(samples)} samples")

    # Load supporting_facts from source dataset if available and not in eval_dataset
    source_dataset = config.get("source_dataset")
    if source_dataset and not samples[0].get("supporting_facts"):
        if not os.path.isabs(source_dataset):
            source_dataset = os.path.join(project_root, source_dataset)
        if os.path.exists(source_dataset):
            print(f"Loading supporting_facts from: {source_dataset}")
            source_data = {}
            with open(source_dataset, "r") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        # Extract question - try direct field first, then from messages
                        question = item.get("question", "")
                        if not question and "messages" in item and len(item["messages"]) > 1:
                            import re
                            user_content = item["messages"][1].get("content", "")
                            q_match = re.search(r'<question>(.*?)</question>', user_content, re.DOTALL)
                            if q_match:
                                question = q_match.group(1).strip()
                        if question:
                            source_data[question] = item.get("supporting_facts", [])
            # Merge supporting_facts into samples
            matched = 0
            for sample in samples:
                question = sample.get("question", "")
                if question in source_data:
                    sample["supporting_facts"] = source_data[question]
                    matched += 1
            print(f"Matched supporting_facts for {matched}/{len(samples)} samples")

    # Run pipeline for each sample
    top_k = config.get("retrieval_top_k", 10)
    results = []
    results_path = os.path.join(output_dir, "results.jsonl")

    # Load existing results if resuming
    processed_ids = set()
    if resume_dir and os.path.exists(results_path):
        print(f"Loading existing results from: {results_path}")
        with open(results_path, "r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    results.append(r)
                    processed_ids.add(r.get("id"))
        print(f"Loaded {len(results)} existing results, will skip these samples")

    # Filter samples to only unprocessed ones
    samples_to_process = [s for s in samples if s.get("id") not in processed_ids]
    print(f"\nRunning pipeline (top_k={top_k})...")
    print(f"Samples to process: {len(samples_to_process)}/{len(samples)}")

    # Append mode if resuming, write mode otherwise
    file_mode = "a" if resume_dir and results else "w"
    with open(results_path, file_mode) as results_file:
        for sample in tqdm(samples_to_process, desc="Processing"):
            result = run_pipeline_for_sample(
                sample,
                planner_client,
                solver_client,
                retriever,
                top_k=top_k,
            )
            results.append(result)
            # Write each result immediately to avoid data loss
            results_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            results_file.flush()

    # Print summary
    total = len(results)
    avg_subquestions = sum(len(r.get("subquestions", [])) for r in results) / total if total else 0

    print(f"\n{'='*60}")
    print("Pipeline Run Complete")
    print(f"{'='*60}")
    print(f"Total samples: {total}")
    print(f"Average subquestions per sample: {avg_subquestions:.2f}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Results saved to: {results_path}")
    print(f"{'='*60}")
    print("\nRun evaluation with: python src/pipeline/run_eval.py")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Pipeline Runner")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="pipeline/eval",
        help="Config file name (without .yaml extension)"
    )
    parser.add_argument(
        "--resume", "-r",
        type=str,
        default=None,
        help="Resume from existing output directory (timestamp or full path)"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if not config:
        print(f"Error: Could not load config '{args.config}'")
        sys.exit(1)

    print(f"Loaded config: {args.config}")
    print(f"Planner port: {config.get('planner_port', 8001)}")
    print(f"Solver port: {config.get('solver_port', 8002)}")
    print(f"Dataset: {config.get('eval_dataset')}")

    try:
        output_dir = run_pipeline(config, resume_dir=args.resume)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
