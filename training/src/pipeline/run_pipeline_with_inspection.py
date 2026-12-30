#!/usr/bin/env python3
"""
Pipeline Runner with Inspection: Plan -> Retrieve -> Reflect A -> Execute -> Reflect B

Runs the full pipeline with 2-stage local inspection:
1. Question -> Planner -> Generate all subquestions
2. For each subquestion:
   a. Retrieve documents
   b. Local Inspector A: Check subquestion + retrieval quality (may retry planner or retrieval)
   c. Solver: Generate answer
   d. Local Inspector B: Check answer quality (may retry solver)
3. Return final answer (last subquestion's answer)

Usage:
    python src/pipeline/run_pipeline_with_inspection.py
    python src/pipeline/run_pipeline_with_inspection.py --config pipeline/eval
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
from src.context import ContextManager
from src.inspector import (
    InspectorClient,
    ContextInspector,
    ReasoningInspector,
    check_inspector_server_ready,
)


def run_pipeline_with_inspection(
    sample: Dict,
    planner_client: PlannerClient,
    solver_client: SolverClient,
    inspector_client: InspectorClient,
    retriever,
    context_manager: ContextManager,
    config: Dict,
) -> Dict:
    """
    Run pipeline with 2-stage local inspection.

    Flow:
    1. Question -> Planner -> Generate all subquestions
    2. For each subquestion:
       a. Retrieve documents
       b. Local Inspector A: Check subquestion + retrieval quality
       c. Solver: Generate answer
       d. Local Inspector B: Check answer quality
    3. Return final answer (last subquestion's answer)

    Args:
        sample: Dict with id, question, answers, supporting_facts
        planner_client: Client for planner model
        solver_client: Client for solver model
        inspector_client: Client for inspector model
        retriever: Document retriever
        context_manager: Context manager for trajectory/evidence
        config: Configuration dictionary

    Returns:
        Result dict with all intermediate and final results
    """
    question = sample["question"]
    question_id = str(sample.get("id", 0))
    ground_truth_answers = sample.get("answers", [])
    supporting_facts = sample.get("supporting_facts", [])

    # Get inspection config
    inspector_a_config = config.get("context_inspection", {})
    inspector_b_config = config.get("reasoning_inspection", {})

    # Initialize context for this question
    trajectory = context_manager.start_question(
        question_id, question, ground_truth_answers
    )

    # Initialize 2-stage inspectors
    context_inspector = ContextInspector(
        inspector_client,
        context_manager,
        max_retries=inspector_a_config.get("max_retries", 1),
    )
    reasoning_inspector = ReasoningInspector(
        inspector_client,
        context_manager,
        max_retries=inspector_b_config.get("max_retries", 1),
    )

    result = {
        "id": sample["id"],
        "question": question,
        "ground_truth_answers": ground_truth_answers,
        "supporting_facts": supporting_facts,
    }

    try:
        # ==========================================
        # Step 1: Generate plan (all subquestions)
        # ==========================================
        planner_result = planner_client.plan(question)
        subquestions = planner_result["subquestions"]
        reasoning = planner_result["reasoning"]

        # Record plan event
        context_manager.record_plan_event(
            subquestions, reasoning, planner_result["response"]
        )

        result["planner_reasoning"] = reasoning
        result["subquestions"] = subquestions

        # ==========================================
        # Step 2: Process each subquestion with 2-stage inspection
        # ==========================================
        subquestion_results = []
        answers = []
        top_k = config.get("retrieval_top_k", 10)

        for i, subq in enumerate(subquestions):
            subq_result = {"index": i, "original": subq}

            # Replace placeholders with previous answers
            resolved_subq = replace_answer_placeholders(subq, answers)
            subq_result["resolved"] = resolved_subq

            # ==========================================
            # Retrieval
            # ==========================================
            docs = retriever.retrieve(resolved_subq, top_k=top_k)
            subq_result["retrieved_count"] = len(docs)
            subq_result["retrieved_doc_ids"] = [doc.get("id", "") for doc in docs]
            subq_result["retrieved_docs"] = [
                {
                    "id": doc.get("id", ""),
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                    "score": doc.get("score", 0.0),
                }
                for doc in docs
            ]

            # Record retrieval event
            context_manager.record_retrieval_event(i, resolved_subq, docs)

            # ==========================================
            # Local Inspector A: Plan + Retrieval Check
            # ==========================================
            if inspector_a_config.get("enabled", True):
                reflect_a_result = context_inspector.reflect(
                    original_question=question,
                    subquestion=resolved_subq,
                    documents=docs,
                    subquestion_index=i,
                    previous_answers=answers,
                )
                subq_result["reflect_a"] = reflect_a_result

                # Handle errors - retry if needed
                if reflect_a_result["has_error"]:
                    if reflect_a_result["error_stage"] == "subquestion":
                        # Regenerate subquestions from current index
                        new_subquestions = planner_client.regenerate_from_index(
                            question=question,
                            previous_subquestions=subquestions[:i],
                            previous_answers=answers,
                            feedback=reflect_a_result["explanation"],
                        )
                        if new_subquestions:
                            subquestions[i:] = new_subquestions
                            resolved_subq = replace_answer_placeholders(
                                subquestions[i], answers
                            )
                            # Re-retrieve with new subquestion
                            docs = retriever.retrieve(resolved_subq, top_k=top_k)
                            subq_result["resolved_after_retry"] = resolved_subq
                            subq_result["subquestion_regenerated"] = True
                            context_manager.record_retrieval_event(
                                i, resolved_subq, docs
                            )

                    elif reflect_a_result["error_stage"] == "retrieval":
                        # Increase top_k and retry retrieval
                        new_top_k = top_k * 2
                        docs = retriever.retrieve(resolved_subq, top_k=new_top_k)
                        subq_result["retrieval_retried"] = True
                        subq_result["retry_top_k"] = new_top_k
                        context_manager.record_retrieval_event(i, resolved_subq, docs)

            # ==========================================
            # Solver
            # ==========================================
            solver_result = solver_client.execute(resolved_subq, docs)
            current_answer = solver_result["answer"]
            current_response = solver_result["response"]

            subq_result["solver_response"] = current_response
            subq_result["answer_before_reflect"] = current_answer

            # Record execution event (also stores as evidence)
            context_manager.record_execution_event(
                i,
                resolved_subq,
                current_answer,
                current_response,
            )

            # ==========================================
            # Local Inspector B: Execution Check
            # ==========================================
            if inspector_b_config.get("enabled", True):
                reflect_b_result = reasoning_inspector.reflect(
                    original_question=question,
                    subquestion=resolved_subq,
                    documents=docs,
                    solver_response=current_response,
                    extracted_answer=current_answer,
                    subquestion_index=i,
                )
                subq_result["reflect_b"] = reflect_b_result

                # Handle errors - retry solver if needed
                if reflect_b_result["has_error"]:
                    retry_result = solver_client.execute_with_feedback(
                        subquestion=resolved_subq,
                        documents=docs,
                        feedback=reflect_b_result["explanation"],
                        error_type=reflect_b_result["error_stage"],
                    )
                    current_answer = retry_result["answer"]
                    current_response = retry_result["response"]
                    subq_result["solver_retried"] = True
                    subq_result["solver_retry_response"] = current_response

                    # Record retry execution event
                    context_manager.record_execution_event(
                        i,
                        resolved_subq,
                        current_answer,
                        current_response,
                    )

            subq_result["answer"] = current_answer
            answers.append(current_answer)
            subquestion_results.append(subq_result)

        result["subquestion_results"] = subquestion_results
        result["subquestions_final"] = subquestions  # May have been modified

        # Pipeline's final answer is the last subquestion's answer
        pipeline_final_answer = answers[-1] if answers else ""
        result["final_answer"] = pipeline_final_answer

        # Complete trajectory
        completed_trajectory = context_manager.complete_question(
            result["final_answer"],
            local_inspection=None,  # No legacy local inspection
            global_inspection=None,  # No global inspection
        )
        result["trajectory_id"] = completed_trajectory.trajectory_id

    except Exception as e:
        # Mark trajectory as failed
        context_manager.fail_question(str(e))
        result["error"] = str(e)
        result["final_answer"] = ""
        raise

    return result


def run_pipeline(config: Dict, resume_dir: str = None) -> str:
    """
    Run full pipeline with inspection on the dataset.

    Args:
        config: Configuration dictionary
        resume_dir: Optional directory to resume from

    Returns:
        Output directory path
    """
    # Handle resume or create new output directory
    if resume_dir:
        output_dir = resume_dir
        if not os.path.isabs(output_dir):
            output_base = config.get("output_dir", "data/output/pipeline_inspection")
            if not os.path.isabs(output_base):
                output_base = os.path.join(project_root, output_base)
            output_dir = os.path.join(output_base, resume_dir)
        print(f"Resuming from: {output_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_base = config.get("output_dir", "data/output/pipeline_inspection")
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
    inspector_url = config.get("inspector", {}).get("server_url", solver_url)

    print("Checking servers...")
    if not check_planner_server_ready(planner_url):
        raise RuntimeError(f"Planner server not ready at {planner_url}")
    if not check_solver_server_ready(solver_url):
        raise RuntimeError(f"Solver server not ready at {solver_url}")
    if not check_inspector_server_ready(inspector_url):
        raise RuntimeError(f"Inspector server not ready at {inspector_url}")
    print("All servers ready!")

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
    inspector_config = config.get("inspector", {})
    inspector_client = InspectorClient(
        base_url=inspector_url,
        temperature=inspector_config.get("temperature", 0.3),
        max_tokens=inspector_config.get("max_tokens", 1024),
    )

    # Initialize context manager
    trajectory_output_dir = os.path.join(output_dir, "trajectories")
    context_manager = ContextManager(trajectory_output_dir)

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

    # Load supporting_facts from source dataset if available
    source_dataset = config.get("source_dataset")
    if source_dataset and samples and not samples[0].get("supporting_facts"):
        if not os.path.isabs(source_dataset):
            source_dataset = os.path.join(project_root, source_dataset)
        if os.path.exists(source_dataset):
            print(f"Loading supporting_facts from: {source_dataset}")
            source_data = {}
            with open(source_dataset, "r") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        question = item.get("question", "")
                        if question:
                            source_data[question] = item.get("supporting_facts", [])
            matched = 0
            for sample in samples:
                question = sample.get("question", "")
                if question in source_data:
                    sample["supporting_facts"] = source_data[question]
                    matched += 1
            print(f"Matched supporting_facts for {matched}/{len(samples)} samples")

    # Run pipeline for each sample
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
        print(f"Loaded {len(results)} existing results")

    # Filter samples to only unprocessed ones
    samples_to_process = [s for s in samples if s.get("id") not in processed_ids]
    print(f"\nRunning pipeline with inspection...")
    print(f"Samples to process: {len(samples_to_process)}/{len(samples)}")

    # Stats
    reflect_a_errors = 0
    reflect_b_errors = 0
    subquestion_regenerations = 0
    retrieval_retries = 0
    solver_retries = 0

    # Append mode if resuming, write mode otherwise
    file_mode = "a" if resume_dir and results else "w"
    with open(results_path, file_mode) as results_file:
        for sample in tqdm(samples_to_process, desc="Processing"):
            try:
                result = run_pipeline_with_inspection(
                    sample,
                    planner_client,
                    solver_client,
                    inspector_client,
                    retriever,
                    context_manager,
                    config,
                )
                results.append(result)

                # Track stats
                for subq in result.get("subquestion_results", []):
                    reflect_a = subq.get("reflect_a", {})
                    reflect_b = subq.get("reflect_b", {})
                    if reflect_a.get("has_error"):
                        reflect_a_errors += 1
                    if reflect_b.get("has_error"):
                        reflect_b_errors += 1
                    if subq.get("subquestion_regenerated"):
                        subquestion_regenerations += 1
                    if subq.get("retrieval_retried"):
                        retrieval_retries += 1
                    if subq.get("solver_retried"):
                        solver_retries += 1

                # Write each result immediately
                results_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                results_file.flush()

            except Exception as e:
                print(f"\nError processing sample {sample.get('id')}: {e}")
                error_result = {
                    "id": sample.get("id"),
                    "question": sample.get("question"),
                    "error": str(e),
                }
                results.append(error_result)
                results_file.write(json.dumps(error_result, ensure_ascii=False) + "\n")
                results_file.flush()

    # Print summary
    total = len(results)
    successful = sum(1 for r in results if "error" not in r)
    avg_subquestions = (
        sum(len(r.get("subquestions", [])) for r in results if "error" not in r)
        / successful
        if successful
        else 0
    )
    total_subquestions = sum(
        len(r.get("subquestion_results", [])) for r in results if "error" not in r
    )

    print(f"\n{'='*60}")
    print("Pipeline with 2-Stage Inspection Complete")
    print(f"{'='*60}")
    print(f"Total samples: {total}")
    print(f"Successful: {successful}")
    print(f"Errors: {total - successful}")
    print(f"Average subquestions per sample: {avg_subquestions:.2f}")
    print(f"\n2-Stage Inspection Stats:")
    print(f"  Inspector A errors: {reflect_a_errors}/{total_subquestions}")
    print(f"  Inspector B errors: {reflect_b_errors}/{total_subquestions}")
    print(f"  Subquestion regenerations: {subquestion_regenerations}")
    print(f"  Retrieval retries: {retrieval_retries}")
    print(f"  Solver retries: {solver_retries}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Results saved to: {results_path}")
    print(f"Trajectories saved to: {trajectory_output_dir}")
    print(f"{'='*60}")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Pipeline Runner with Inspection")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="pipeline/eval",
        help="Config file name (without .yaml extension)",
    )
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        default=None,
        help="Resume from existing output directory",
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

    # Add default 2-stage inspection config if not present
    if "context_inspection" not in config:
        config["context_inspection"] = {"enabled": True, "max_retries": 1}
    if "reasoning_inspection" not in config:
        config["reasoning_inspection"] = {"enabled": True, "max_retries": 1}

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
