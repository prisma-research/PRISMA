#!/usr/bin/env python3
"""
Comprehensive Retriever Evaluation Script.

Evaluates retrieval performance across multiple datasets and retrieval strategies:
- Direct: Use multi-hop question directly for retrieval
- Human: Use human-annotated subquestions (singlehop only)
- Decomposed: Use live or pre-generated planner outputs

Also evaluates planner decomposition quality using judge model.

Usage:
    python src/retriever/run_eval.py
    python src/retriever/run_eval.py --config retriever/eval
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

import requests
from tqdm import tqdm

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.utils import load_config
from src.utils.server_manager import ensure_servers_running, cleanup_servers
from src.retriever import load_retriever, load_retriever_or_client


# ============================================================
# Configuration (loaded from config file)
# ============================================================

# These will be populated from config file
DATASETS = {}
PLANNERS = {}
JUDGE_CONFIG = {}

# Default retry config
DEFAULT_RETRY_CONFIG = {
    "max_retries": 3,
    "base_delay": 2.0,
    "max_delay": 30.0,
    "backoff_factor": 2.0,
}

PLANNER_SYSTEM_PROMPT = """You are an expert question decomposition assistant for multi-hop reasoning tasks. Your task is to:

1. Analyze complex multi-hop questions that require multiple reasoning steps
2. Decompose the question into sequential subquestions that build upon each other
3. Use [ANSWER_1], [ANSWER_2], etc. as placeholders to reference previous answers

**Output Format Requirements:**
Your response MUST follow this EXACT XML structure:

<reasoning>[Brief explanation of your decomposition strategy]</reasoning>
<subquestions>
<subquestion>[First subquestion to answer]</subquestion>
<subquestion>[Second subquestion, may reference [ANSWER_1]]</subquestion>
</subquestions>"""


# ============================================================
# Utility Functions
# ============================================================

def normalize_title(title: str) -> str:
    """Normalize title for comparison."""
    return title.lower().strip()


def extract_question(item: Dict) -> str:
    """Extract question from dataset item."""
    if 'question' in item:
        return item['question']
    if 'messages' in item:
        for msg in item['messages']:
            if msg.get('role') == 'user':
                content = msg.get('content', '')
                match = re.search(r'<question>(.*?)</question>', content, re.DOTALL)
                if match:
                    return match.group(1).strip()
                return content.strip()
    return ""


def extract_gold_titles(item: Dict) -> set:
    """Extract gold document titles from dataset item."""
    gold_titles = set()

    # Format 1: gold_doc list
    if 'gold_doc' in item:
        for doc in item['gold_doc']:
            title = doc.get('title', '')
            if title:
                gold_titles.add(normalize_title(title))

    # Format 2: supporting_facts list
    if 'supporting_facts' in item:
        for fact in item['supporting_facts']:
            title = fact.get('title', '')
            if title:
                gold_titles.add(normalize_title(title))

    return gold_titles


def extract_human_subquestions(item: Dict) -> List[str]:
    """Extract human-annotated subquestions from dataset item."""
    subquestions = []
    if 'subquestions' in item:
        for sq in item['subquestions']:
            q = sq.get('question', '')
            if q:
                subquestions.append(q)
    return subquestions


def parse_planner_output(output: str) -> Tuple[str, List[str]]:
    """Parse planner output to extract reasoning and subquestions."""
    reasoning = ""
    subquestions = []

    # Extract reasoning
    r_match = re.search(r'<reasoning>(.*?)</reasoning>', output, re.DOTALL)
    if r_match:
        reasoning = r_match.group(1).strip()

    # Extract subquestions
    sq_matches = re.findall(r'<subquestion>(.*?)</subquestion>', output, re.DOTALL)
    subquestions = [sq.strip() for sq in sq_matches if sq.strip()]

    return reasoning, subquestions


def format_score(output: str) -> float:
    """Check if planner output has correct XML format."""
    has_reasoning = bool(re.search(r'<reasoning>.*?</reasoning>', output, re.DOTALL))
    has_subquestions = bool(re.search(r'<subquestions>.*?</subquestions>', output, re.DOTALL))
    has_at_least_one = bool(re.search(r'<subquestion>.*?</subquestion>', output, re.DOTALL))
    return 1.0 if (has_reasoning and has_subquestions and has_at_least_one) else 0.0


# ============================================================
# Retrieval Metrics
# ============================================================

def compute_retrieval_metrics(
    retrieved_docs: List[Dict],
    gold_titles: set,
    match_method: str = "title",
) -> Dict[str, Any]:
    """Compute retrieval metrics for retrieved documents."""
    if match_method not in {"title", "title_substring"}:
        raise ValueError(f"Unknown title match method: {match_method}")
    gold_titles = {normalize_title(t) for t in gold_titles if t.strip()}
    if not gold_titles:
        return {
            'recall': None,
            'precision': None,
            'hit': None,
            'mrr': None,
            'num_gold_docs': 0,
            'num_retrieved_docs': len(retrieved_docs),
            'num_matched_docs': 0,
        }

    if not retrieved_docs:
        return {
            'recall': 0.0,
            'precision': 0.0,
            'hit': 0,
            'mrr': 0.0,
            'num_gold_docs': len(gold_titles),
            'num_retrieved_docs': 0,
            'num_matched_docs': 0,
        }

    matched_gold = set()
    first_gold_rank = None

    for rank, doc in enumerate(retrieved_docs, start=1):
        title = doc.get('title', '')
        if not title:
            continue

        norm_title = normalize_title(title)
        if not norm_title:
            continue
        # A returned title can account for at most one previously unseen gold title.
        match = None
        if norm_title in gold_titles:
            match = norm_title
        elif match_method == "title_substring":
            match = next(
                (gold for gold in sorted(gold_titles - matched_gold)
                 if gold in norm_title or norm_title in gold),
                None,
            )
        if match is not None:
            matched_gold.add(match)
            if first_gold_rank is None:
                first_gold_rank = rank

    num_gold = len(gold_titles)
    num_retrieved = len(retrieved_docs)
    num_matched = len(matched_gold)

    return {
        'recall': num_matched / num_gold if num_gold > 0 else 0.0,
        'precision': num_matched / num_retrieved if num_retrieved > 0 else 0.0,
        'hit': 1 if num_matched > 0 else 0,
        'mrr': 1.0 / first_gold_rank if first_gold_rank else 0.0,
        'num_gold_docs': num_gold,
        'num_retrieved_docs': num_retrieved,
        'num_matched_docs': num_matched,
        'first_gold_rank': first_gold_rank,
    }


def aggregate_metrics(all_metrics: List[Dict]) -> Dict[str, Any]:
    """Aggregate individual metrics into summary."""
    valid = [m for m in all_metrics if m.get('recall') is not None]
    n = len(valid)

    if n == 0:
        return {
            'total_samples': len(all_metrics),
            'samples_with_gold': 0,
            'avg_recall': 0.0,
            'avg_precision': 0.0,
            'hit_rate': 0.0,
            'avg_mrr': 0.0,
            'perfect_recall_rate': 0.0,
        }

    return {
        'total_samples': len(all_metrics),
        'samples_with_gold': n,
        'avg_recall': sum(m['recall'] for m in valid) / n,
        'avg_precision': sum(m['precision'] for m in valid) / n,
        'hit_rate': sum(m['hit'] for m in valid) / n,
        'avg_mrr': sum(m['mrr'] for m in valid) / n,
        'perfect_recall_rate': sum(1 for m in valid if m['recall'] == 1.0) / n,
    }


# ============================================================
# Planner Inference
# ============================================================

def check_server_ready(port: int, endpoint: str = "/v1/models") -> bool:
    """Check if a server is ready."""
    try:
        resp = requests.get(f"http://localhost:{port}{endpoint}", timeout=5)
        return resp.status_code == 200
    except:
        return False


def run_planner_inference(
    data: List[Dict],
    planner_name: str,
    max_workers: int = 4,
    retry_config: Dict = None,
) -> List[Dict]:
    """
    Run planner inference for all samples with retry logic.

    Returns list of dicts with:
    - question: original question
    - response: raw planner output
    - reasoning: extracted reasoning
    - subquestions: list of extracted subquestions
    - format_score: 1.0 if valid format, else 0.0
    """
    config = PLANNERS[planner_name]
    port = config["port"]
    base_url = f"http://localhost:{port}/v1"

    # Determine model name: support both 'model' and 'model_path'
    if "model" in config:
        model_name = config["model"]
    elif "model_path" in config:
        # Use the directory name advertised by the model server.
        model_name = os.path.basename(config["model_path"])
    else:
        raise ValueError(f"Planner config for '{planner_name}' must have either 'model' or 'model_path'")

    # Get retry config
    retry = retry_config or DEFAULT_RETRY_CONFIG
    max_retries = retry.get("max_retries", 3)
    base_delay = retry.get("base_delay", 2.0)
    max_delay = retry.get("max_delay", 30.0)
    backoff_factor = retry.get("backoff_factor", 2.0)

    # Check server
    if not check_server_ready(port):
        raise RuntimeError(f"Planner server not ready at port {port}")

    def process_single(idx_item):
        idx, item = idx_item
        question = extract_question(item)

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
                        "model": model_name,
                        "messages": messages,
                        "max_tokens": 1024,
                        "temperature": 0.7,
                        "top_p": 0.9,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                response = resp.json()['choices'][0]['message']['content']
                break  # Success, exit retry loop
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                    time.sleep(delay)
                else:
                    raise RuntimeError(f"Planner inference failed for row {idx}") from e

        reasoning, subquestions = parse_planner_output(response)

        return idx, {
            'question': question,
            'response': response,
            'reasoning': reasoning,
            'subquestions': subquestions,
            'format_score': format_score(response),
        }

    results = [None] * len(data)

    print(f"Running {planner_name} planner inference (port {port}, {max_workers} workers, retry enabled)...")

    with ThreadPoolExecutor(max_workers=max_workers) as solver:
        futures = {solver.submit(process_single, (i, item)): i for i, item in enumerate(data)}

        with tqdm(total=len(data), desc=f"{planner_name} planner") as pbar:
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                pbar.update(1)

    return results


# ============================================================
# Judge Evaluation
# ============================================================

JUDGE_PROMPT = """You are evaluating the quality of a question decomposition for multi-hop reasoning.

Original Question: {question}

Decomposition:
{decomposition}

Evaluate on these 4 dimensions (score 0 or 1 for each):

1. **Qualifiers Preservation**: Are ALL qualifiers preserved (temporal, limiting, spatial, conditional)?
2. **Entity Boxing**: Are [ANSWER_X] placeholders used correctly? No pronouns where placeholders needed?
3. **Disambiguation**: Is each subquestion clear and unambiguous? Independently answerable?
4. **Decomposition Logic**: Is the decomposition minimal and logically ordered? No redundant steps?

Be STRICT. Score 1 ONLY for PERFECT execution. Any flaw = score 0.

Respond in JSON format:
{{
    "qualifiers_preservation": {{"score": 0|1, "explanation": "..."}},
    "entity_boxing": {{"score": 0|1, "explanation": "..."}},
    "disambiguation": {{"score": 0|1, "explanation": "..."}},
    "decomposition_logic": {{"score": 0|1, "explanation": "..."}},
    "overall_score": <sum of 4 scores>,
    "overall_assessment": "..."
}}"""


def run_judge_evaluation(
    planner_outputs: List[Dict],
    max_workers: int = 4,
    retry_config: Dict = None,
) -> List[Dict]:
    """
    Run judge evaluation on planner outputs with retry logic.

    Returns list of judge results with scores for each dimension.
    """
    port = JUDGE_CONFIG["port"]
    base_url = f"http://localhost:{port}/v1"

    # Get retry config
    retry = retry_config or DEFAULT_RETRY_CONFIG
    max_retries = retry.get("max_retries", 3)
    base_delay = retry.get("base_delay", 2.0)
    max_delay = retry.get("max_delay", 30.0)
    backoff_factor = retry.get("backoff_factor", 2.0)

    if not check_server_ready(port):
        raise RuntimeError(f"Judge server not ready at port {port}")

    def process_single(idx_output):
        idx, output = idx_output
        question = output['question']
        subquestions = output['subquestions']

        if not subquestions:
            return idx, {
                'qualifiers_preservation': 0,
                'entity_boxing': 0,
                'disambiguation': 0,
                'decomposition_logic': 0,
                'overall_score': 0,
                'error': 'No subquestions generated',
            }

        decomposition = "\n".join([f"{i+1}. {sq}" for i, sq in enumerate(subquestions)])
        prompt = JUDGE_PROMPT.format(question=question, decomposition=decomposition)

        # Retry loop with exponential backoff
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": JUDGE_CONFIG["model"],
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 1024,
                        "temperature": 0.1,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                response = resp.json()['choices'][0]['message']['content']

                match = re.search(r"\{.*\}", response, re.DOTALL)
                if not match:
                    raise ValueError("Missing judge JSON")
                scores = json.loads(match.group())
                dimensions = (
                    "qualifiers_preservation", "entity_boxing",
                    "disambiguation", "decomposition_logic",
                )
                values = {key: scores[key]["score"] for key in dimensions}
                if any(type(v) is not int or v not in (0, 1) for v in values.values()):
                    raise ValueError("Expected binary judge scores")
                return idx, {
                    **values,
                    "overall_score": sum(values.values()),
                    "raw_response": response,
                    "error": None,
                }
            except Exception as exc:
                if attempt == max_retries:
                    raise RuntimeError(f"Judge failed for row {idx}") from exc
                time.sleep(min(base_delay * backoff_factor**attempt, max_delay))

    results = [None] * len(planner_outputs)

    print(f"Running judge evaluation (port {port}, {max_workers} workers, retry enabled)...")

    with ThreadPoolExecutor(max_workers=max_workers) as solver:
        futures = {solver.submit(process_single, (i, o)): i for i, o in enumerate(planner_outputs)}

        with tqdm(total=len(planner_outputs), desc="Judge evaluation") as pbar:
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                pbar.update(1)

    return results


def aggregate_judge_metrics(judge_results: List[Dict]) -> Dict[str, float]:
    """Aggregate judge results into summary."""
    valid = [r for r in judge_results if r.get('error') is None]
    n = len(valid)

    if n == 0:
        return {
            'avg_qualifiers_preservation': 0.0,
            'avg_entity_boxing': 0.0,
            'avg_disambiguation': 0.0,
            'avg_decomposition_logic': 0.0,
            'avg_overall_score': 0.0,
            'valid_samples': 0,
        }

    return {
        'avg_qualifiers_preservation': sum(r['qualifiers_preservation'] for r in valid) / n,
        'avg_entity_boxing': sum(r['entity_boxing'] for r in valid) / n,
        'avg_disambiguation': sum(r['disambiguation'] for r in valid) / n,
        'avg_decomposition_logic': sum(r['decomposition_logic'] for r in valid) / n,
        'avg_overall_score': sum(r['overall_score'] for r in valid) / n / 4,  # Normalize to 0-1
        'valid_samples': n,
    }


# ============================================================
# Main Evaluation Logic
# ============================================================

def evaluate_direct(
    data: List[Dict],
    retriever,
    top_k: int,
    nprobe: int,
    match_method: str,
    max_workers: int = 8,
) -> Tuple[List[Dict], Dict]:
    """Evaluate direct retrieval using multi-hop questions with batch processing."""

    def process_single(idx_item):
        idx, item = idx_item
        question = extract_question(item)
        gold_titles = extract_gold_titles(item)

        try:
            retrieved_docs = retriever.retrieve(question, top_k=top_k, nprobe=nprobe)
        except Exception as exc:
            raise RuntimeError(f"Retrieval failed for row {idx}: {exc}") from exc

        metrics = compute_retrieval_metrics(retrieved_docs, gold_titles, match_method)
        metrics['id'] = item.get('id', idx)
        metrics['question'] = question
        metrics['gold_titles'] = list(gold_titles)

        return idx, metrics

    results = [None] * len(data)

    with ThreadPoolExecutor(max_workers=max_workers) as solver:
        futures = {solver.submit(process_single, (i, item)): i for i, item in enumerate(data)}

        with tqdm(total=len(data), desc="Direct retrieval") as pbar:
            for future in as_completed(futures):
                idx, metrics = future.result()
                results[idx] = metrics
                pbar.update(1)

    summary = aggregate_metrics(results)
    return results, summary


def evaluate_decomposed(
    data: List[Dict],
    subquestions_list: List[List[str]],
    retriever,
    top_k: int,
    nprobe: int,
    match_method: str,
    deduplicate: bool = True,
    max_workers: int = 8,
) -> Tuple[List[Dict], Dict]:
    """Evaluate retrieval using decomposed subquestions with batch processing."""
    if len(data) != len(subquestions_list):
        raise ValueError("Expected one set of subquestions per input row")

    def process_single(idx_item):
        idx, (item, subquestions) = idx_item
        question = extract_question(item)
        gold_titles = extract_gold_titles(item)

        all_retrieved = []
        seen_titles = set()

        for subq in subquestions:
            if not subq:
                continue
            try:
                retrieved_docs = retriever.retrieve(subq, top_k=top_k, nprobe=nprobe)
            except Exception as exc:
                raise RuntimeError(f"Subquestion retrieval failed for row {idx}: {exc}") from exc

            for doc in retrieved_docs:
                title = doc.get('title', '')
                if deduplicate:
                    norm_title = normalize_title(title)
                    if norm_title not in seen_titles:
                        seen_titles.add(norm_title)
                        all_retrieved.append(doc)
                else:
                    all_retrieved.append(doc)

        metrics = compute_retrieval_metrics(all_retrieved, gold_titles, match_method)
        metrics['id'] = item.get('id', idx)
        metrics['question'] = question
        metrics['gold_titles'] = list(gold_titles)
        metrics['num_subquestions'] = len(subquestions)

        return idx, metrics

    results = [None] * len(data)

    with ThreadPoolExecutor(max_workers=max_workers) as solver:
        futures = {
            solver.submit(process_single, (i, (item, sqs))): i
            for i, (item, sqs) in enumerate(zip(data, subquestions_list))
        }

        with tqdm(total=len(data), desc="Decomposed retrieval") as pbar:
            for future in as_completed(futures):
                idx, metrics = future.result()
                results[idx] = metrics
                pbar.update(1)

    summary = aggregate_metrics(results)
    return results, summary


def load_planner_outputs(data: List[Dict], path: str) -> List[Dict]:
    """Join saved decompositions to evaluation rows without relying on file order."""
    by_question = {}
    with open(os.path.join(project_root, path), encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            question = row.get("question")
            subqs = row.get("subquestions")
            if (
                not isinstance(question, str) or not question.strip()
                or question in by_question
                or not isinstance(subqs, list) or not subqs
                or any(not isinstance(q, str) or not q.strip() for q in subqs)
            ):
                raise ValueError(f"{path}:{number}: invalid or duplicate planner output")
            row["format_score"] = format_score(row["response"]) if "response" in row else None
            by_question[question] = row
    questions = [extract_question(item) for item in data]
    if len(set(questions)) != len(questions) or set(questions) != set(by_question):
        raise ValueError("Planner outputs must match each dataset question exactly once")
    return [by_question[q] for q in questions]


def read_dataset(path: str) -> List[Dict]:
    with open(os.path.join(project_root, path), encoding="utf-8") as stream:
        data = [json.loads(line) for line in stream if line.strip()]
    if not data or any(not extract_question(row).strip() for row in data):
        raise ValueError(f"Expected nonempty questions in {path}")
    return data


def run_comprehensive_evaluation(config: Dict):
    """Run comprehensive evaluation across all datasets and modes."""
    global DATASETS, PLANNERS, JUDGE_CONFIG

    DATASETS = config.get("datasets", {})
    if not DATASETS:
        raise ValueError("Provide a dataset path for retrieval evaluation")
    PLANNERS = config.get("planners", {})
    if config.get("pregenerated"):
        if PLANNERS or not config.get("planner_outputs"):
            raise ValueError("Pre-generated evaluation requires --planner-outputs and no live planners")
        PLANNERS = {"pregenerated": {"path": config["planner_outputs"]}}

    # Load judge config (with defaults)
    JUDGE_CONFIG = config.get('judge', {
        "port": 8000,
        "model": "Qwen3-30B-A3B-Instruct-2507",
    })

    print(f"Configured datasets: {list(DATASETS.keys())}")
    print(f"Configured planners: {list(PLANNERS.keys())}")
    print(f"Judge model: {JUDGE_CONFIG.get('model')}")

    # Settings from config
    top_k = config.get('retrieval', {}).get('top_k', 20)
    nprobe = config.get('retrieval', {}).get('nprobe', 128)
    match_method = config.get('evaluation', {}).get('match_method', 'title')
    deduplicate = config.get('evaluation', {}).get('deduplicate', True)
    retriever_server = config.get('retriever_server', 'http://localhost:8010')

    # Get separate worker counts (with backwards compatibility)
    workers_config = config.get('workers', {})
    if workers_config:
        retrieval_workers = workers_config.get('retrieval', 16)
        planner_workers = workers_config.get('planner', 4)
        judge_workers = workers_config.get('judge', 4)
    else:
        # Backwards compatibility with old config using max_workers
        max_workers = config.get('max_workers', 8)
        retrieval_workers = max_workers
        planner_workers = min(max_workers, 4)  # Cap at 4 for safety
        judge_workers = min(max_workers, 4)

    # Get retry config
    retry_config = config.get('retry', DEFAULT_RETRY_CONFIG)

    # Get base output directory and timestamp
    base_output_base = config.get('output_dir', 'data/output/retriever')
    if not os.path.isabs(base_output_base):
        base_output_base = os.path.join(project_root, base_output_base)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create timestamped output directory
    base_output_dir = os.path.join(base_output_base, timestamp)
    os.makedirs(base_output_dir, exist_ok=True)

    # Helper function to create output path: {base}/{timestamp}/{method}/{dataset}/
    def get_output_path(method: str, dataset: str) -> str:
        path = os.path.join(base_output_dir, method, dataset)
        os.makedirs(path, exist_ok=True)
        return path

    # Save config to timestamped output dir
    with open(os.path.join(base_output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Load retriever
    print("Loading retriever...")
    retriever_cfg = config.get("server_launch", {}).get("retriever", {})
    preset = retriever_cfg.get("config", "retriever/config")
    if retriever_server:
        retriever = load_retriever_or_client(use_server=True, server_url=retriever_server)
        if "config" in retriever_cfg:
            expected = load_config(preset).get("dataset_name")
            actual = retriever.health.get("dataset_name")
            if not expected or actual != expected:
                raise RuntimeError(f"Expected corpus {expected!r}, server reports {actual!r}")
        print(f"Connected to retriever server at {retriever_server}")
    else:
        retriever = load_retriever(preset, device=retriever_cfg.get("device"))
        print(f"Loaded retriever with {retriever.index.ntotal} vectors")

    # Results storage
    all_results = {
        'retrieval': {},
        'planner': {},
        'judge': {},
    }

    # Process each dataset
    for dataset_name, dataset_config in DATASETS.items():
        print(f"\n{'='*60}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'='*60}")

        # Load data
        data = read_dataset(dataset_config["path"])
        print(f"Loaded {len(data)} samples")

        # Determine retrieval modes for this dataset
        # Default: ["direct", "decomposed"] if has planners, otherwise just ["direct"]
        # If has_human_subquestions, also include "annotated"
        default_modes = ["direct"]
        if PLANNERS:
            default_modes.append("decomposed")
        if dataset_config.get('has_human_subquestions', False):
            default_modes.append("annotated")

        retrieval_modes = dataset_config.get('retrieval_modes', default_modes)
        print(f"Retrieval modes: {retrieval_modes}")

        step_idx = 1

        # 1. Direct retrieval (if enabled)
        if "direct" in retrieval_modes:
            print(f"\n[{step_idx}] Direct retrieval...")
            direct_metrics, direct_summary = evaluate_direct(
                data, retriever, top_k, nprobe, match_method, retrieval_workers
            )
            all_results['retrieval'][f'{dataset_name}_direct'] = direct_summary
            direct_output_dir = get_output_path('direct', dataset_name)
            save_retrieval_results(direct_metrics, direct_output_dir, 'results')
            step_idx += 1
        else:
            print(f"\n[Skipped] Direct retrieval (not in retrieval_modes)")

        # 2. Human subquestions (if available and enabled)
        if "annotated" in retrieval_modes:
            if dataset_config.get('has_human_subquestions', False):
                print(f"\n[{step_idx}] Human-annotated subquestions...")
                human_subqs = [extract_human_subquestions(item) for item in data]
                human_metrics, human_summary = evaluate_decomposed(
                    data, human_subqs, retriever, top_k, nprobe, match_method, deduplicate, retrieval_workers
                )
                all_results['retrieval'][f'{dataset_name}_annotated'] = human_summary
                annotated_output_dir = get_output_path('annotated', dataset_name)
                save_retrieval_results(human_metrics, annotated_output_dir, 'results')
                step_idx += 1
            else:
                print(f"\n[Skipped] Annotated retrieval (has_human_subquestions is False)")
        else:
            print(f"\n[Skipped] Annotated retrieval (not in retrieval_modes)")

        # 3. Evaluate each planner (if decomposed mode is enabled)
        if "decomposed" in retrieval_modes:
            for planner_name, planner_config in PLANNERS.items():
                print(f"\n[{step_idx}] {planner_name} planner...")
                # Get output name from config, default to planner_name
                output_name = planner_config.get('output_name', planner_name)
                planner_output_dir = get_output_path(output_name, dataset_name)

                try:
                    if config.get("pregenerated"):
                        planner_outputs = load_planner_outputs(data, planner_config["path"])
                    else:
                        planner_outputs = run_planner_inference(
                            data, planner_name, planner_workers, retry_config
                        )
                    save_planner_outputs(planner_outputs, planner_output_dir, 'planner')

                    planner_subqs = [o['subquestions'] for o in planner_outputs]
                    planner_metrics, planner_summary = evaluate_decomposed(
                        data, planner_subqs, retriever, top_k, nprobe, match_method, deduplicate, retrieval_workers
                    )
                    all_results['retrieval'][f'{dataset_name}_{planner_name}'] = planner_summary
                    formats = [o["format_score"] for o in planner_outputs]
                    all_results['planner'][f'{dataset_name}_{planner_name}'] = {
                        'avg_format_score': sum(formats) / len(formats) if None not in formats else None,
                        'avg_subquestions': sum(len(o['subquestions']) for o in planner_outputs) / len(planner_outputs),
                    }
                    save_retrieval_results(planner_metrics, planner_output_dir, 'results')

                    # Judge evaluation for this planner
                    print(f"  Running judge evaluation for {planner_name}...")
                    judge_results = run_judge_evaluation(planner_outputs, judge_workers, retry_config)
                    if len(judge_results) != len(planner_outputs):
                        raise ValueError("Expected one judgment per plan")
                    all_results['judge'][f'{dataset_name}_{planner_name}'] = aggregate_judge_metrics(judge_results)
                    save_judge_results(judge_results, planner_outputs, planner_output_dir, 'judge')

                except Exception as exc:
                    raise RuntimeError(
                        f"Incomplete {dataset_name}/{planner_name} evaluation: {exc}"
                    ) from exc

                step_idx += 1
        else:
            print(f"\n[Skipped] Decomposed retrieval with planners (not in retrieval_modes)")

    # Save summary to timestamped output dir
    summary_path = os.path.join(base_output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Generate report
    generate_report(all_results, base_output_dir)

    print(f"\n{'='*60}")
    print("Evaluation Complete!")
    print(f"{'='*60}")
    print(f"Output directory: {base_output_dir}")
    print(f"\nResults saved to:")
    print(f"  - Direct: {base_output_dir}/direct/{{dataset}}/")
    print(f"  - Annotated: {base_output_dir}/annotated/{{dataset}}/")
    for planner_name, planner_config in PLANNERS.items():
        output_name = planner_config.get('output_name', planner_name)
        print(f"  - {planner_name}: {base_output_dir}/{output_name}/{{dataset}}/")

    return all_results


# ============================================================
# File I/O
# ============================================================

def save_retrieval_results(metrics: List[Dict], output_dir: str, prefix: str):
    """Save retrieval results to CSV and JSONL."""
    # CSV
    csv_path = os.path.join(output_dir, f'{prefix}.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['id', 'question', 'recall', 'precision', 'hit', 'mrr',
                      'num_gold_docs', 'num_retrieved_docs', 'num_matched_docs']
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for m in metrics:
            writer.writerow(m)

    # JSONL
    jsonl_path = os.path.join(output_dir, f'{prefix}.jsonl')
    with open(jsonl_path, 'w') as f:
        for m in metrics:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')


def save_planner_outputs(outputs: List[Dict], output_dir: str, prefix: str):
    """Save planner outputs to JSONL."""
    path = os.path.join(output_dir, f'{prefix}.jsonl')
    with open(path, 'w') as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + '\n')


def save_judge_results(judge_results: List[Dict], planner_outputs: List[Dict], output_dir: str, prefix: str):
    """Save judge results to CSV."""
    csv_path = os.path.join(output_dir, f'{prefix}_judge.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['question', 'format_score', 'qualifiers_preservation', 'entity_boxing',
                      'disambiguation', 'decomposition_logic', 'overall_score', 'num_subquestions']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p_out, j_res in zip(planner_outputs, judge_results):
            writer.writerow({
                'question': p_out['question'][:100],
                'format_score': p_out['format_score'],
                'qualifiers_preservation': j_res['qualifiers_preservation'],
                'entity_boxing': j_res['entity_boxing'],
                'disambiguation': j_res['disambiguation'],
                'decomposition_logic': j_res['decomposition_logic'],
                'overall_score': j_res['overall_score'],
                'num_subquestions': len(p_out['subquestions']),
            })


def generate_report(results: Dict, output_dir: str):
    """Generate markdown report."""
    report_path = os.path.join(output_dir, 'report.md')

    with open(report_path, 'w') as f:
        f.write("# Retriever Evaluation Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Executive Summary
        f.write("## Executive Summary\n\n")

        # Retrieval Results Table
        f.write("## Retrieval Results\n\n")
        f.write("| Dataset | Mode | Recall | Hit Rate | MRR | Perfect Recall |\n")
        f.write("|---------|------|--------|----------|-----|----------------|\n")

        for key, metrics in sorted(results['retrieval'].items()):
            if 'error' in metrics:
                f.write(f"| {key} | - | ERROR | - | - | - |\n")
            else:
                dataset, mode = key.rsplit('_', 1)
                f.write(f"| {dataset} | {mode} | {metrics['avg_recall']:.3f} | {metrics['hit_rate']:.3f} | {metrics['avg_mrr']:.3f} | {metrics['perfect_recall_rate']:.3f} |\n")

        f.write("\n")

        # Planner Quality Table
        f.write("## Planner Quality\n\n")
        f.write("| Dataset | Planner | Format | Avg Subqs | Qual Pres | Entity Box | Disambig | Decomp Logic | Overall |\n")
        f.write("|---------|---------|--------|-----------|-----------|------------|----------|--------------|--------|\n")

        for key in sorted(results['planner'].keys()):
            p_metrics = results['planner'][key]
            j_metrics = results['judge'].get(key, {})
            dataset, planner = key.rsplit('_', 1)
            value = p_metrics.get("avg_format_score")
            display = "N/A" if value is None else f"{value:.3f}"
            f.write(f"| {dataset} | {planner} | {display} | {p_metrics.get('avg_subquestions', 0):.1f} | ")
            f.write(f"{j_metrics.get('avg_qualifiers_preservation', 0):.3f} | {j_metrics.get('avg_entity_boxing', 0):.3f} | ")
            f.write(f"{j_metrics.get('avg_disambiguation', 0):.3f} | {j_metrics.get('avg_decomposition_logic', 0):.3f} | ")
            f.write(f"{j_metrics.get('avg_overall_score', 0):.3f} |\n")

        f.write("\n")

        # Improvement Analysis
        f.write("## Improvement Analysis\n\n")
        f.write("### Retrieval Recall: Direct vs Decomposed\n\n")

        for dataset in DATASETS.keys():
            direct_key = f'{dataset}_direct'
            direct = results['retrieval'].get(direct_key, {})

            if 'avg_recall' in direct:
                f.write(f"**{dataset}**:\n")
                f.write(f"- Direct: {direct['avg_recall']:.3f}\n")

                # Dynamically list all planners
                for planner_name in PLANNERS.keys():
                    planner_key = f'{dataset}_{planner_name}'
                    planner_result = results['retrieval'].get(planner_key, {})
                    if 'avg_recall' in planner_result:
                        delta = planner_result['avg_recall'] - direct['avg_recall']
                        f.write(f"- {planner_name}: {planner_result['avg_recall']:.3f} ({delta:+.3f})\n")

                f.write("\n")

    print(f"Report saved to: {report_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Comprehensive Retriever Evaluation")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="retriever/eval",
        help="Config file name (without .yaml)"
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Skip automatic server launching"
    )
    parser.add_argument("--dataset", help="Evaluation JSONL for pre-generated mode")
    parser.add_argument("--planner-outputs", help="Saved planner.jsonl for pre-generated mode")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if not config:
        parser.error(f"Missing evaluation config: {args.config}")
    if config.get("pregenerated"):
        if not args.dataset or not args.planner_outputs:
            parser.error("Provide --dataset and --planner-outputs for pre-generated mode")
        try:
            load_planner_outputs(read_dataset(args.dataset), args.planner_outputs)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config["planner_outputs"] = args.planner_outputs
        config["datasets"] = {"questions": {"path": args.dataset, "retrieval_modes": ["decomposed"]}}
        config["planners"] = {}
    elif args.dataset or args.planner_outputs:
        parser.error("Use --config retriever/eval_pregenerated with these input options")

    # Launch servers if needed
    launched_processes = []
    if not args.no_launch:
        print("=" * 60)
        print("Checking/Launching Servers")
        print("=" * 60)
        launched_processes = ensure_servers_running(config)
        print()

    try:
        # Run evaluation (output directory is configured in YAML)
        run_comprehensive_evaluation(config)
    finally:
        # Cleanup if configured
        if config.get("server_launch", {}).get("cleanup_servers", False) and launched_processes:
            print("\nCleaning up launched servers...")
            cleanup_servers(launched_processes)

    return 0


if __name__ == "__main__":
    sys.exit(main())
