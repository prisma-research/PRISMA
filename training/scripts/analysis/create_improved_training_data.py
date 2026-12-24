#!/usr/bin/env python3
"""
Combine Inspector examples from EM=0 and EM=1 traces with optional stage sampling.
"""

import json
import argparse
import random
import re
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path):
    """Load JSONL file."""
    with open(path, 'r') as f:
        return [json.loads(line) for line in f]


def save_jsonl(data, path):
    """Save JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')


def analyze_distribution(examples):
    """Analyze error stage distribution."""
    error_dist = Counter([ex['gold_has_error'] for ex in examples])
    stage_dist = Counter([ex['gold_error_stage'] for ex in examples])

    return error_dist, stage_dist


def stratified_sample(examples, target_dist, total_samples):
    """Sample examples to match target distribution."""
    # Group by error stage
    by_stage = defaultdict(list)
    for ex in examples:
        stage = ex['gold_error_stage']
        by_stage[stage].append(ex)

    # Sample from each stage
    sampled = []
    for stage, target_pct in target_dist.items():
        target_count = int(total_samples * target_pct)
        available = by_stage.get(stage, [])

        if len(available) >= target_count:
            # Enough examples, sample without replacement
            sampled.extend(random.sample(available, target_count))
        else:
            # Not enough, use all and warn
            sampled.extend(available)
            print(f"Warning: Only {len(available)} examples for stage '{stage}', target was {target_count}")

    return sampled


def balance_error_stages(examples, target_distribution=None):
    """Sample without replacement, up to the target count for each stage."""
    if target_distribution is None:
        target_distribution = {
            "retrieval": 0.50,
            "reasoning": 0.35,
            "none": 0.10,
            "extraction": 0.04,
            "subquestion": 0.01,
        }

    total_samples = len(examples)
    return stratified_sample(examples, target_distribution, total_samples)


def create_hard_negatives(correct_examples, num_samples=500):
    """Augment error-free Inspector prompts with common answer variations."""
    hard_negatives = []
    patterns = ("Mr.", "Dr.", ",", "Washington", "D.C.")
    for ex in correct_examples[:num_samples]:
        messages = ex.get("messages", [])
        if len(messages) < 2 or messages[0].get("role") != "system":
            raise ValueError("Expected a system prompt and an Inspector user message")
        if messages[-1].get("role") != "user":
            raise ValueError("Expected the last Inspector message to have role user")
        # A comma in the question or passages says nothing about the Solver answer.
        content = messages[-1]["content"].strip()
        answers = re.findall(r"^Extracted Answer:[ \t]*(.*)$", content, re.MULTILINE)
        if not answers:
            answers = re.findall(r"<answer>(.*?)</answer>", content, re.DOTALL)
        answer = answers[-1] if answers else content if "\n" not in content else ""
        if not any(pattern in answer for pattern in patterns):
            continue

        hard_neg = deepcopy(ex)
        hard_neg["gold_has_error"] = False
        hard_neg["gold_error_stage"] = "none"
        hard_neg["messages"][0]["content"] += (
            "\n\nIMPORTANT: Do not penalize for minor variations like abbreviations, "
            "full names, or formatting differences if the core answer is correct."
        )
        hard_negatives.append(hard_neg)

    return hard_negatives


def merge_em0_em1_data(em0_examples, em1_examples, target_ratio=0.4):
    """
    Merge EM=0 and EM=1 examples with target ratio.

    Args:
        em0_examples: Failed trace examples (EM=0)
        em1_examples: Successful trace examples (EM=1)
        target_ratio: Fraction of EM=0 examples in final dataset (default 0.4)
    """
    total_samples = len(em0_examples) + len(em1_examples)

    # Calculate target counts
    target_em0 = int(total_samples * target_ratio)
    target_em1 = total_samples - target_em0

    # Sample
    if len(em0_examples) > target_em0:
        em0_sampled = random.sample(em0_examples, target_em0)
    else:
        em0_sampled = em0_examples
        print(f"Warning: Only {len(em0_examples)} EM=0 examples, target was {target_em0}")

    if len(em1_examples) > target_em1:
        em1_sampled = random.sample(em1_examples, target_em1)
    else:
        em1_sampled = em1_examples

    # Merge and shuffle
    merged = em0_sampled + em1_sampled
    random.shuffle(merged)

    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--em1-data', required=True, help='Current EM=1 training data')
    parser.add_argument('--em0-data', help='EM=0 failed traces (optional)')
    parser.add_argument('--output', required=True, help='Output training data file')
    parser.add_argument('--balance-stages', action='store_true', help='Balance error stage distribution')
    parser.add_argument('--add-hard-negatives', action='store_true', help='Add hard negative examples')
    parser.add_argument('--em0-ratio', type=float, default=0.4, help='Fraction of EM=0 examples (default 0.4)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    random.seed(args.seed)

    # Load EM=1 data
    print(f"Loading EM=1 data from {args.em1_data}...")
    em1_examples = load_jsonl(args.em1_data)
    print(f"Loaded {len(em1_examples)} EM=1 examples")

    error_dist, stage_dist = analyze_distribution(em1_examples)
    print("\nEM=1 distribution:")
    print(f"  Has error: {dict(error_dist)}")
    print(f"  Error stages: {dict(stage_dist)}")

    # Load EM=0 data if provided
    all_examples = list(em1_examples)
    if args.em0_data:
        print(f"\nLoading EM=0 data from {args.em0_data}...")
        em0_examples = load_jsonl(args.em0_data)
        print(f"Loaded {len(em0_examples)} EM=0 examples")

        error_dist, stage_dist = analyze_distribution(em0_examples)
        print("\nEM=0 distribution:")
        print(f"  Has error: {dict(error_dist)}")
        print(f"  Error stages: {dict(stage_dist)}")

        # Merge
        all_examples = merge_em0_em1_data(em0_examples, em1_examples, args.em0_ratio)
        print(f"\nMerged to {len(all_examples)} examples (EM=0 ratio: {args.em0_ratio})")

    # Balance error stages
    if args.balance_stages:
        print("\nBalancing error stage distribution...")
        all_examples = balance_error_stages(all_examples)

        error_dist, stage_dist = analyze_distribution(all_examples)
        print("After balancing:")
        print(f"  Error stages: {dict(stage_dist)}")

    # Add hard negatives
    if args.add_hard_negatives:
        print("\nAdding hard negative examples...")
        correct_examples = [ex for ex in em1_examples if not ex['gold_has_error']]
        hard_negs = create_hard_negatives(correct_examples, num_samples=500)
        all_examples.extend(hard_negs)
        print(f"Added {len(hard_negs)} hard negatives")

    # Final shuffle
    random.shuffle(all_examples)

    # Save
    print(f"\nSaving {len(all_examples)} examples to {args.output}...")
    save_jsonl(all_examples, args.output)

    # Print final distribution
    error_dist, stage_dist = analyze_distribution(all_examples)
    print("\nFinal distribution:")
    print(f"  Has error: {dict(error_dist)}")
    print(f"  Error stages: {dict(stage_dist)}")
    for stage, count in sorted(stage_dist.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(all_examples)
        print(f"    {stage:20s}: {count:6d} ({pct:5.1f}%)")

    print(f"\nDone! Training data saved to: {args.output}")


if __name__ == '__main__':
    main()
