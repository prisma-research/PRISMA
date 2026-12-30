"""
Planner Dataset Generator

Generates training and test data for planner:
1. GRPO training data from solver GRPO dataset
2. Test/evaluation data from original datasets (hotpotqa, two_wiki, musique)

The planner decomposes multi-hop questions into subquestions.
"""

import json
import os
import random
import argparse
import sys
import re

# Add parent directory to path to import PlannerPrompt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from src.preprocess.prompts.planner import PlannerPrompt
from src.preprocess.utils.subquestion_counter import (
    load_annotated_data,
    count_subquestions_from_annotated,
    infer_subquestion_count,
)


def load_and_process_original_data(data_path, planner_prompt, limit, name):
    """
    Load and process original dataset for planner evaluation.

    Args:
        data_path: Path to original dataset JSONL file
        planner_prompt: PlannerPrompt instance
        limit: Maximum number of samples to process
        name: Dataset name

    Returns:
        List of processed data items in planner format
    """
    data = []

    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            data.append(item)

    print(f'Loaded {len(data)} items from {data_path}')

    # Shuffle and limit
    random.shuffle(data)
    data = data[:limit]

    processed_data = []

    for item in data:
        # Extract question directly from original data
        question = item['question']
        question_type = item.get('question_type', 'unknown')

        # Get system and user prompts using planner template
        system_prompt = planner_prompt.get_system_prompt()
        user_prompt = planner_prompt.get_user_prompt(question=question)

        # Format data in ms-swift format with messages
        processed_item = {
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}
            ],
            'question': question,
            'question_type': question_type,
            'name': name,
        }

        processed_data.append(processed_item)

    return processed_data


def convert_solver_to_planner_format(solver_grpo_path, planner_prompt, annotated_data_path=None):
    """
    Convert solver GRPO dataset to planner GRPO format.

    Reuses the same questions but with planner-specific prompts.
    Records the source of each subquestion count alongside the reward fields.

    Args:
        solver_grpo_path: Path to solver GRPO JSONL file
        planner_prompt: PlannerPrompt instance
        annotated_data_path: Optional path to annotated data with subquestions (default: musique annotated)

    Returns:
        List of processed data items in MS-Swift GRPO format for planner
    """
    data = []

    with open(solver_grpo_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            data.append(item)

    print(f'Loaded {len(data)} questions from solver GRPO dataset: {solver_grpo_path}')

    # Load annotated data if available (for gold subquestion counts)
    annotated_map_by_question = {}
    if annotated_data_path and os.path.exists(annotated_data_path):
        print(f'Loading annotated data from: {annotated_data_path}')
        annotated_map_by_id = load_annotated_data(annotated_data_path)
        # Create question text -> data mapping for matching
        for qid, data_item in annotated_map_by_id.items():
            question_text = data_item.get('question', '').strip().lower()
            count = count_subquestions_from_annotated(qid, annotated_map_by_id)
            if count is not None:
                annotated_map_by_question[question_text] = count
        print(f'Loaded {len(annotated_map_by_question)} annotated questions')
    else:
        print('No annotated data provided, will use heuristic subquestion counts')

    processed_data = []
    matched_count = 0
    heuristic_count = 0

    for item in data:
        # Extract question from user message
        user_content = item['messages'][1]['content']
        # Parse question from XML: <question>...</question>
        question_match = re.search(r'<question>(.*?)</question>', user_content, re.DOTALL)
        if not question_match or not question_match.group(1).strip():
            raise ValueError("Solver messages must include a nonempty <question>")
        question = question_match.group(1).strip()

        question_type = item.get('question_type', 'unknown')
        name = item.get('name', 'unknown')

        # Get system and user prompts using planner template
        system_prompt = planner_prompt.get_system_prompt()
        user_prompt = planner_prompt.get_user_prompt(question=question)

        count = annotated_map_by_question.get(question.lower())
        if count is None:
            count = infer_subquestion_count(question, question_type)
            count_source = "heuristic"
            heuristic_count += 1
        else:
            count_source = "annotated"
            matched_count += 1

        # Extract gold supporting facts from solver data
        # The solver data already has supporting_facts with titles
        gold_supporting_facts = []
        if 'supporting_facts' in item:
            gold_supporting_facts = [fact.get('title') for fact in item['supporting_facts'] if 'title' in fact]

        # Format data in ms-swift GRPO format with messages
        processed_item = {
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt}
            ],
            'question': question,
            'question_type': question_type,
            'name': name,
            'gold_subquestion_count': count,
            'subquestion_count_source': count_source,
            'gold_supporting_facts': gold_supporting_facts,
        }

        processed_data.append(processed_item)

    print(f'\nSubquestion count sources:')
    print(f'  - Matched to annotations: {matched_count}')
    print(f'  - Using heuristics: {heuristic_count}')

    return processed_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate planner training and test datasets')
    parser.add_argument('--source-type', type=str, choices=['solver_grpo', 'original'],
                        default='solver_grpo',
                        help='Source data type: solver_grpo for GRPO training, original for test sets')

    # For solver_grpo mode
    parser.add_argument('--solver-grpo-path', type=str,
                        default='data/data_train/grpo/grpo_25000.jsonl',
                        help='Path to solver GRPO dataset')
    parser.add_argument('--output-name', type=str, default='planner_grpo_train',
                        help='Output filename for planner GRPO training data')
    parser.add_argument('--grpo-output-dir', type=str, default='data/data_train/planner_grpo',
                        help='Output directory for GRPO training data')
    parser.add_argument('--annotated-data-path', type=str,
                        default='data/original/musique/subquestions_annotated_1_1000_complete.jsonl',
                        help='Path to annotated data with gold subquestions')

    # For original mode
    parser.add_argument('--datasets', nargs='+', default=['hotpotqa', 'two_wiki', 'musique'],
                        help='List of dataset names to process (for original mode)')
    parser.add_argument('--test-limit', type=int, default=500,
                        help='Number of test examples per dataset')

    args = parser.parse_args()

    random.seed(123456)

    # Initialize planner prompt
    planner_prompt = PlannerPrompt()

    if args.source_type == 'solver_grpo':
        # Mode 1: Convert solver GRPO to planner GRPO format
        solver_grpo_path = args.solver_grpo_path
        output_name = args.output_name
        output_dir = args.grpo_output_dir
        annotated_data_path = args.annotated_data_path

        # Validate solver GRPO path exists
        if not os.path.exists(solver_grpo_path):
            raise FileNotFoundError(f"Solver GRPO dataset not found: {solver_grpo_path}")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        print(f'\n{"="*60}')
        print(f'Converting Solver GRPO Dataset to Planner Format')
        print(f'{"="*60}')

        # Convert solver GRPO data to planner format
        planner_data = convert_solver_to_planner_format(
            solver_grpo_path=solver_grpo_path,
            planner_prompt=planner_prompt,
            annotated_data_path=annotated_data_path
        )

        # Save planner GRPO training data
        output_path = os.path.join(output_dir, f'{output_name}.jsonl')
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in planner_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f'\n{"="*60}')
        print(f'Planner GRPO Dataset Generation Complete')
        print(f'{"="*60}')
        print(f'Source: {solver_grpo_path}')
        print(f'Total samples: {len(planner_data)}')
        print(f'Output file: {output_path}')
        print(f'{"="*60}')

    elif args.source_type == 'original':
        # Mode 2: Generate test sets from original datasets
        datasets = args.datasets
        test_limit = args.test_limit

        print(f'\n{"="*60}')
        print(f'Generating Planner Test Sets from Original Datasets')
        print(f'{"="*60}')

        # Use absolute paths relative to the script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_root = os.path.join(script_dir, '../../..')

        # Process each dataset
        for name in datasets:
            print(f'\n{"="*60}')
            print(f'Processing dataset: {name} (test_limit: {test_limit})')
            print(f'{"="*60}')

            # Path to original dev data
            dev_datapath = os.path.join(data_root, f'data/original/{name}/dev.jsonl')

            if not os.path.exists(dev_datapath):
                print(f'Warning: {dev_datapath} not found, skipping...')
                continue

            # Process test data for planner
            test_data = load_and_process_original_data(
                data_path=dev_datapath,
                planner_prompt=planner_prompt,
                limit=test_limit,
                name=name
            )

            print(f'Processed test data size: {len(test_data)}')

            # Save planner test data
            conversation_dir = os.path.join(data_root, f'data/data_conversation/{name}')
            os.makedirs(conversation_dir, exist_ok=True)

            output_path = os.path.join(conversation_dir, 'planner_test.jsonl')
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in test_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')

            print(f'Saved planner test data to: {output_path}')

        print(f'\n{"="*60}')
        print('Planner Test Dataset Generation Complete')
        print(f'{"="*60}')
        print(f'Datasets processed: {", ".join(datasets)}')
        print(f'Test samples per dataset: {test_limit}')
        print(f'Output location: data/data_conversation/{{dataset}}/planner_test.jsonl')
        print(f'{"="*60}')
