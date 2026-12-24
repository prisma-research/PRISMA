"""
Planner SFT Dataset Generator

Generates SFT training data with filled decomposition responses.
Can use ground truth decompositions or generate synthetic ones using GPT-4.
"""

import json
import os
import random
import argparse
import sys
import time


# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from src.preprocess.prompts.planner import PlannerPrompt


def generate_decomposition_with_gpt4(question: str, planner_prompt: PlannerPrompt) -> str:
    """Generate an optional decomposition only when --use-gpt4 was requested."""
    from openai import OpenAI

    client = OpenAI()
    system_prompt = planner_prompt.get_system_prompt()
    user_prompt = planner_prompt.get_user_prompt(question=question)

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,  # Low temperature for consistent, high-quality outputs
        max_tokens=500,
    )

    return response.choices[0].message.content.strip()


def load_and_process_data(data_path, planner_prompt, limit, name, use_gpt4=False):
    """
    Load and process data for planner SFT training.

    Args:
        data_path: Path to source JSONL file
        planner_prompt: PlannerPrompt instance
        limit: Maximum number of samples (None for all)
        name: Dataset name
        use_gpt4: If True, generate decompositions with GPT-4

    Returns:
        List of processed data items in MS-Swift SFT format
    """
    data = []

    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            data.append(item)

    print(f'Loaded data from {data_path}, total: {len(data)}, limit: {limit}')

    random.shuffle(data)
    if limit is not None:
        data = data[:limit]

    processed_data = []

    for i, item in enumerate(data):
        question = item['question']
        question_type = item.get('question_type', 'unknown')

        # Get system and user prompts
        system_prompt = planner_prompt.get_system_prompt()
        user_prompt = planner_prompt.get_user_prompt(question=question)

        # Get or generate assistant response
        if 'decomposition' in item and not use_gpt4:
            # Use ground truth decomposition if available
            assistant_response = item['decomposition']
        elif use_gpt4:
            # Generate synthetic decomposition with GPT-4
            print(f'Generating decomposition {i+1}/{len(data)} for: {question[:50]}...')
            try:
                assistant_response = generate_decomposition_with_gpt4(question, planner_prompt)
                time.sleep(0.5)  # Rate limiting
            except Exception as e:
                print(f'Error generating decomposition: {e}, skipping...')
                continue
        else:
            # Skip if no ground truth and not using GPT-4
            print(f'Warning: No decomposition available for question, skipping...')
            continue

        # Format data in ms-swift SFT format
        processed_item = {
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
                {'role': 'assistant', 'content': assistant_response}
            ],
            'question': question,
            'question_type': question_type,
            'name': name,
        }

        processed_data.append(processed_item)

    return processed_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['hotpotqa', 'musique', 'two_wiki'],
                        help='List of dataset names to process')
    parser.add_argument('--train-limits', nargs='+', type=int, default=None,
                        help='Max number of training examples per dataset')
    parser.add_argument('--use-gpt4', action='store_true',
                        help='Generate decompositions using GPT-4')
    parser.add_argument('--output-name', type=str, default='planner_sft_train',
                        help='Output filename for SFT training data')
    parser.add_argument('--output-dir', type=str, default='data/data_train/planner_sft',
                        help='Output directory for SFT training data')
    args = parser.parse_args()

    datasets = args.datasets
    train_limits = args.train_limits
    use_gpt4 = args.use_gpt4
    output_name = args.output_name
    output_dir = args.output_dir

    # Validate train_limits
    if train_limits is not None:
        if len(train_limits) != len(datasets):
            raise ValueError(f"--train-limits must have same length as --datasets")
    else:
        train_limits = [None] * len(datasets)

    # Check if GPT-4 is requested but API key not available
    if use_gpt4 and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("--use-gpt4 specified but OPENAI_API_KEY not configured")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Initialize planner prompt
    planner_prompt = PlannerPrompt()

    # Process each dataset
    all_train_data = []

    for dataset_name, limit in zip(datasets, train_limits):
        print(f'\n{"="*60}')
        print(f'Processing dataset: {dataset_name}')
        print(f'Using GPT-4: {use_gpt4}')
        print(f'{"="*60}')

        # Construct data path
        data_path = f'data/data_conversation/{dataset_name}/train.jsonl'

        if not os.path.exists(data_path):
            print(f'Warning: {data_path} does not exist, skipping...')
            continue

        # Process data
        processed = load_and_process_data(
            data_path=data_path,
            planner_prompt=planner_prompt,
            limit=limit,
            name=dataset_name,
            use_gpt4=use_gpt4
        )

        all_train_data.extend(processed)
        print(f'Processed {len(processed)} samples from {dataset_name}')

    # Shuffle combined data
    if not all_train_data:
        print("No annotated decompositions were available. No SFT file written.")
        sys.exit(0)
    random.shuffle(all_train_data)

    # Save merged training data
    output_path = os.path.join(output_dir, f'{output_name}.jsonl')
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in all_train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f'\n{"="*60}')
    print(f'SFT Dataset Generation Complete')
    print(f'{"="*60}')
    print(f'Total samples: {len(all_train_data)}')
    print(f'Output file: {output_path}')
    print(f'{"="*60}')
