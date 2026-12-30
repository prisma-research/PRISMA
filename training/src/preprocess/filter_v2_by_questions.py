"""Select full Planner records by membership in the filtered question set."""

import json
from pathlib import Path
from tqdm import tqdm


def main():
    # Paths
    data_dir = Path(__file__).parent.parent.parent / "data" / "data_train" / "planner_grpo"
    filtered_path = data_dir / "planner_grpo_train_filtered.jsonl"
    v2_path = data_dir / "planner_grpo_train_v2.jsonl"
    output_path = data_dir / "planner_grpo_train_v2_filtered.jsonl"

    print(f"Loading questions from filtered dataset: {filtered_path}")

    # Step 1: Load all questions from filtered dataset
    filtered_questions = set()
    with open(filtered_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading filtered"):
            data = json.loads(line)
            filtered_questions.add(data['question'])

    print(f"Found {len(filtered_questions)} unique questions in filtered dataset")

    # Step 2: Filter v2 dataset to only keep matching questions
    print(f"\nFiltering v2 dataset: {v2_path}")
    matched_count = 0
    total_count = 0

    with open(v2_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line in tqdm(fin, desc="Filtering"):
            total_count += 1
            data = json.loads(line)

            # Check if this question is in filtered set
            if data['question'] in filtered_questions:
                # Keep the entire v2 sample (with all enhancements)
                fout.write(line)
                matched_count += 1

    print(f"\nResults:")
    print(f"  Total v2 samples: {total_count}")
    print(f"  Matched samples: {matched_count}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
