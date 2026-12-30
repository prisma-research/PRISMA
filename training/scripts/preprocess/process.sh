#!/usr/bin/env bash
# Prepare candidate pools from the train splits and evaluation records from dev.
# The GRPO training budgets apply to the subsequently selected records.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
datasets=(hotpotqa two_wiki musique)

for dataset in "${datasets[@]}"; do
    for split in train dev; do
        file="data/original/$dataset/$split.jsonl"
        if [[ ! -s "$file" ]]; then
            echo "Missing $file. Run bash scripts/preprocess/download.sh first." >&2
            exit 1
        fi
    done
done

python -m src.preprocess.dataset.dataset_generator \
    --datasets "${datasets[@]}" \
    --train-limits 10000 10000 5000 \
    --test-limit 500 \
    --grpo-output-name grpo_25000

python -m src.preprocess.dataset.dataset_generator_sft \
    --mode direct \
    --datasets "${datasets[@]}" \
    --output-name sft_2000

# Only annotated training conversations can provide supervised decompositions.
for dataset in "${datasets[@]}"; do
    if [[ -s "data/data_conversation/$dataset/train.jsonl" ]]; then
        python -m src.preprocess.dataset.planner_dataset_generator_sft
        break
    fi
done

python -m src.preprocess.dataset.planner_dataset_generator \
    --solver-grpo-path data/data_train/grpo/grpo_25000.jsonl
python -m src.preprocess.dataset.planner_dataset_generator \
    --source-type original --datasets "${datasets[@]}" --test-limit 500
python -m src.preprocess.dataset.pipeline_dataset_generator --datasets "${datasets[@]}"

# Input for the optional 100-question smoke test.
head -n 100 data/data_conversation/pipeline/musique_test.jsonl > \
    data/data_conversation/pipeline/musique_test_100.jsonl

echo "Solver candidates: data/data_train/grpo/grpo_25000.jsonl"
echo "Planner candidates: data/data_train/planner_grpo/planner_grpo_train.jsonl"
echo "Evaluation records: data/data_conversation/pipeline/*_test.jsonl"
