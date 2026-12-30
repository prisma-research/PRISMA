#!/usr/bin/env bash
# Build optional ms-swift SFT data from one timestamped training collection.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: bash scripts/inspector/run_full_pipeline.sh [RUN_DIR]" >&2
    exit 2
fi
run_dir=${1:-data/data_train/inspection}
output=data/data_train/inspector/em1_inspector_sft_train.jsonl
tools=scripts/inspector
phases=(context_inspector reasoning_inspector)

# Validate the measured traces before loading the local judge.
for phase in "${phases[@]}"; do
    python "$tools/compute_trajectory_outcomes.py" \
        --inspections "$run_dir/${phase}_raw.jsonl" \
        --traces "$run_dir/full_traces.jsonl" \
        --output "$run_dir/${phase}_outcomes.json"
done

if [[ -z ${LOCAL_JUDGE_URL:-} ]]; then
    bash "$tools/start_judge_server.sh"
fi
for phase in "${phases[@]}"; do
    bash "$tools/annotate_${phase}.sh" "$run_dir/${phase}_raw.jsonl" \
        "$run_dir/${phase}_annotated.jsonl" "$run_dir/${phase}_outcomes.json"
    bash "$tools/filter_${phase}.sh" "$run_dir/${phase}_annotated.jsonl" \
        "$run_dir/${phase}_filtered_2500.jsonl" 2500
done
bash "$tools/prepare_sft.sh" "$run_dir/context_inspector_filtered_2500.jsonl" \
    "$run_dir/reasoning_inspector_filtered_2500.jsonl" "$output"
python "$tools/verify_data_format.py" --file "$output"
