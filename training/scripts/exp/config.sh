#!/bin/bash
# Experiment Configuration
# Source this file: source scripts/exp/config.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MUSIQUE_500="${PROJECT_ROOT}/data/data_conversation/main/musique_500_final_dev.jsonl"
HOTPOT_500="${PROJECT_ROOT}/data/data_conversation/main/hotpot_500_dev_final.jsonl"
TWOWIKI_500="${PROJECT_ROOT}/data/data_conversation/main/2wiki_500_dev_final.jsonl"

NQ_500="${PROJECT_ROOT}/data/data_conversation/main/NQ_final_500_dev.jsonl"

# Additional domain-specific datasets from data/others
CHEMISTRY_150="${PROJECT_ROOT}/data/others/chemistry_multihop_150.jsonl"
FOOD_150="${PROJECT_ROOT}/data/others/food_multihop_150.jsonl"
GAME_150="${PROJECT_ROOT}/data/others/game_multihop_150.jsonl"
GEOGRAPHY_150="${PROJECT_ROOT}/data/others/geography_multihop_150.jsonl"
MUSIC_150="${PROJECT_ROOT}/data/others/music_multihop_150.jsonl"
BAMBOOGLE_125="${PROJECT_ROOT}/data/data_conversation/main/bamboogle_test.jsonl"
MULTIHOPRAG_500="${PROJECT_ROOT}/data/data_conversation/main/multihoprag_500_test.jsonl"

# Select model names as registered by the three inference servers.
PLANNER_MODEL="${PLANNER_MODEL:-}"
SOLVER_MODEL="${SOLVER_MODEL:-}"
INSPECTOR_MODEL="${INSPECTOR_MODEL:-}"
PLANNER_PORT="${PLANNER_PORT:-8001}"
SOLVER_PORT="${SOLVER_PORT:-8002}"
INSPECTOR_PORT="${INSPECTOR_PORT:-8003}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8010}"

# Extract dataset name from path
# musique500 from .../musique_500_final_dev.jsonl
extract_dataset_name() {
    local dataset_path=$1
    local filename=$(basename "$dataset_path" .jsonl)
    case $filename in
        *musique*500*) echo "musique500" ;;
        *hotpot*500*) echo "hotpot500" ;;
        *2wiki*500*) echo "2wiki500" ;;
        *NQ*500*) echo "nq500" ;;
        *chemistry*150*) echo "chemistry150" ;;
        *food*150*) echo "food150" ;;
        *game*150*) echo "game150" ;;
        *geography*150*) echo "geography150" ;;
        *music*150*) echo "music150" ;;
        *bamboogle*) echo "bamboogle125" ;;
        *multihoprag*500*) echo "multihoprag500" ;;
        *multihoprag*) echo "multihoprag2556" ;;
        *) echo "$filename" ;;
    esac
}
