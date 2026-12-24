#!/bin/bash
# Inspector Data Collection
# Uses config from scripts/exp/config.sh

set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# Collector parameters. This shell entry point limits the default sample count.
NUM_SAMPLES=2000
RETRIEVAL_MODE="3stage"
TOP_K=10
STAGE1_K=100
STAGE2_K=30
NPROBE=128
HYBRID_ALPHA=0.65
MAX_RETRIEVAL_EXPANSION=4
MAX_ACCUMULATED_DOCS=20
SOLVER_MAX_DOCS=20
ACCUMULATION_ORDER="recent_first"
REF1_MAX_DOCS=20
REF2_MAX_DOCS=20
REF_MAX_CHARS=0
POSTHOC_MAX_EXPANSION=3
NO_POSTHOC_RETRIEVAL=false
RUN_ALL=false

usage() {
    cat <<USAGE
Usage: $0 (--data-path FILE | --all-datasets) [options]
  --num-samples N                    Limit per dataset ($NUM_SAMPLES)
  --retrieval-mode 3stage|hybrid     $RETRIEVAL_MODE
  --top-k N                          $TOP_K
  --stage1-k N                       $STAGE1_K
  --stage2-k N                       $STAGE2_K
  --nprobe N                         $NPROBE
  --hybrid-alpha A                   $HYBRID_ALPHA
  --max-retrieval-expansion N        $MAX_RETRIEVAL_EXPANSION
  --max-accumulated-docs N           $MAX_ACCUMULATED_DOCS
  --solver-max-docs N                $SOLVER_MAX_DOCS
  --accumulation-order ORDER         $ACCUMULATION_ORDER
  --context-inspector-max-docs N     $REF1_MAX_DOCS
  --reasoning-inspector-max-docs N   $REF2_MAX_DOCS
  --ref-max-chars N                  $REF_MAX_CHARS
  --posthoc-max-expansion N          $POSTHOC_MAX_EXPANSION
  --no-posthoc-retrieval             Disable posthoc retrieval
Use labeled training questions for training traces. --all-datasets runs evaluation.
USAGE
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help|--all-datasets|--no-posthoc-retrieval) ;;
        *) if (( $# < 2 )); then usage >&2; exit 2; fi ;;
    esac
    case $1 in
        --data-path)
            DATASET="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --all-datasets)
            RUN_ALL=true
            shift
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --retrieval-mode)
            RETRIEVAL_MODE="$2"
            shift 2
            ;;
        --top-k)
            TOP_K="$2"
            shift 2
            ;;
        --stage1-k)
            STAGE1_K="$2"
            shift 2
            ;;
        --stage2-k)
            STAGE2_K="$2"
            shift 2
            ;;
        --nprobe)
            NPROBE="$2"
            shift 2
            ;;
        --hybrid-alpha)
            HYBRID_ALPHA="$2"
            shift 2
            ;;
        --max-retrieval-expansion)
            MAX_RETRIEVAL_EXPANSION="$2"
            shift 2
            ;;
        --max-accumulated-docs)
            MAX_ACCUMULATED_DOCS="$2"
            shift 2
            ;;
        --solver-max-docs)
            SOLVER_MAX_DOCS="$2"
            shift 2
            ;;
        --accumulation-order)
            ACCUMULATION_ORDER="$2"
            shift 2
            ;;
        --context-inspector-max-docs|--context_inspector-max-docs)
            REF1_MAX_DOCS="$2"
            shift 2
            ;;
        --reasoning-inspector-max-docs|--reasoning_inspector-max-docs)
            REF2_MAX_DOCS="$2"
            shift 2
            ;;
        --ref-max-chars)
            REF_MAX_CHARS="$2"
            shift 2
            ;;
        --posthoc-max-expansion)
            POSTHOC_MAX_EXPANSION="$2"
            shift 2
            ;;
        --no-posthoc-retrieval)
            NO_POSTHOC_RETRIEVAL=true
            shift
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$RUN_ALL" != true && -z "${DATASET:-}" ]]; then
    echo "Specify --data-path or set DATASET. Use a training split for training traces." >&2
    exit 2
fi

if [[ "$RUN_ALL" != true && ! -s "$DATASET" ]]; then
    echo "Missing or empty dataset: $DATASET" >&2
    exit 2
fi
if [[ "$RUN_ALL" != true ]]; then
    DATASET="$(realpath "$DATASET")"
fi

# Environment setup
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_TRITON_FLASH_ATTN=0
export USE_HF=1

cd "$PROJECT_ROOT"
mkdir -p "${PROJECT_ROOT}/logs"

# Build server URLs from config
PLANNER_URL="http://localhost:$PLANNER_PORT"
SOLVER_URL="http://localhost:$SOLVER_PORT"
INSPECTOR_URL="http://localhost:$INSPECTOR_PORT"
RETRIEVER_URL="http://localhost:$RETRIEVER_PORT"

# Server health check functions
check_llm_server() {
    local port=$1
    curl -fsS --max-time 5 "http://localhost:$port/v1/models" > /dev/null 2>&1
}

check_retriever_server() {
    local port=$1
    curl -fsS --max-time 5 "http://localhost:$port/health" > /dev/null 2>&1
}

# Verify all servers are running
echo "============================================================"
echo "Checking Server Health"
echo "============================================================"

ALL_HEALTHY=true

echo -n "Planner (port $PLANNER_PORT):   "
if check_llm_server $PLANNER_PORT; then
    echo "✓ Running"
else
    echo "✗ Not responding"
    ALL_HEALTHY=false
fi

echo -n "Solver (port $SOLVER_PORT):  "
if check_llm_server $SOLVER_PORT; then
    echo "✓ Running"
else
    echo "✗ Not responding"
    ALL_HEALTHY=false
fi

echo -n "Inspector (port $INSPECTOR_PORT): "
if check_llm_server $INSPECTOR_PORT; then
    echo "✓ Running"
else
    echo "✗ Not responding"
    ALL_HEALTHY=false
fi

echo -n "Retriever (port $RETRIEVER_PORT): "
if check_retriever_server $RETRIEVER_PORT; then
    echo "✓ Running"
else
    echo "✗ Not responding"
    ALL_HEALTHY=false
fi

if [ "$ALL_HEALTHY" = false ]; then
    echo ""
    echo "ERROR: One or more servers are not running."
    echo "Check the model and retriever ports in scripts/exp/config.sh."
    exit 1
fi

echo "============================================================"
echo "All servers healthy!"
echo "============================================================"
echo ""

# Function to run data collection on a single dataset
run_evaluation() {
    local dataset_path=$1
    local dataset_name=$(extract_dataset_name "$dataset_path")
    local output_base="data/output/prisma/${dataset_name}"

    echo "============================================================"
    echo "Starting: $dataset_name"
    echo "============================================================"
    echo "Dataset:            $dataset_path"
    echo "Samples:            $NUM_SAMPLES"
    echo "Output base:        $output_base (Python adds timestamp)"
    echo ""
    echo "Servers:"
    echo "  Planner:          $PLANNER_URL (${PLANNER_MODEL:-auto})"
    echo "  Solver:         $SOLVER_URL (${SOLVER_MODEL:-auto})"
    echo "  Inspector:        $INSPECTOR_URL (${INSPECTOR_MODEL:-auto})"
    echo "  Retriever:        $RETRIEVER_URL"
    echo ""
    echo "Retrieval Config:"
    echo "  Mode:             $RETRIEVAL_MODE"
    echo "  Top-K:            $TOP_K"
    echo "  Stage1-K:         $STAGE1_K"
    echo "  Stage2-K:         $STAGE2_K"
    echo "  Max Expansion:    $MAX_RETRIEVAL_EXPANSION"
    echo "  Solver Max:     $SOLVER_MAX_DOCS"
    echo ""
    echo "Inspection Config:"
    echo "  ContextInspector Max Docs:    $REF1_MAX_DOCS"
    echo "  ReasoningInspector Max Docs:    $REF2_MAX_DOCS"
    echo "  Posthoc Expand:   $POSTHOC_MAX_EXPANSION"
    echo "============================================================"

    # Build Python command
    local cmd=(python src/pipeline/collect_inspector_data_latest.py
        --data-path "$dataset_path"
        --output-dir "$output_base"
        --num-samples "$NUM_SAMPLES"
        --retrieval-mode "$RETRIEVAL_MODE"
        --top-k "$TOP_K"
        --stage1-k "$STAGE1_K"
        --stage2-k "$STAGE2_K"
        --nprobe "$NPROBE"
        --hybrid-alpha "$HYBRID_ALPHA"
        --max-retrieval-expansion "$MAX_RETRIEVAL_EXPANSION"
        --max-accumulated-docs "$MAX_ACCUMULATED_DOCS"
        --solver-max-docs "$SOLVER_MAX_DOCS"
        --accumulation-order "$ACCUMULATION_ORDER"
        --context-inspector-max-docs "$REF1_MAX_DOCS"
        --reasoning-inspector-max-docs "$REF2_MAX_DOCS"
        --ref-max-chars "$REF_MAX_CHARS"
        --posthoc-max-expansion "$POSTHOC_MAX_EXPANSION"
        --planner-url "$PLANNER_URL"
        --solver-url "$SOLVER_URL"
        --inspection-url "$INSPECTOR_URL"
        --retriever-url "$RETRIEVER_URL"
        --use-retriever-server
    )
    if [[ -n "$PLANNER_MODEL" ]]; then cmd+=(--planner-model "$PLANNER_MODEL"); fi
    if [[ -n "$SOLVER_MODEL" ]]; then cmd+=(--solver-model "$SOLVER_MODEL"); fi
    if [[ -n "$INSPECTOR_MODEL" ]]; then cmd+=(--inspector-model "$INSPECTOR_MODEL"); fi
    if [[ "$NO_POSTHOC_RETRIEVAL" == true ]]; then
        cmd+=(--no-posthoc-retrieval)
    fi
    "${cmd[@]}"

    echo ""
    echo "✓ Completed: $dataset_name"
    echo "  Output: $output_base/[timestamp]/"
    echo ""
}

if [ "$RUN_ALL" = true ]; then
    # Centralized log file for all datasets
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    LOG_FILE="${PROJECT_ROOT}/logs/collect_inspector_data_all_datasets_${TIMESTAMP}.log"

    echo "============================================================"
    echo "Inspector Data Collection - All Datasets (Sequential)"
    echo "============================================================"
    echo "Samples per dataset: $NUM_SAMPLES"
    echo "Retrieval mode:      $RETRIEVAL_MODE"
    echo "Models:"
    echo "  Planner:           ${PLANNER_MODEL:-auto}"
    echo "  Solver:          ${SOLVER_MODEL:-auto}"
    echo "  Inspector:         ${INSPECTOR_MODEL:-auto}"
    echo "Log:                 $LOG_FILE"
    echo "============================================================"
    echo ""

    # Run all datasets and save to centralized log
    {
        START_TIME=$(date +%s)

        dataset_count=0
        for dataset in "$MUSIQUE_500" "$HOTPOT_500" "$TWOWIKI_500" "$NQ_500" "$MULTIHOPRAG_500" "$CHEMISTRY_150" "$FOOD_150" "$GAME_150" "$GEOGRAPHY_150" "$MUSIC_150" "$BAMBOOGLE_125"; do
            dataset_count=$((dataset_count + 1))
            echo ""
            echo "============================================================"
            echo "Dataset [$dataset_count/11]"
            echo "============================================================"
            run_evaluation "$dataset"
        done

        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        HOURS=$((ELAPSED / 3600))
        MINUTES=$(((ELAPSED % 3600) / 60))
        SECONDS=$((ELAPSED % 60))

        echo ""
        echo "============================================================"
        echo "All Collections Completed"
        echo "============================================================"
        echo "Total time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
        echo "============================================================"
    } 2>&1 | tee "$LOG_FILE"

else
    # Single dataset mode - individual log file
    DATASET_NAME=$(extract_dataset_name "$DATASET")
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    LOG_FILE="${PROJECT_ROOT}/logs/collect_inspector_data_${DATASET_NAME}_${TIMESTAMP}.log"

    echo "============================================================"
    echo "Inspector Data Collection - Single Dataset"
    echo "============================================================"
    echo "Dataset:             $DATASET_NAME"
    echo "Samples:             $NUM_SAMPLES"
    echo "Models:"
    echo "  Planner:           ${PLANNER_MODEL:-auto}"
    echo "  Solver:          ${SOLVER_MODEL:-auto}"
    echo "  Inspector:         ${INSPECTOR_MODEL:-auto}"
    echo "Log:                 $LOG_FILE"
    echo "============================================================"
    echo ""

    {
        run_evaluation "$DATASET"
        echo "============================================================"
        echo "Collection Complete"
        echo "============================================================"
    } 2>&1 | tee "$LOG_FILE"
fi
