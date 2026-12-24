#!/bin/bash
# Check status of all inspection pipeline servers
# Usage: ./scripts/server/check_servers.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

# Server ports
PLANNER_PORT=8001
SOLVER_PORT=8002
INSPECTOR_PORT=8003
RETRIEVER_PORT=8010

# Color codes for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check functions
check_server() {
    curl -fs --max-time 5 "http://localhost:$1/v1/models" > /dev/null 2>&1
}

check_retriever() {
    curl -fs --max-time 5 "http://localhost:$1/health" > /dev/null 2>&1
}

get_model_name() {
    local port=$1
    local response=$(curl -fs --max-time 5 "http://localhost:${port}/v1/models" 2>/dev/null)
    if [ -n "$response" ]; then
        echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(data['data'][0]['id'] if data.get('data') else 'unknown')" 2>/dev/null || echo "unknown"
    else
        echo "N/A"
    fi
}

get_retriever_info() {
    local port=$1
    local response=$(curl -fs --max-time 5 "http://localhost:${port}/health" 2>/dev/null)
    if [ -n "$response" ]; then
        echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(f\"{data.get('passages_count', 0):,} passages\")" 2>/dev/null || echo "unknown"
    else
        echo "N/A"
    fi
}

# Display header
echo "=========================================="
echo "Inspection Pipeline Server Status"
echo "=========================================="
echo ""

# Check each server
ALL_RUNNING=true

echo "Port    | Server        | Status      | Info"
echo "--------|---------------|-------------|----------------------------------"

# Planner
if check_server $PLANNER_PORT; then
    MODEL=$(get_model_name $PLANNER_PORT)
    echo -e "$PLANNER_PORT    | Planner       | ${GREEN}✓ Running${NC}   | $MODEL"
else
    echo -e "$PLANNER_PORT    | Planner       | ${RED}✗ Down${NC}      | Not responding"
    ALL_RUNNING=false
fi

# Solver
if check_server $SOLVER_PORT; then
    MODEL=$(get_model_name $SOLVER_PORT)
    echo -e "$SOLVER_PORT    | Solver      | ${GREEN}✓ Running${NC}   | $MODEL"
else
    echo -e "$SOLVER_PORT    | Solver      | ${RED}✗ Down${NC}      | Not responding"
    ALL_RUNNING=false
fi

# Inspector
if check_server $INSPECTOR_PORT; then
    MODEL=$(get_model_name $INSPECTOR_PORT)
    echo -e "$INSPECTOR_PORT    | Inspector     | ${GREEN}✓ Running${NC}   | $MODEL"
else
    echo -e "$INSPECTOR_PORT    | Inspector     | ${RED}✗ Down${NC}      | Not responding"
    ALL_RUNNING=false
fi

# Retriever
if check_retriever $RETRIEVER_PORT; then
    INFO=$(get_retriever_info $RETRIEVER_PORT)
    echo -e "$RETRIEVER_PORT    | Retriever     | ${GREEN}✓ Running${NC}   | $INFO"
else
    echo -e "$RETRIEVER_PORT    | Retriever     | ${RED}✗ Down${NC}      | Not responding"
    ALL_RUNNING=false
fi

echo ""
echo "=========================================="

# Summary
if $ALL_RUNNING; then
    echo -e "${GREEN}All servers are running!${NC}"
    echo ""
    echo "Ready to run evaluation:"
    echo "  python src/pipeline/test_inspection_v35_vllm.py --use-retriever-server --data-path data/data_conversation/pipeline/musique_test.jsonl --num-samples 100"
    exit 0
else
    echo -e "${RED}Some servers are not running!${NC}"
    echo ""
    echo "To start servers:"
    echo "  ./scripts/server/start_all_servers.sh"
    echo ""
    echo "Check logs:"
    echo "  tail -f logs/planner_server.log"
    echo "  tail -f logs/solver_server.log"
    echo "  tail -f logs/inspector_server.log"
    echo "  tail -f logs/retriever_server.log"
    exit 1
fi
