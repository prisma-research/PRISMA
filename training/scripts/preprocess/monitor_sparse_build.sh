#!/bin/bash
#
# Monitor Sparse Index Building Progress
#

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOG_FILE="${LOG_DIR:-logs}/sparse_build_multigpu.log"
PROGRESS_FILE="${SHARD_DIR:-${VECTOR_DIR:-data/vector}/sparse_shards}/progress.json"

echo "======================================================================"
echo "Sparse Index Build Monitor"
echo "======================================================================"
echo ""

# Check if process is running
if pgrep -f "build_sparse_multigpu.py" > /dev/null; then
    echo "✓ Build process is RUNNING"
    echo "  PID: $(pgrep -f build_sparse_multigpu.py)"
    echo ""
else
    echo "✗ Build process is NOT running"
    echo ""
fi

# Show progress from progress file
if [ -f "$PROGRESS_FILE" ]; then
    echo "Progress from checkpoint:"
    cat "$PROGRESS_FILE" | python3 -m json.tool 2>/dev/null || cat "$PROGRESS_FILE"
    echo ""
fi

# Show GPU usage
echo "GPU Usage:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "  GPU %s (%s): %s%% util, %s/%s MB\n", $1, $2, $3, $4, $5}'
echo ""

# Show recent log
if [ -f "$LOG_FILE" ]; then
    echo "Recent log (last 20 lines):"
    echo "----------------------------------------------------------------------"
    tail -n 20 "$LOG_FILE"
    echo "----------------------------------------------------------------------"
    echo ""
    echo "Full log: $LOG_FILE"
    echo ""
    echo "Follow log in real-time:"
    echo "  tail -f $LOG_FILE"
else
    echo "Log file not found: $LOG_FILE"
fi

echo ""
echo "======================================================================"
