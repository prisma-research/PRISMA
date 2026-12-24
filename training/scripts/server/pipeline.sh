#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

# Serve both experts for pipeline evaluation.
bash scripts/server/planner.sh
bash scripts/server/solver.sh
