#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

# The training judges have independent stop commands.
for role in planner solver inspector planner_base retriever; do
    prisma_stop "$role"
done
