#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../server/service.sh"
prisma_stop inspector_sft_judge
