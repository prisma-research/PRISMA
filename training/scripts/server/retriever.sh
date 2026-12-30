#!/bin/bash
set -e
source "$(dirname "${BASH_SOURCE[0]}")/service.sh"

PORT=$(prisma_port 8010 "$@")
prisma_start retriever logs/retriever_server.log "$PORT" health 600 \
    python -u src/retriever/server.py --host 127.0.0.1 --port "$PORT" "$@"
