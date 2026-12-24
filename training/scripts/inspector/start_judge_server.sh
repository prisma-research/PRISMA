#!/bin/bash
# Optional local quality judge for Inspector SFT annotations.
# The GRPO trajectory audit uses Qwen3-Max separately.
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../server/service.sh"
mkdir -p logs/inspector
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
prisma_start inspector_sft_judge logs/inspector/judge_server.log 8000 v1/models 300 \
    swift deploy --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --host 127.0.0.1 --port 8000 --infer_backend vllm \
    --vllm_tensor_parallel_size "${#devices[@]}"
