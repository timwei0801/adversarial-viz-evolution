#!/usr/bin/env bash
# Pre-start the Red VL-3B vLLM server for exp31 (EXP-2-stabilized), matching the
# command vllm_client._restart_vllm_with_adapters builds from the exp31 yaml:
#   model VL-3B, gpu_id=1, util 0.45, max-lora-rank 16, max-loras 2, port 8001,
#   max-model-len 8192, --enable-tower-connector-lora, compat-patch PYTHONPATH.
# The trainer will kill+relaunch this (by port) when Red LoRA finetune registers
# its cold-start adapter — pre-starting only guarantees Red's agent-init sees a
# live server (no sticky rule_based fallback).
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="/mnt/nfs/maokao_3/adversarial-viz-evolution/scripts/vllm_compat_patch:${PYTHONPATH:-}"
exec $PY -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-VL-3B-Instruct \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.45 \
    --enable-lora --max-lora-rank 16 --max-loras 2 \
    --port 8001 --dtype bfloat16 --max-model-len 8192 \
    --enable-tower-connector-lora \
    --limit-mm-per-prompt '{"image": 1}'
