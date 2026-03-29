#!/usr/bin/env bash
# ============================================================
# vLLM Server 啟動腳本
# Issue #49: Ollama → vLLM 遷移，消除 GGUF 量化導致 JSON 崩壞
#
# Server 環境: 2x NVIDIA A6000 (96GB VRAM)
#   GPU 0: vLLM 推理 (Qwen2.5-14B FP16 ~28GB)
#   GPU 1: 保留給 LoRA 訓練 (Unsloth SFT)
#
# 用法:
#   bash scripts/start_vllm_server.sh              # 預設設定
#   MODEL=Qwen/Qwen2.5-7B-Instruct bash scripts/start_vllm_server.sh  # 自訂模型
# ============================================================

set -euo pipefail

# --- 可覆寫參數 ---
MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"
MAX_LORAS="${MAX_LORAS:-4}"
DTYPE="${DTYPE:-bfloat16}"

# 限制 vLLM 只使用 GPU 0，GPU 1 保留給訓練
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=== Starting vLLM Server ==="
echo "Model:       ${MODEL}"
echo "Port:        ${PORT}"
echo "GPU:         CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "GPU Mem:     ${GPU_MEMORY_UTILIZATION}"
echo "LoRA:        max_rank=${MAX_LORA_RANK}, max_loras=${MAX_LORAS}"
echo "Dtype:       ${DTYPE}"
echo "=========================="

python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --enable-lora \
    --max-lora-rank "${MAX_LORA_RANK}" \
    --max-loras "${MAX_LORAS}" \
    --port "${PORT}" \
    --dtype "${DTYPE}"
