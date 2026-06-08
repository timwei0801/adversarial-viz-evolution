#!/usr/bin/env bash
# exp32 (EXP-2 FRESH-from-scratch) single-seed full run: clean -> train 20 ep.
# Usage: bash experiments/exp32_run_seed.sh <SEED> [MAX_EPOCHS]
#   MAX_EPOCHS optional: pass 1 for the wiring smoke (steps/epoch ~129 print).
# Requires the Red VL-3B vLLM server already up on :8001 (scripts/start_vllm_exp31.sh).
# NOTE: do NOT set HF_HUB_OFFLINE=1 here. Training resolves the Red VL-3B + Blue
#   VL-7B-bnb-4bit via an HF API call (model-id resolution), which offline mode
#   BLOCKS -> "All model candidates failed" in the Red GRPO worker + Red cold-start.
#   exp31 trained ONLINE (no offline flag) across 3 seeds with no telemetry crash.
#   HF_HUB_OFFLINE=1 is for the POST-HOC eval only (cached base + local adapter,
#   no resolution call) — set there, not here.
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
SEED="${1:?usage: exp32_run_seed.sh <SEED> [MAX_EPOCHS]}"
MAX_EPOCHS="${2:-}"
EXP=exp32_exp2fresh_3seed
CFG=experiments/configs/${EXP}_seed${SEED}.yaml
[ -f "$CFG" ] || { echo "config missing: $CFG"; exit 1; }

export PYTHONUNBUFFERED=1

echo "=== [seed $SEED] MANDATORY clean wipe (avoid silent dual-GRPO resume + ckpt collision) ==="
rm -rf "outputs/${EXP}_seed${SEED}" \
       "checkpoints/${EXP}_seed${SEED}" \
       "logs/${EXP}_seed${SEED}" \
       "outputs/${EXP}/blue-agent-evolved_lora_checkpoints_seed${SEED}" \
       "outputs/${EXP}/red-agent-evolved_lora_checkpoints_seed${SEED}" \
       "outputs/${EXP}/blue-agent-evolved_gguf_models_seed${SEED}" \
       "outputs/${EXP}/red-agent-evolved_gguf_models_seed${SEED}"
mkdir -p "logs/exp32_full"

echo "=== [seed $SEED] vLLM health check ==="
curl -s --max-time 5 http://localhost:8001/v1/models | grep -q "Qwen2.5-VL-3B" \
  && echo "vLLM OK" || { echo "vLLM NOT UP — start scripts/start_vllm_exp31.sh first"; exit 1; }

if [ -n "$MAX_EPOCHS" ]; then
  echo "=== [seed $SEED] SMOKE launch (--max-epochs $MAX_EPOCHS) ==="
  LOG="logs/exp32_full/seed${SEED}_smoke.log"
  $PY experiments/exp7_vl7b_adversarial.py \
    --config "$CFG" --seed "$SEED" --max-epochs "$MAX_EPOCHS" 2>&1 | tee "$LOG"
else
  echo "=== [seed $SEED] launch training (20 epochs) ==="
  LOG="logs/exp32_full/seed${SEED}.log"
  $PY experiments/exp7_vl7b_adversarial.py \
    --config "$CFG" --seed "$SEED" 2>&1 | tee "$LOG"
fi
echo "=== [seed $SEED] DONE -> $LOG ==="
echo "head_ckpts:"; ls outputs/${EXP}_seed${SEED}/head_ckpts/ 2>/dev/null | sort -V | head
