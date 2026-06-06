#!/usr/bin/env bash
# exp31 (EXP-2-stabilized) single-seed full run: clean -> train 20 ep -> (post-hoc done separately).
# Usage: bash experiments/exp31_run_seed.sh <SEED>
# Requires the Red VL-3B vLLM server already up on :8001 (scripts/start_vllm_exp31.sh).
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
SEED="${1:?usage: exp31_run_seed.sh <SEED>}"
EXP=exp31_exp2stab_warmstart_3seed
CFG=experiments/configs/${EXP}_seed${SEED}.yaml
[ -f "$CFG" ] || { echo "config missing: $CFG"; exit 1; }

echo "=== [seed $SEED] MANDATORY clean wipe (avoid silent dual-GRPO resume + ckpt collision) ==="
rm -rf "outputs/${EXP}_seed${SEED}" \
       "checkpoints/${EXP}_seed${SEED}" \
       "logs/${EXP}_seed${SEED}" \
       "outputs/${EXP}/blue-agent-evolved_lora_checkpoints_seed${SEED}" \
       "outputs/${EXP}/red-agent-evolved_lora_checkpoints_seed${SEED}" \
       "outputs/${EXP}/blue-agent-evolved_gguf_models_seed${SEED}" \
       "outputs/${EXP}/red-agent-evolved_gguf_models_seed${SEED}"
mkdir -p "logs/exp31_full"

echo "=== [seed $SEED] vLLM health check ==="
curl -s --max-time 5 http://localhost:8001/v1/models | grep -q "Qwen2.5-VL-3B" \
  && echo "vLLM OK" || { echo "vLLM NOT UP — start scripts/start_vllm_exp31.sh first"; exit 1; }

echo "=== [seed $SEED] launch training (20 epochs) ==="
LOG="logs/exp31_full/seed${SEED}.log"
PYTHONUNBUFFERED=1 $PY experiments/exp7_vl7b_adversarial.py \
  --config "$CFG" --seed "$SEED" 2>&1 | tee "$LOG"
echo "=== [seed $SEED] TRAINING DONE -> $LOG ==="
echo "head_ckpts:"; ls outputs/${EXP}_seed${SEED}/head_ckpts/ 2>/dev/null | sort -V | head
