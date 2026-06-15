#!/bin/bash
# Blue R5 full 3-seed live confirm — identical args to R4's run_r4_full_seeds.sh
# except --critic-path (r5) and --semantic-check reward (Block C wired). Sequential
# on GPU 0. Self-contained unsloth (no vLLM, no register_adapter).
set -e
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
common="--n-datasets 80 --best-of-n 8 --epochs 12 --sft-every 2 --sft-steps 5 \
 --lr 1e-4 --temperature 0.9 --holdout-every 4 --eval-every 2 \
 --critic-path outputs/phase2/stage1_critic_r5.pt \
 --linter-reward --var-check reward --color-check reward \
 --norm-check reward --causal-check reward --semantic-check reward \
 --errbar-check log --cherry-check log --save-lora"
for seed in 42 123 456; do
  echo "=== launching seed $seed @ $(date +%H:%M:%S) ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 $PY experiments/phase2/run_phase2.py \
    $common --seed "$seed" --out "outputs/phase2/r5_full_on_s$seed" \
    > "outputs/phase2/logs/r5_full_s$seed.log" 2>&1
  echo "=== seed $seed done @ $(date +%H:%M:%S) exit $? ==="
done
echo "ALL SEEDS DONE @ $(date +%H:%M:%S)"
