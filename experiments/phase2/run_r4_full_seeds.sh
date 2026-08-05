#!/bin/bash
# Blue R4 full run — s123 then s456 (s42 = pilot, reused). Identical args to the
# pilot except --seed/--out. Sequential on GPU 0.
set -e
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
common="--n-datasets 80 --best-of-n 8 --epochs 12 --sft-every 2 --sft-steps 5 \
 --lr 1e-4 --temperature 0.9 --holdout-every 4 --eval-every 2 \
 --critic-path outputs/phase2/stage1_critic_r4.pt \
 --linter-reward --var-check reward --color-check reward \
 --norm-check reward --causal-check reward --errbar-check log --cherry-check log --save-lora"
for seed in 123 456; do
  echo "=== launching seed $seed @ $(date +%H:%M:%S) ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 $PY experiments/phase2/run_phase2.py \
    $common --seed $seed --out outputs/phase2/r4_full_on_s$seed \
    > outputs/phase2/logs/r4_full_s$seed.log 2>&1
  echo "=== seed $seed done @ $(date +%H:%M:%S) exit $? ==="
done
echo "ALL SEEDS DONE"
