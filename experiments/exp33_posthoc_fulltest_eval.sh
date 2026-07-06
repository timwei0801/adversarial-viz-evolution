#!/usr/bin/env bash
# exp33 (vocab20 pilot, GPU-1/A6000 relaunch) post-hoc full-test (n=2343) eval.
# Mirrors experiments/exp30_posthoc_fulltest_eval.sh (same extract+score pipeline)
# so exp33 Blue best-Youden BalAcc / AUC are directly comparable to exp30 seed42.
# Reference (exp30 on-disk): ep0 AUC .746/bestY .683 ; ep19 AUC .797/bestY .719.
# Run AFTER exp33 training completes (GPU 1 free). GPU 1 = A6000 (nvidia index 1).
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
CK=outputs/exp33_redcombo_vocab20_pilot/head_ckpts

eval_pair () {
  local TAG="$1"
  local ADAPTER="$CK/adapter_${TAG}" HEAD="$CK/head_${TAG}.pt"
  local FEAT="data/v25cls_features_test_exp33_${TAG}.pt"
  local OUT="experiments/results/exp33_fulltest_${TAG}.json"
  if [ ! -d "$ADAPTER" ] || [ ! -f "$HEAD" ]; then
    echo "=== [$TAG] SKIP (missing adapter/head: $ADAPTER / $HEAD) ==="
    return 0
  fi
  echo "=== [$TAG] extract full-test LIVE (adapter=$ADAPTER) ==="
  PYTHONUNBUFFERED=1 $PY experiments/v25cls_train_vlora.py \
    --mode extract --gpu 1 --adapter "$ADAPTER" \
    --split test --out "$FEAT" --batch-size 4
  echo "=== [$TAG] score (head=$HEAD) ==="
  CUDA_VISIBLE_DEVICES=1 $PY experiments/v25cls_eval.py \
    --head "$HEAD" --test-features "$FEAT" --out "$OUT" --adapter-name "exp33_$TAG"
  echo "=== [$TAG] DONE -> $OUT ==="
}

# Same epoch subset as exp30 for parity. Override by passing tags as args.
if [ "$#" -gt 0 ]; then TAGS=("$@"); else TAGS=(ep0 ep5 ep11 ep15 ep19); fi
for tag in "${TAGS[@]}"; do
  eval_pair "$tag"
done
echo "ALL EXP33 POSTHOC EVALS DONE"
