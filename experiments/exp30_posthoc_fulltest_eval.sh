#!/usr/bin/env bash
# exp30 (audit EXP-2, volume-matched fresh online) post-hoc full-test (n=2343) eval.
# Characterises the CLIMB: does fresh delta-0 online, given ~129 opt-steps/epoch,
# climb its full-test discrimination toward offline 0.80 / past exp28's peak 0.7814?
# Reference points: fresh delta-0 == exp28 frozen-live (AUC 0.7742 / bestY 0.7051);
# exp28 peak ep0 (0.7814/0.7058); offline ceiling (0.8007/0.7223).
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
CK=outputs/exp30_redcombo_vlora_volmatched/head_ckpts

eval_pair () {
  local TAG="$1"
  local ADAPTER="$CK/adapter_${TAG}" HEAD="$CK/head_${TAG}.pt"
  local FEAT="data/v25cls_features_test_exp30_${TAG}.pt"
  local OUT="experiments/results/exp30_fulltest_${TAG}.json"
  echo "=== [$TAG] extract full-test LIVE (adapter=$ADAPTER) ==="
  PYTHONUNBUFFERED=1 $PY experiments/v25cls_train_vlora.py \
    --mode extract --gpu 1 --adapter "$ADAPTER" \
    --split test --out "$FEAT" --batch-size 4
  echo "=== [$TAG] score (head=$HEAD) ==="
  CUDA_VISIBLE_DEVICES=1 $PY experiments/v25cls_eval.py \
    --head "$HEAD" --test-features "$FEAT" --out "$OUT" --adapter-name "exp30_$TAG"
  echo "=== [$TAG] DONE -> $OUT ==="
}

for tag in ep0 ep5 ep11 ep15 ep19; do
  eval_pair "$tag"
done
echo "ALL EXP30 POSTHOC EVALS DONE"

# ── 論文待改清單自動連動（不改 .tex，只產 docs/handoff/thesis-update-todo-<date>.md）──
bash scripts/refresh_thesis_diff.sh || true
