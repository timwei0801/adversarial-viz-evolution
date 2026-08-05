#!/usr/bin/env bash
# exp29 (audit EXP-1, warm-start) post-hoc headline eval: full-test (n=2343) LIVE
# extract + score for the HOLD-vs-REGRESS checkpoints, directly comparable to the
# offline warm anchor (0.8007) and exp28 fresh-init (frozen-live 0.7742 -> ep9 0.7156).
# v25cls_eval.py uses identical metric defs across all of these.
#
# Pairs evaluated (adapter, head, tag):
#   warm  = offline Step-3 epoch_8 critic (the warm-start point; expect ~0.8007/0.7223)
#   ep2   = subset hold-peak
#   ep5   = last hold epoch
#   ep9   = regressed endpoint
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
CK=outputs/exp29_redcombo_vlora_warmstart/head_ckpts

eval_pair () {
  local ADAPTER="$1" HEAD="$2" TAG="$3"
  local FEAT="data/v25cls_features_test_exp29_${TAG}.pt"
  local OUT="experiments/results/exp29_fulltest_${TAG}.json"
  echo "=== [$TAG] extract full-test LIVE features (adapter=$ADAPTER) ==="
  PYTHONUNBUFFERED=1 $PY experiments/v25cls_train_vlora.py \
    --mode extract --gpu 1 --adapter "$ADAPTER" \
    --split test --out "$FEAT" --batch-size 4
  echo "=== [$TAG] score with head=$HEAD ==="
  CUDA_VISIBLE_DEVICES=1 $PY experiments/v25cls_eval.py \
    --head "$HEAD" --test-features "$FEAT" --out "$OUT" --adapter-name "exp29_$TAG"
  echo "=== [$TAG] DONE -> $OUT ==="
}

eval_pair outputs/exp25cls_vlora/epoch_8/lora_adapter outputs/exp25cls_vlora/epoch_8/head.pt warm
eval_pair "$CK/adapter_ep2" "$CK/head_ep2.pt" ep2
eval_pair "$CK/adapter_ep5" "$CK/head_ep5.pt" ep5
eval_pair "$CK/adapter_ep9" "$CK/head_ep9.pt" ep9
echo "ALL EXP29 POSTHOC EVALS DONE"

# ── 論文待改清單自動連動（不改 .tex，只產 docs/handoff/thesis-update-todo-<date>.md）──
bash scripts/refresh_thesis_diff.sh || true
