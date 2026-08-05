#!/usr/bin/env bash
# exp28 post-hoc headline eval: full-test (n=2343) LIVE extract + score for one
# (adapter, head) pair, directly comparable to the frozen cached baseline (0.7764)
# and Step E ep9 (0.7626) since v25cls_eval.py uses identical metric defs.
#
# Usage: exp28_posthoc_fulltest_eval.sh <adapter_dir> <head_pt> <tag>
set -euo pipefail
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python

ADAPTER="$1"; HEAD="$2"; TAG="$3"
FEAT="data/v25cls_features_test_exp28_${TAG}.pt"
OUT="experiments/results/exp28_fulltest_${TAG}.json"

echo "=== [$TAG] extract full-test LIVE features (adapter=$ADAPTER) ==="
PYTHONUNBUFFERED=1 $PY experiments/v25cls_train_vlora.py \
  --mode extract --gpu 1 \
  --adapter "$ADAPTER" \
  --split test --out "$FEAT" --batch-size 4

echo "=== [$TAG] score with head=$HEAD ==="
CUDA_VISIBLE_DEVICES=1 $PY experiments/v25cls_eval.py \
  --head "$HEAD" \
  --test-features "$FEAT" \
  --out "$OUT" \
  --adapter-name "exp28_$TAG"

echo "=== [$TAG] DONE -> $OUT ==="

# ── 論文待改清單自動連動（不改 .tex，只產 docs/handoff/thesis-update-todo-<date>.md）──
bash scripts/refresh_thesis_diff.sh || true
