#!/usr/bin/env bash
# ============================================================
#  refresh_thesis_diff.sh — 實驗跑完 → 論文待改清單（一鍵）
#
#  做兩件事：
#    1. 重生 fused/生成式 的機器可讀數值（run_full_fusion_ablation.py --dump）
#    2. 跑 thesis_diff_check.py → 產出/更新 docs/handoff/thesis-update-todo-<date>.md
#  全程只「產清單」，絕不改任何 .tex。
#
#  ── 如何當 hook 用（你選的「訓練腳本結尾呼叫」）──
#  在實驗/評估主腳本最後加一行（背景跑、不擋主流程、不讓它的錯誤影響實驗退出碼）：
#      bash scripts/refresh_thesis_diff.sh || true
#
#  ── 維護 ──
#  FUSION_INPUTS 是 fused/生成式 的來源 fulltest JSON。
#  跑出更新的「最新分類頭」實驗後，把對應的 fulltest 檔換進來即可（v24f 是生成式 baseline，保留）。
# ============================================================
set -uo pipefail
cd "$(dirname "$0")/.."   # repo root

PY="/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python"
[ -x "$PY" ] || PY="python3"

# fused/生成式 來源（見上方維護說明；與 manifest 的 source_path adapter 名對應）
FUSION_INPUTS=(
  "experiments/results/phase_d_v24f/exp18_external_eval_misviz_blue-v24f_full_20260527_191352.json"  # blue-v24f：生成式 0.57 baseline
  "experiments/results/exp30_fulltest_ep19.json"                                                      # exp30_ep19：分類頭 + fused
)
FUSION_OUT="experiments/results/fusion_ablation_latest.json"

echo "[refresh] (1/2) 重生 fusion dump -> $FUSION_OUT"
present=()
for f in "${FUSION_INPUTS[@]}"; do [ -f "$f" ] && present+=("$f") || echo "[refresh] 跳過缺檔：$f"; done
if [ "${#present[@]}" -gt 0 ]; then
  "$PY" experiments/run_full_fusion_ablation.py "${present[@]}" --dump "$FUSION_OUT" >/tmp/thesis_fusion.log 2>&1 \
    && echo "[refresh] fusion dump OK" \
    || { echo "[refresh] WARN: fusion dump 失敗（diff-check 仍會跑；fused/生成式 會標來源缺）"; tail -5 /tmp/thesis_fusion.log; }
else
  echo "[refresh] WARN: 無可用 fusion 來源，略過重生"
fi

echo "[refresh] (2/2) 跑 thesis_diff_check.py"
"$PY" scripts/thesis_diff_check.py
