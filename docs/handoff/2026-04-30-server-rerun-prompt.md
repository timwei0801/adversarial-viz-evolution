# Server Re-run Prompt — exp6sysopt seed 42 (post-pipeline-gap fix)

**Why re-run**: Post-mortem on the first seed-42 run found that the
`data.*` freeform pipeline silently dropped 418 LLM proposals. The
cherry_picking / outlier_hiding / baseline_manipulation manipulators
never executed despite being correctly wired. Fixed in commit `52e77c2`.

**To server claude — copy from here**:

---

```
你之前跑的 exp6sysopt seed 42（commit d5f4ae8）發現一個 pipeline gap：
LLM 提出 data.* 欄位 418 次，但 0 次被執行（type check + DEBUG log + novelty
signature 三個 bug 串起來把所有 proposal 吃掉）。我已經 commit 52e77c2 修復。

請拉最新 code 重跑 seed 42 驗證 fix 是否生效。

## Step 1: Pull
```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -3
# 確認看到 52e77c2 fix: data.* freeform pipeline gap
```

## Step 2: Smoke test (5 分鐘)
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/test_freeform_data_fields.py \
              tests/training/test_data_manipulators.py \
              -q --no-header 2>&1 | tail -5
# 預期：87 passed
```

## Step 3: Kill old vLLM if still running
```bash
ps aux | grep -E "vllm.entrypoints" | grep -v grep
# 如果有 PID 1062097（之前那個），kill 掉釋放 GPU
kill -TERM 1062097 2>/dev/null
sleep 5
nvidia-smi
```

## Step 4: 啟動訓練（背景跑）
```bash
mkdir -p logs/exp6sysopt
LOG=logs/exp6sysopt/seed42_v2_$(date +%Y%m%d_%H%M%S).log
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_vl7b_adversarial.yaml \
    --seed 42 \
    > $LOG 2>&1 &

PID=$!
echo "Training PID: $PID"
echo "Log: $LOG"
echo "Wandb run name: exp6sysopt_vl7b_adversarial"
```

## Step 5: 前 30 分鐘監控 — 重點看 data.* 是否在動
等到 cold-start + 第 1 個 epoch 完成（大約 15-20 分鐘），執行：

```bash
LOG=<上一步的 log 路徑>

echo "=== 修1 fix 證明：data.* 應該真的被 apply（不該再是 0） ==="
grep -c "Applied data modification" $LOG
grep "Applied data modification" $LOG | head -5

echo ""
echo "=== 對比：data.* proposal 數量（vs 第一輪 0 apply）==="
grep -cE "data\.cherry_pick_keep_ratio|data\.outlier_iqr_multiplier|data\.baseline_shift_ratio" $LOG

echo ""
echo "=== 修2 fix 證明：rejection log 應該有東西（之前是空的）==="
grep -c "Rejected modification" $LOG
grep "Rejected modification" $LOG | head -5

echo ""
echo "=== 修3 fix 證明：novelty classifier 應該認得 data.* 對應的 misleader_type ==="
grep -c "CherryPickingManipulator: dropped\|OutlierHidingManipulator: removed\|BaselineManipulator:" $LOG
```

回報以上 4 組數字。預期：
- "Applied data modification" > 0（第一輪是 0）
- "Rejected modification" 也 > 0（第一輪是 0；可能 LLM 有 emit out-of-range 整數例如 IQR=3）
- 三個 manipulator 名字 grep 應該都 > 0

如果這幾個數字還是 0，pipeline gap 沒修好，立刻停下來貼 log 找使用者確認。

## Step 6: 全程監控（每 4 小時抽查一次）
- `tail -50 $LOG` 看最新 epoch
- 重點 metrics（從 wandb 或 epochs JSON）：
  - `phase1/curriculum_level`：應該至少達到 L4（與第一輪一樣或更好）
  - `combo_top1_share` for L2：< 0.35 才算修7 真正生效（第一輪是 0.574）
  - `red_diversity_score`：應該比第一輪高
  - `lora_finetune_count`：應該至少 4 個 Blue + 5 個 Red
  - `finetune_rolled_back`：應該保持 0

## 完成後輸出（30 小時後）
1. 訓練總時長 + 最終 epoch 數
2. Final + max blue_accuracy / red_win_rate
3. Final curriculum level
4. **每個 curriculum level 的 top-5 combo（用 Python 算）**
5. **misleader_type 分布（attack-only，扣掉 negative samples）**
6. **data.* proposal vs apply 的數量（從 stdout log grep）**
7. Log + result 路徑
8. Wandb URL（如果這次有開）

## 重要：你不要做的事
- 不要修改任何程式碼或 yaml
- 不要 commit 或 push
- 不要動 GPU 0
- 訓練中斷不要自己 restart — 先回報

## 已知 caveat
- 這次重跑會用同一個 cold-start SFT 資料（裡面沒有 data.* 的範例）。即使 pipeline 修好了，LLM 仍可能優先用 chart_config 攻擊。看 `data.* apply 數` 與 `L2 top-1 share` 兩個指標的變化即可判斷 fix 是否打開了「真實多樣性」的可能性，而非斷言 attractor 一定會崩。
- 如果結果還是 attractor 沒變、L2 top-1 ~55%，那證明問題不在 pipeline 而在 SFT 分佈，下一輪要做 SFT augmentation。
```

---

## 給原始使用者

把上面 ``` ``` 整段貼給 server claude。預期 ~25-30 小時後拿到結果。重點看 Step 5 的 30 分鐘 checkpoint：如果 `data.* apply count` 從 0 → 大於 0，pipeline 修好了；之後再看 attractor 是否真的有動。
