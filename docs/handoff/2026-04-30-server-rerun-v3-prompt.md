# Server Re-run Prompt — exp6sysopt **v3** seed 42

**Why v3**: v2 (commit 52e77c2) was killed at 1h with `Applied=0` because the
LLM JSON parses kept failing on unescaped quotes AND the cold-start SFT had
zero data.* exemplars. v3 (commit d8f7b04) adds three follow-up fixes:

  - **Fix A**: JSON parser now repairs unescaped quotes (`reason` fields)
  - **Fix B**: Cold-start SFT augmented with 30 data.* exemplars (10 each)
  - **Fix C**: Per-epoch observability metric — `freeform_data_field_applied`
    et al. surfaced in wandb / epoch JSON

## 貼給 server claude

```
v3 (commit d8f7b04) 修了 v2 的根因。請拉最新 code 重跑 seed 42。

## Step 1: Pull
```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
git fetch origin
git pull origin feature/vl7b-adversarial
git log --oneline -3
# 確認看到 d8f7b04 fix: exp6sysopt v3
```

## Step 2: Smoke test (3 分鐘)
```bash
PY=<server 上 conda env python>
$PY -m pytest tests/llm/test_json_repair.py \
              tests/test_freeform_data_fields.py \
              tests/training/test_data_manipulators.py \
              -q --no-header 2>&1 | tail -5
# 預期：~100 passed (含 13 個新 JSON repair tests)
```

## Step 3: Verify augmented SFT exists
```bash
wc -l data/red_agent_coldstart_sft_augmented.jsonl
# 預期：2830

grep -c "data.cherry_pick_keep_ratio" data/red_agent_coldstart_sft_augmented.jsonl
grep -c "data.outlier_iqr_multiplier" data/red_agent_coldstart_sft_augmented.jsonl
grep -c "data.baseline_shift_ratio" data/red_agent_coldstart_sft_augmented.jsonl
# 預期：每個 20 (10 SFT example × 2 mentions: prompt + response)
```

## Step 4: 確保 GPU 1 free + 舊 vLLM 不在
```bash
ps aux | grep -E "vllm|exp5_vl7b" | grep -v grep
nvidia-smi
# GPU 1 應該空閒；如果 vLLM 還在跑，kill -TERM 它
```

## Step 5: 啟動 v3 訓練（背景跑，**用新 yaml**）
```bash
mkdir -p logs/exp6sysopt_v3
LOG=logs/exp6sysopt_v3/seed42_$(date +%Y%m%d_%H%M%S).log
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_v3_vl7b_adversarial.yaml \
    --seed 42 \
    > $LOG 2>&1 &

PID=$!
echo "Training PID: $PID"
echo "Log: $LOG"
echo "Wandb run name: exp6sysopt_v3_vl7b_adversarial"
```

## Step 6: 30 分鐘 checkpoint — 這次很重要
等 cold-start SFT + epoch 0 完成（~15-20 分鐘），跑：

```bash
LOG=<上一步的 log>

echo "=== A. JSON repair 是否啟動（v2 觀察到的失敗 pattern 應該被救回來）==="
grep -c "JSON parse succeeded after unescaped-quote repair" $LOG

echo "=== B. data.* attempt vs apply (v2 是 0/0 — 這次應該都 > 0)==="
grep -c "Applied data modification" $LOG
grep "Applied data modification" $LOG | head -3

echo "=== C. data.* manipulator 真的有跑嗎 ==="
grep -c "CherryPickingManipulator: dropped" $LOG
grep -c "OutlierHidingManipulator: removed" $LOG
grep -c "BaselineManipulator:" $LOG

echo "=== D. JSON parse 失敗總數 (v2 epoch 0 是 ~36 條) ==="
grep -c "FreeForm LLM call failed" $LOG
grep -c "Failed to parse JSON response (also after repair)" $LOG

echo "=== E. data.* in episodes JSON (應該真的有 cherry_picking / outlier_hiding / baseline_manipulation 紀錄) ==="
$PY -c "
import json
from collections import Counter
from pathlib import Path
mts = Counter()
for f in sorted(Path('logs/exp6sysopt_v3_vl7b_adversarial_seed42/episodes').glob('episodes_epoch_*.json')):
    eps = json.loads(f.read_text())
    for e in eps:
        mts[e.get('misleader_type','none')] += 1
print(dict(mts))
"

echo "=== F. wandb 看不到的話用 epoch JSON 取 ==="
$PY -c "
import json
from pathlib import Path
files = sorted(Path('logs/exp6sysopt_v3_vl7b_adversarial_seed42/epochs').glob('epoch_*.json'))
if files:
    last = json.loads(files[-1].read_text())
    print('Latest epoch:', last['epoch'])
    print('freeform_stats:', last.get('freeform_stats', 'MISSING'))
"
```

回報這 6 組數字。**最關鍵的是 B 和 C** — 必須 > 0，否則 fix 還是沒生效，停下來找使用者。
**E 的 misleader_type 分布裡也應該開始看到 cherry_picking / outlier_hiding / baseline_manipulation（v1 是 cherry=374但都來自x_axis；v2 是全 0）**。

## Step 7: 全程監控（每 4 小時抽查）
- `tail -50 $LOG` 看最新 epoch
- 重點 wandb metrics：
  - `phase1/freeform_data_attempted` 應該每 epoch ~5-30
  - `phase1/freeform_data_applied` 應該每 epoch ≥ `freeform_data_attempted` 的 50%（其餘是被 range/type 拒絕）
  - `phase1/freeform_failures` < 10% of `freeform_calls`
  - `phase1/curriculum_level` 至少 L4
  - `phase1/combo_top1_share` for L2: < 0.40 才算 attractor 真的鬆動

## 完成後輸出（30 小時後）
回報：
1. 訓練總時長 + 最終 epoch + final curriculum level
2. `freeform_data_attempted` / `freeform_data_applied` 全程合計（從 epoch JSON）
3. **misleader_type 分布**（attack-only） — 重點看 cherry / outlier / baseline 各佔多少
4. **L2 top-5 combo**（用 v1 的 Counter 腳本）
5. Final + max blue_accuracy / red_win_rate
6. Log + result + wandb URL

## 你不要做的事
- 不要修任何 code 或 yaml
- 不要 commit / push
- 不要動 GPU 0
- 訓練中斷不要自己 restart — 先回報

## 已知限制
- 30 個 SFT augmentation 是「啟動劑」，不是「修正劑」。如果結果是 attractor 仍然 ~50%，
  可能需要更多範例（100-200）+ reward 調整。先用 30 個看效果。
- v1 + v2 的 LoRA checkpoint 全部丟掉，cold-start 重來（augmented SFT 不一樣，舊 LoRA 不能繼承）。
```

---

## 給原始使用者

把上面 ``` ``` 整段貼給 server。重點看 30 分鐘 checkpoint 的 B / C / E：
- B = data.* 真的被執行
- C = 三個 manipulator 真的有跑
- E = misleader_type 真的開始記錄 cherry_picking / outlier_hiding / baseline_manipulation

這次 fix 失敗的話，下一輪要做 reward shaping（讓 data.* 攻擊有更高 R_diversity bonus），
但先看 v3 能不能撐起來。

**等 server 回報 30 分鐘 checkpoint，你貼回來我立刻判斷 fix 是否真的生效。**
