# Server Execution Prompt — exp8c SNR Pilot RERUN

**Date**: 2026-05-07
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: ~2.5-3.5 hours (5 epoch, episodes/epoch=60, 1 SNR-filtered Red LoRA finetune actually fires)
**Goal**: 修正 v8c 初版的 budget 缺陷後重跑——讓 SNR filter 真的觸發 finetune，乾淨評估 Path A

---

## 為何要重跑（v8c 初版的問題）

| 問題 | 原 setting | 後果 |
|------|-----------|------|
| episode budget 不足 | `phase1_episodes_per_epoch=25` | 累積到 epoch 2 約 ~75 episodes |
| min_episodes 門檻過高 | `min_episodes_for_finetune=50` | SNR cull 50% 後剩 ~37 < 50 |
| keep_quantile 砍太狠 | `0.5` | 過濾掉一半，加上小樣本 → finetune skip |

**結果**：v8c 初版 SNR filter 觸發 1 次但 finetune 被 skip，**Red 整輪只用 cold-start，沒有任何 SNR-filtered LoRA finetune 真正執行**。
ep4 top-1 = 0.611 是「Red 凍結」的數字，不是「SNR-filtered Red 學完後」的數字。**實驗 degenerate，無法判讀 SNR 真實效果。**

## v8c-rerun 修正

| 參數 | v8c 初版 | v8c-rerun | 為何 |
|------|---------|-----------|------|
| `phase1_episodes_per_epoch` | 25 | **60** | 累積夠多 episode 給 SNR 過濾 |
| `min_episodes_for_finetune` (red_lora) | 50 | **25** | 降門檻配合 SNR cull |
| `snr_aware_keep_quantile` | 0.5 (cull 50%) | **0.6 (cull 40%)** | 留更多訓練樣本 |
| `finetune_every_n_epochs` (red_lora) | 3 | 3 (不變) | 仍在 epoch 2 觸發 |

**預期執行流**：
- Epoch 0: cold-start LoRA finetune
- Epoch 0-1 累積 ~120 episodes
- Epoch 2: SNR filter 觸發 → 從 ~120 過濾到 ~70+（cull 40%）→ 過 25 門檻 → **finetune 真的跑**
- Epoch 3-4: 觀察 SNR-filtered Red 的學習效果

## 同步修了什麼

- **Loguru format bug**：reward.py + trainer.py 共 7 處 `[SNR]` log 從 `%d` 改 `{}`，這次 SNR 統計 (N_in/N_kept/groups/threshold) 真的會出現在 log

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
這是 v8c SNR pilot 的 RERUN（修正 budget 缺陷後）。任務 ~2.5-3.5 小時。

GPU: 1 號（v5/v6e/v7/v8 都在這跑）。

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- vLLM server: 訓練腳本會自動啟動/重啟（埠 8001）

---

### Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -5
```

預期 HEAD 包含：
- `fix: exp8c SNR pilot budget rebalance + loguru format fix`

### Step 2: Smoke test（5 分鐘）
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_snr_filter.py -q --no-header
# 預期：18 passed
```

Config 驗證：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp8_snr_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.snr_aware_filtering_enabled is True
assert tc.snr_aware_keep_quantile == 0.6, f'BAD: {tc.snr_aware_keep_quantile}'
assert tc.phase1_episodes_per_epoch == 60, f'BAD: {tc.phase1_episodes_per_epoch}'
print(f'OK: SNR rerun config — episodes/epoch={tc.phase1_episodes_per_epoch}, keep_quantile={tc.snr_aware_keep_quantile}')
"
```
預期：`OK: SNR rerun config — episodes/epoch=60, keep_quantile=0.6`

### Step 3: 啟動 RERUN（~2.5-3.5 小時）

**注意**：先把舊的 v8c output 歸檔避免覆蓋（如果還在）：
```bash
if [ -d outputs/exp8_snr_pilot ]; then
    mv outputs/exp8_snr_pilot outputs/exp8_snr_pilot_BROKEN_run1_$(date +%Y%m%d)
    echo "舊 v8c degenerate run 已歸檔"
fi
```

啟動：
```bash
mkdir -p logs/exp8_snr_pilot_rerun
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_snr_pilot.yaml \
    --seed 42 \
    > logs/exp8_snr_pilot_rerun/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8_snr_pilot_rerun/seed42_${TS}.log"
```

### Step 4: 監控（每 30 分鐘）

**這次最重要的事**：grep `[SNR]` log 看 filter 統計，這次 loguru format 已修。

```bash
tail -50 logs/exp8_snr_pilot_rerun/seed42_*.log
nvidia-smi
grep "\[SNR\]\|Epoch.*top1\|combo_top1_share\|red_lora_finetune" logs/exp8_snr_pilot_rerun/seed42_*.log | tail -30
```

關鍵監控點：
1. **Epoch 0 完成（~30-40 分鐘）**：cold-start LoRA finetune log，top-1 share 應 ~0.30-0.50
2. **Epoch 2 SNR-filtered finetune 觸發**：grep `[SNR] Filter:`
   - 應看到類似：`[SNR] Filter: 120 → 70 episodes | groups 7 → 5 kept (std threshold=0.0850, keep_quantile=0.60)`
   - **如果看到 "Red LoRA finetune skipped — no high-SNR signal"** → SNR 把 episodes 全砍掉，貼 log 回報，**不要繼續**
   - **如果完全沒看到 `[SNR] Filter:`** → SNR 邏輯沒接上，貼 log 回報
3. **Epoch 3-4 完成（~2.5-3h 總計）**：抓 top-1 share

如果 epoch 0 跑超過 60 分鐘（episodes/epoch 從 25 升到 60，時間會多 ~30%）或出 traceback，停下回報。

### Step 5: 比較 + 回報

跑完後：
```bash
$PY << EOF
import json, glob
files = sorted(glob.glob('experiments/results/exp8_snr_pilot_seed42_*.json'))
if not files:
    print('NO RESULT FILE FOUND')
else:
    d = json.load(open(files[-1]))
    print(f'File: {files[-1]}')
    if 'epochs' in d and isinstance(d['epochs'], list):
        for i, e in enumerate(d['epochs']):
            top1 = e.get('combo_top1_share', e.get('summary', {}).get('combo_top1_share'))
            ce = e.get('combo_entropy', e.get('summary', {}).get('combo_entropy'))
            wr = e.get('red_win_rate', e.get('summary', {}).get('red_win_rate'))
            print(f'  Epoch {i}: top1={top1}, combo_entropy={ce}, WR={wr}')
EOF

# 抽出本次 SNR filter 統計
grep "\[SNR\] Filter:" logs/exp8_snr_pilot_rerun/seed42_*.log
```

回報格式：

#### v8c-rerun 結果
- 實際時長
- Per-epoch top-1 share + combo_entropy + red_win_rate（5 個 each）
- **SNR filter log 行**（每次觸發，從 grep 抽）
- Red LoRA finetune 次數（cold-start + SNR-filtered finetune 應 ≥ 1）
- 任何 traceback / OOM / red lora rollback

#### 對照判讀（vs v7 ep4 = 0.506）
| Run | ep4 top-1 |
|-----|-----------|
| v7 baseline | 0.506 |
| v8b Curiosity v1 (β=0.3) | 0.461 |
| v8c 初版 (degenerate) | 0.611 (Red 凍結，無效) |
| **v8c-rerun** | **<填>** |

判讀：
- **< 0.456** → PASS，路徑 A 成功
- **0.456-0.490** → 邊際改善，未達門檻
- **0.500-0.550** → SNR 跟 v7 baseline 同級
- **≥ 0.550** → SNR 完全失敗，Phase 1 SFT 5 lever 全部排除完成

### Step 6: 同步回 mac
```bash
git add experiments/results/exp8_snr_pilot_seed42_*.json
git add logs/exp8_snr_pilot_rerun/

git commit -m "data: exp8c SNR pilot rerun results (budget rebalanced)

v8c-rerun ep4 top-1: <填>  (v8c degenerate: 0.611, v7 baseline: 0.506, v8b best: 0.461)
SNR filter triggered: <填> times, kept ratio <填>%
Red LoRA finetune (excl cold-start): <填> rounds

Path A verdict: PASS / FAIL / 邊際

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

---

## 失敗模式處理

| 症狀 | 處理 |
|------|------|
| Smoke test fail | 停下貼錯誤 |
| Step 4 看到 "Red LoRA finetune skipped — no high-SNR signal" | SNR 還是把 episodes 全過濾掉，**這次真的是 SNR 機制本身有問題**（不是 budget），停下回報 |
| `[SNR] Filter:` log 整輪沒出現 | trainer 整合有 bug，停下回報 |
| Red LoRA cold-start 失敗 | v7 EPO patches 應仍生效（UNSLOTH_RETURN_LOGITS）。v8c epo_coef=0 所以 EPO patch 不 fire。如果炸貼 worker stderr |
| `[SNR] Filter` 顯示 N_kept < 25 | 還是 budget 不夠，停下回報，不要硬跑 |

## 不要做的事

- ❌ 不要再調 yaml budget（這次調過一輪了，再失敗就是機制問題）
- ❌ 不要修 SNR code
- ❌ 不要跳過歸檔舊 output 那步
```

---

## 結果判讀指南

| v8c-rerun ep4 | SNR filter 觸發 | 結論 | 下一步 |
|---------------|---------------|------|--------|
| < 0.456 | 是，finetune fired | **PASS — Path A 成功** | 跑全量 30 epoch + seed 123 confirm |
| 0.456-0.490 | 是 | 邊際改善 | 觸發 Path B reminder |
| 0.500-0.550 | 是 | SNR 跟 baseline 同級 | **觸發 Path B reminder**（VL-3B + GRPO） |
| ≥ 0.550 | 是 | SNR 完全失敗 | **觸發 Path B reminder + Phase 2 立即啟動** |
| (任何) | finetune 又被 skip | budget 還是不夠 | 真的放棄 Path A，直接 Path B |

**PASS 機率重估**：v8c 初版 degenerate run 沒給我們資訊，所以 PASS 機率仍是原本估的 35-50%。

**如果 v8c-rerun FAIL**：5 lever 全失敗（v5/v6e/v7/v8a/v8b/v8c）→ Path B reminder 立即觸發 → 我會主動評估 VL-3B + GRPO。
