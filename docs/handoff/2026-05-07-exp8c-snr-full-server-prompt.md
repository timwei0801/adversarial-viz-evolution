# Server Execution Prompt — exp8c SNR FULL (30-epoch)

**Date**: 2026-05-07
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: ~10-12 hours per seed (30 epoch × 60 episodes/epoch)
**Goal**: 確認 v8c-rerun 5-epoch PASS 在 30 epoch 仍成立——這次是論文 §5 main result candidate

---

## 為何要跑全量 + Path A 進度

### v8c-rerun pilot 結果（5 epoch, seed 42）：**PASS**

| Run | ep4 top-1 | Δ vs v7 |
|-----|-----------|---------|
| v7 baseline | 0.506 | — |
| v8b Curiosity (best) | 0.461 | -4.5pp（差 0.5pp）|
| v8c-rerun | **0.447** | **-5.9pp ✅** |

**第一個過 5pp 門檻的 SFT lever**。SNR filter epoch 2 真的觸發（60→32 episodes, 8→4 chart-type groups），Red LoRA finetune_v2_epoch2 succeeded（loss=7.01）。

### 為何 5 epoch 不夠寫進論文 main result

1. SNR filter 只 fire 1 次，30 epoch 會 fire ~10 次，**累積效應未知**
2. Red WR 偏低（0.000-0.017，v7 baseline ~0.05），**可能 Red 在低品質亂試**
3. Single seed (42) 結果，跨 seed 不穩定性 v5 已踩過雷

→ 全量 30 epoch + 後續 seed 123 confirm 才能論文寫得篤定。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
任務：跑 exp8c SNR full 30-epoch run，~10-12 小時。

GPU: 1 號（同 v5/v6e/v7/v8 系列）。
這次是 main result candidate，跑前要確認 GPU 沒被別人佔用。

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
- `feat: exp8c SNR full 30-epoch config + server prompt`

確認新 yaml：
```bash
ls experiments/configs/exp8_snr_full.yaml
```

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
cfg = yaml.safe_load(open('experiments/configs/exp8_snr_full.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.phase1_epochs == 30, f'BAD epochs: {tc.phase1_epochs}'
assert tc.snr_aware_filtering_enabled is True
assert tc.snr_aware_keep_quantile == 0.6
assert tc.phase1_episodes_per_epoch == 60
assert tc.epo_entropy_coef == 0.0
assert tc.gapo_frequency_penalty_weight == 0.0
assert tc.curiosity_bonus_coef == 0.0
print(f'OK: SNR full — epochs={tc.phase1_epochs}, episodes/epoch={tc.phase1_episodes_per_epoch}, keep_quantile={tc.snr_aware_keep_quantile}')
"
```
預期：`OK: SNR full — epochs=30, episodes/epoch=60, keep_quantile=0.6`

### Step 3: 啟動全量訓練（~10-12 小時）

```bash
mkdir -p logs/exp8_snr_full
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_snr_full.yaml \
    --seed 42 \
    > logs/exp8_snr_full/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8_snr_full/seed42_${TS}.log"
```

### Step 4: 監控（每 1-2 小時抽看一次）

關鍵指標：

**(1) SNR filter 週期性觸發**（每 3 epoch 一次）：
```bash
grep "\[SNR\] Filter:" logs/exp8_snr_full/seed42_*.log
```
30 epoch 預期看到 ~10 行 SNR filter log（epoch 2/5/8/...../29）。每行格式：
```
[SNR] Filter: 60 → 32 episodes | groups 8 → 4 kept (std threshold=0.0572, keep_quantile=0.60)
```

**(2) Top-1 share 趨勢**：
```bash
grep "Epoch.*top1\|combo_top1_share" logs/exp8_snr_full/seed42_*.log | tail -30
```

判讀：
- **Epoch 0-4 (L1)**：應與 pilot 一致，top-1 約 0.30-0.45
- **Epoch 10-20 (L2 推進期)**：top-1 應維持 < 0.50；如果飆回 > 0.55 表示 SNR 中後段失效
- **Epoch 25-29 (final)**：**這是論文 main result**，目標 < 0.45

**(3) Red WR**（pilot 偏低 0.017，要追蹤）：
```bash
grep "red_win_rate" logs/exp8_snr_full/seed42_*.log | tail -20
```
- Red WR 應隨訓練上升（學會新 combo），如果整輪 < 0.02 → Red 純亂試，paper 敘事要小心

**(4) Curriculum 推進**：
```bash
grep "advance\|level" logs/exp8_snr_full/seed42_*.log | tail -10
```

**(5) Red LoRA finetune health**：
```bash
grep "red_lora.*finetune\|loss=\|rolled_back" logs/exp8_snr_full/seed42_*.log | tail -20
```
應看到 ~10 次成功 finetune（cold-start + 9 SNR-filtered），無 rollback。

---

### 失敗模式停手條件

| 症狀 | 處理 |
|------|------|
| Epoch 0 跑超過 60 分鐘 | nvidia-smi 看 vLLM hang |
| 連續 3 次 SNR filter "all episodes filtered out" | SNR 中段崩，停下回報 |
| Red LoRA rollback 出現 | 訓練不穩，記錄但繼續跑（rollback handler 設計就是允許繼續）|
| epoch 15 之後 top-1 飆 > 0.60 | SNR 反效果在後期出現，記錄但繼續跑完 |
| Traceback / OOM | 立刻停下，貼 stderr 最後 100 行 |

### Step 5: 完成後完整回報

```bash
$PY << EOF
import json, glob
files = sorted(glob.glob('experiments/results/exp8_snr_full_seed42_*.json'))
if not files:
    print('NO RESULT FILE FOUND')
else:
    d = json.load(open(files[-1]))
    print(f'File: {files[-1]}')
    if 'epochs' in d and isinstance(d['epochs'], list):
        print('Per-epoch top-1 share / combo_entropy / red_win_rate:')
        for i, e in enumerate(d['epochs']):
            top1 = e.get('combo_top1_share', e.get('summary', {}).get('combo_top1_share'))
            ce = e.get('combo_entropy', e.get('summary', {}).get('combo_entropy'))
            wr = e.get('red_win_rate', e.get('summary', {}).get('red_win_rate'))
            print(f'  Ep {i:2d}: top1={top1}, combo_entropy={ce}, WR={wr}')
EOF

grep "\[SNR\] Filter:" logs/exp8_snr_full/seed42_*.log | wc -l
echo "(SNR filter trigger count above)"
```

回報必填項目（給使用者）：

#### A. 訓練摘要
- 實際時長
- 完成 epoch 數 / 是否 early-stop
- Final / Max / Min Blue Acc
- Final / Max / Mean Red WR
- Final Curriculum Level + 各 level 時間範圍
- Blue/Red LoRA finetune 次數（含 rollback count）
- 任何 traceback / OOM / 異常

#### B. SNR Filter 統計
- 觸發次數
- 平均 N_in → N_kept（從 grep 結果算）
- Group cull pattern（哪些 chart_type 常被砍）

#### C. 核心對照（vs v7 baseline ep29 + v8c-rerun pilot ep4）
| Run | ep4 top-1 | ep29 top-1 |
|-----|-----------|------------|
| v7 baseline | 0.506 | <填 v7 ep29 if available> |
| v8c-rerun pilot | 0.447 | n/a |
| **v8c full seed 42** | <填> | **<填>** |

#### D. L2 詳細分佈（epoch 15-29）
- L2 combo top-5 + share %
- L2 misleader type top-10
- L2 平均 reward decomposition

#### E. 結果判讀
| ep29 top-1 | 結論 |
|------------|------|
| < 0.40 | **論文 main result 強 positive** — 第一條真正打破 attractor 的 SFT lever |
| 0.40-0.45 | **PASS confirmed** — 跟 pilot 一致 |
| 0.45-0.50 | 微弱 PASS，邊際結果 |
| > 0.50 | **PILOT 結果未在 30 epoch holds** — 論文敘事改寫成「pilot effect didn't sustain」|
| > 0.55 | 後期回到 attractor，SNR 失效 |

### Step 6: 同步回 mac
```bash
git add experiments/results/exp8_snr_full_seed42_*.json
git add logs/exp8_snr_full/

git commit -m "data: exp8c SNR full 30-epoch results (seed 42)

ep4 top-1: <填>  (pilot v8c-rerun: 0.447)
ep29 top-1: <填>  (v7 baseline: ~0.55)
SNR filter triggered <N> times, avg cull rate <X>%
Red LoRA finetune: <N> successful, <N> rollback

Path A verdict at 30 epochs: <PASS confirmed / FAIL / 邊際>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

---

## 不要做的事

- ❌ 不要動 yaml budget（已 v8c-rerun 調過一輪）
- ❌ 不要修 SNR code（pilot 已證明 work）
- ❌ 不要平行跑 seed 123（這是後續任務，先確認 seed 42 全量 PASS）
- ❌ 中途停掉重跑 — early epoch 異常記錄就好，跑完整 30 epoch 才有 paper-grade 數據
```

---

## 結果判讀指南（給使用者參考）

| ep29 top-1 (seed 42) | 結論 | 下一步 |
|---------------------|------|--------|
| < 0.40 | **強 positive**，論文 §5 main contribution | 跑 seed 123 confirm |
| 0.40-0.45 | PASS confirmed | 跑 seed 123 confirm |
| 0.45-0.50 | 邊際 PASS | 跑 seed 123（如果一致 → confirm；如果差 → 寫 partial finding） |
| 0.50-0.55 | Pilot effect 沒持續 | 不跑 seed 123，論文敘事改成「5-epoch pilot 顯示 promise，30-epoch sustain failure」|
| > 0.55 | SNR 完全失效 | Path B reminder 重新觸發 |

**預估時程後續**：
- v8c full seed 42 跑完（10-12 小時）→ 結果可信度檢查
- 如果結果好 → seed 123 confirm（再 10-12 小時，可能跟 Phase 2 並行 if GPU 0 available）
- 整體 v8c full 結束預計 5/8 中或晚

不論結果如何，Phase 2 α v4 / α v5 都該開始準備 server prompt（在 v8c 跑期間我會 push）。
