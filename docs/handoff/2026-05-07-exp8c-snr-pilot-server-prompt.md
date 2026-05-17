# Server Execution Prompt — exp8c RAGEN-2 SNR Pilot

**Date**: 2026-05-07
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: ~2-3 hours (5 epoch, episodes_per_epoch=25, 1 Red LoRA finetune triggered with SNR filter)
**Goal**: 測試 RAGEN-2 SNR-aware filtering 是否打破 attractor — Phase 1 SFT 範式內最後一個 lever

---

## v8 Pilot Round 3 脈絡

前兩輪 pilot 結果（5/6-5/7）：
| Pilot | top-1 vs v7 (0.506) |
|-------|--------------------|
| v8a GAPO (w=0.5) | **+13.5pp 反效果** |
| v8b Curiosity (β=0.3) | -4.5pp（差 5pp 門檻 0.5pp） |
| v8b Curiosity (β=0.7) | -3.3pp（coef sweep 已飽和） |

→ 4 個 SFT-內 lever 全失敗。**v8c SNR 是路徑 A 的最後一搏**。
→ 失敗則觸發 Path B（Qwen2.5-VL-3B + GRPO）的 future evaluation。

## SNR 機制（arXiv:2604.06268 RAGEN-2，已驗證真實存在）

```
1. 每個 epoch 結束累積 episodes
2. Red LoRA finetune 觸發前：
   a. 按 input_chart_type 分組（schema patch 已加此欄位）
   b. 算每組 reward std
   c. 過濾掉 std < median 的組（keep_quantile=0.5）
3. 過濾後的 episodes 才餵給 Red LoRA finetune
   → Blue LoRA 不受影響（只 Red）
```

**為何可能 work**：v7 EPO 證明了 entropy 撐住但 attractor 不動 → "template collapse" 不是 token-level entropy 問題。SNR 從訓練資料層面下手，把「不論做什麼結果都一樣」的 prompt 過濾掉，讓 LoRA 只學「真的有 signal」的 prompts → 預期破除 input-agnostic policy。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
任務：跑 exp8c SNR pilot 5 epochs，~2-3 小時。

GPU 配置：用 GPU 1（v5/v6e/v7/v8a/v8b 都在這跑）。
不要 share GPU 跟其他正在跑的訓練。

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
- `feat: exp8c RAGEN-2 SNR-aware filtering full implementation`

確認新 code：
```bash
ls experiments/configs/exp8_snr_pilot.yaml
ls tests/training/test_snr_filter.py
grep -n "snr_filter_episodes\|SNRFilteredRedCollectorProxy" src/training/reward.py src/training/trainer.py | head -5
```
都應有東西。

### Step 2: Smoke test（5 分鐘，無 GPU 也能跑）
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_snr_filter.py \
              tests/training/test_episode_schema.py \
              tests/training/test_gapo_penalty.py \
              tests/training/test_curiosity_bonus.py \
              -v --no-header
```
預期：57 passed, 0 failed (含 SNR filter 18 個新 test)。

Config 驗證：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp8_snr_pilot.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.snr_aware_filtering_enabled is True
assert tc.snr_aware_n_rollouts == 4
assert tc.snr_aware_keep_quantile == 0.5
assert tc.phase1_epochs == 5
assert tc.phase1_episodes_per_epoch == 25
assert tc.epo_entropy_coef == 0.0
assert tc.gapo_frequency_penalty_weight == 0.0
assert tc.curiosity_bonus_coef == 0.0
print('OK: SNR pilot config wired correctly')
print(f'  SNR enabled, keep_quantile={tc.snr_aware_keep_quantile}, episodes/epoch={tc.phase1_episodes_per_epoch}')
"
```
預期 OK 訊息。任何 fail → **停下來向使用者報告**，不要跑訓練。

### Step 3: 啟動訓練（~2-3 小時）

```bash
mkdir -p logs/exp8_snr_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_snr_pilot.yaml \
    --seed 42 \
    > logs/exp8_snr_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8_snr_pilot/seed42_${TS}.log"
```

### Step 4: 監控（每 30 分鐘）

```bash
tail -50 logs/exp8_snr_pilot/seed42_*.log
nvidia-smi
grep "Epoch.*top1\|combo_top1_share\|\[SNR\]" logs/exp8_snr_pilot/seed42_*.log | tail -20
```

關鍵監控點：
- **Epoch 0 完成（~25-30 分鐘）**：top-1 share 跟 v8b ep0 (0.481) 比；應有 cold-start LoRA finetune log
- **Epoch 3 第一次 SNR-filtered Red LoRA finetune**：grep `[SNR]` 找這幾行：
  - `[SNR] Filter: <N_in> → <N_kept> episodes | groups <G_in> → <G_kept> kept`
  - 預期 N_in ≈ 75-100, N_kept ≈ 35-50，groups ≈ 5-7
  - **如果 [SNR] 那行從沒出現** → SNR filter 沒觸發，可能 finetune 沒跑或邏輯沒接上，停下回報
- **Epoch 4 完成（~2.2-2.5h 總計）**：抓 top-1 share，這是 pilot 判讀依據

如果 epoch 0 跑超過 50 分鐘或出 traceback，停下來貼錯誤。

### Step 5: 比較 + 回報

跑完後分析：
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
```

回報格式（給使用者）：

#### v8c SNR 結果
- 實際時長
- Per-epoch top-1 share + combo_entropy + red_win_rate（5 個數字 each）
- SNR filter 統計：每次觸發的 N_in / N_kept / groups_in / groups_kept
- Red LoRA cold-start + finetune 次數（預期 1 cold-start + 1 SNR-filtered finetune）
- 任何 traceback / OOM / red lora rollback

#### 對照判讀（vs v7 ep4 = 0.506）
- v8b Curiosity v1 ep4: 0.461 (-4.5pp)
- **v8c SNR ep4: <填>**
  - < 0.456（過 5pp 門檻）→ **PASS**，建議跑全量 30 epoch
  - 0.456-0.490 → 改善但未達門檻
  - ≥ 0.500 → 跟 v7 baseline 同級或更差
  - **≥ 0.550 → SFT 框架徹底窮盡（5 lever 全失敗），論文敘事走 strong negative ladder + Path B reminder 觸發**

### Step 6: 同步回 mac
```bash
git add experiments/results/exp8_snr_pilot_seed42_*.json
git add logs/exp8_snr_pilot/

git commit -m "data: exp8c SNR pilot results (RAGEN-2 SNR-aware filtering)

v8c ep4 top-1: <填>  (v7 baseline: 0.506, v8b best: 0.461)
SNR filter exercised: <填> times, kept ratio <填>%
Red LoRA finetune: <填> rounds (incl. cold-start)

Path A (trajectory-level SFT) verdict: PASS / FAIL / 邊際
Phase 1 SFT lever sweep: <5/5 done if FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

---

## 失敗模式處理

| 症狀 | 處理 |
|------|------|
| Smoke test fail (57 unit test 沒全綠) | 停下來貼錯誤，不要繼續 |
| Step 3 訓練 epoch 0 超過 50 分鐘 | nvidia-smi 看 vLLM hang，必要時 kill 重啟 |
| Step 4 監控時 `[SNR]` log line 從沒出現 | SNR filter 沒被呼叫，可能 episode_collector 累積不夠（min_episodes_for_finetune=50）或 finetune trigger 沒接 SNR 路徑。停下回報，**不要修 code** |
| Red LoRA finetune 失敗 (Logits empty 等) | v7 修過的 EPO patches 應仍生效（UNSLOTH_RETURN_LOGITS）。但 v8c epo_coef=0，這個 patch 不會 fire，可能會炸。如果炸了貼 worker stderr |
| SNR filter 把 episodes 過濾到 0 個 | 應該 fallback 不 finetune（log warning），如果 crash 是 bug，貼 stderr |

## 不要做的事

- ❌ 不要修改 SNR wiring code（即使發現 bug）
- ❌ 不要嘗試 keep_quantile 以外的值（這是 pilot baseline）
- ❌ 不要動 finetune_every_n_epochs（已調為 3 讓 5 epoch 內觸發 1 次）
- ❌ 跳過 smoke test
```

---

## 結果判讀指南（給使用者參考）

| v8c ep4 top-1 | 結論 | 建議下一步 |
|---------------|------|------------|
| < 0.456 | **PASS** — 路徑 A 成功 | 跑全量 30 epoch + seed 123 confirm，論文 §5 paper-ready positive contribution |
| 0.456-0.490 | 邊際改善 | 不跑全量；論文寫 partial improvement finding；Path B reminder 仍 active |
| 0.500-0.550 | 跟 v7 baseline 同級 | SFT trajectory-level 也不行；觸發 Path B evaluation |
| ≥ 0.550 | 完全失敗 | **SFT 5 lever 全部排除完成**，paper-ready strong negative ladder；觸發 Path B evaluation |

**不論結果如何，v8c 都是 paper-ready**：
- PASS → §5 主要 positive contribution
- FAIL → §5/§6 完整 5-lever negative ladder（v5/v6e/v7/v8a/v8b/v8c）
