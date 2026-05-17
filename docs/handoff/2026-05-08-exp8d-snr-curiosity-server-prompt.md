# Server Execution Prompt — exp8d SNR + Curiosity Combo

**Date**: 2026-05-08
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: 5-epoch pilot ~2-3h → 30-epoch full ~17h
**Goal**: 解決 v8c full 的 temporal phase transition (ep23-29 attractor 反撲) — combine SNR (filter training data) with Curiosity bonus (push Red away from high-count combos)

---

## v8c full 結論回顧（why 需要 v8d）

v8c full seed 42 完整數據（30 epoch, 17.27h, 2026-05-08 push）：

| 階段 | top-1 mean | reward mean | empirical_success mean |
|------|-----------|-------------|------------------------|
| ep0-13 (健康) | 0.512 (min 0.378 @ ep13) | 0.351 | 0.184 |
| ep23-29 (崩盤) | 0.555 (max 0.682 @ ep29) | **0.447 ↑** | **0.144 ↓** |

**機制診斷**：late-stage Red 收斂到「**高 reward 但 anti-attractor 訊號低**」的 combo（attractor 反撲）。SNR keep_quantile=0.6 篩選 high-variance episodes，但這些 attractor combo 同時有高 reward + 高 variance（打中 vs 沒打中差很多），所以 SNR 反而把它們留下來餵 LoRA → self-reinforcing loop。

ep29 combo_entropy 從整輪 3+ 暴跌到 1.887（policy 真的塌掉）。

## v8d 設計

**Hypothesis**: SNR + Curiosity 兩個機制 orthogonal，組合可解 temporal failure：

| 機制 | 動的層級 | 在 attractor 反撲時的反應 |
|------|---------|------------------------|
| **SNR** | Training data filter (which episodes train LoRA) | 後期偏好留下 high-variance attractor combo（self-defeating） |
| **Curiosity** | Reward function shaping (which combos earn reward) | 對 attractor combo（high count）給負 bonus，**主動推 Red 離開** |

→ Curiosity 的「count-based 抑制」剛好抵消 SNR 後期對 high-reward combo 的偏好。

**β=0.3** 是 v8b coef sweep 的 U-shape 最佳值（0.3 → -4.5pp，0.7 → -3.3pp，更大反而退步）。

## 執行策略

**先跑 5-epoch pilot** 確認：
1. SNR + Curiosity 共同生效不互相干擾
2. ep4 結果至少跟 v8c-rerun pilot (0.447) 一致或更好

**Pilot PASS 才跑 30 epoch full**。如果 pilot 比 v8c-rerun 差 → Curiosity 干擾 SNR signal，停下回報。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
任務：v8d SNR + Curiosity combo 兩階段執行（pilot → full）。

GPU: 1 號（同 v5/v6e/v7/v8 系列）。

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
- `feat: exp8d SNR + Curiosity combo (counter v8c temporal phase transition)`

確認新 yaml：
```bash
ls experiments/configs/exp8d_snr_curiosity.yaml
ls experiments/configs/exp8d_snr_curiosity_pilot.yaml
```

### Step 2: Smoke test
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_snr_filter.py tests/training/test_curiosity_bonus.py -q --no-header
# 預期：30 passed
```

Config 驗證（pilot + full）：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config

for p in ['exp8d_snr_curiosity_pilot.yaml', 'exp8d_snr_curiosity.yaml']:
    cfg = yaml.safe_load(open(f'experiments/configs/{p}'))
    tc = create_trainer_config(cfg, seed=42)
    assert tc.snr_aware_filtering_enabled is True
    assert tc.snr_aware_keep_quantile == 0.6
    assert tc.curiosity_bonus_coef == 0.3
    assert tc.gapo_frequency_penalty_weight == 0.0
    assert tc.epo_entropy_coef == 0.0
    print(f'{p}: epochs={tc.phase1_epochs}, episodes/epoch={tc.phase1_episodes_per_epoch}, both mechanisms ON ✓')
"
```

預期：兩個 yaml 都 OK，pilot=5 epoch、full=30 epoch。

---

### Step 3: PILOT (5 epoch, ~2-3 hours)

```bash
mkdir -p logs/exp8d_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8d_snr_curiosity_pilot.yaml \
    --seed 42 \
    > logs/exp8d_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
```

監控：
```bash
tail -50 logs/exp8d_pilot/seed42_*.log
grep "\[SNR\]\|curiosity\|Epoch.*top1\|combo_top1_share" logs/exp8d_pilot/seed42_*.log | tail -20
```

關鍵：
- **SNR filter 應 fire @ epoch 2**（同 v8c-rerun pilot）
- **Curiosity bonus 訊號**：grep `curiosity_bonus` 看 reward decomposition

### Step 3 PILOT 判讀

```bash
$PY << EOF
import json, glob
f = sorted(glob.glob('experiments/results/exp8d_snr_curiosity_pilot_seed42_*.json'))[-1]
d = json.load(open(f))
r = d['results']
for i in range(5):
    print(f"Ep {i}: top1={r['combo_top1_share'][i]:.3f} entropy={r['combo_entropy'][i]:.3f} WR={r['red_win_rate'][i]:.3f}")
EOF
```

| Pilot ep4 top-1 | 結論 | 動作 |
|----------------|------|------|
| < 0.47 | PASS, 兩機制 orthogonal 共存 | **跑 full 30 epoch** (Step 4) |
| 0.47-0.50 | 邊際, Curiosity 可能輕微干擾 SNR | **停下回報**, 由 mac 判斷 |
| > 0.50 | Curiosity 干擾 SNR signal, 比 v8c-rerun 差 | **停手, 不跑 full**, 回報 mac |

**Reference baselines**:
- v8c-rerun pilot ep4: 0.447（單純 SNR）
- v8b Curiosity pilot ep4: 0.461（單純 β=0.3）
- 預期 v8d ep4: 0.42-0.46（兩個 mechanism 互補應該 ≤ 兩者）

---

### Step 4: FULL (30 epoch, ~17 hours) — **僅在 pilot PASS 才跑**

```bash
mkdir -p logs/exp8d_full
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8d_snr_curiosity.yaml \
    --seed 42 \
    > logs/exp8d_full/seed42_${TS}.log 2>&1 &
echo "PID: $!"
```

監控（每 1-2 小時）：
```bash
tail -50 logs/exp8d_full/seed42_*.log
grep "\[SNR\]\|combo_top1_share\|red_win_rate\|curriculum" logs/exp8d_full/seed42_*.log | tail -30
```

**最關鍵的監控點**：v8c full 是 ep23 開始崩，**ep23-29 是 v8d 真正的測試窗**：
- v8c ep23-29: top-1 mean 0.555, max 0.682 @ ep29 (CRASH)
- v8d 預期: top-1 mean < 0.47, no late spike

### Step 5: FULL 判讀

```bash
$PY << EOF
import json, glob
import statistics
f = sorted(glob.glob('experiments/results/exp8d_snr_curiosity_seed42_*.json'))[-1]
d = json.load(open(f))
r = d['results']
print('Per-epoch top-1:')
for i in range(30):
    print(f"  ep{i:2d}: lvl={r['curriculum_level'][i]} top1={r['combo_top1_share'][i]:.3f} entropy={r['combo_entropy'][i]:.3f} WR={r['red_win_rate'][i]:.3f}")
print()
print(f"ep0-13 top-1 mean: {statistics.mean(r['combo_top1_share'][:14]):.3f}  (v8c: 0.512)")
print(f"ep14-22 top-1 mean: {statistics.mean(r['combo_top1_share'][14:23]):.3f}  (v8c: 0.492)")
print(f"ep23-29 top-1 mean: {statistics.mean(r['combo_top1_share'][23:]):.3f}  (v8c: 0.555)")
print(f"ep29 top-1: {r['combo_top1_share'][29]:.3f}  (v8c: 0.682)")
EOF
```

| ep23-29 mean | ep29 | 結論 |
|-------------|------|------|
| < 0.45 | < 0.45 | **強 PASS** — combo 解了 temporal failure，**論文 §5 main result candidate** |
| 0.45-0.50 | < 0.50 | PASS, 顯著好過 v8c | 可作 main result |
| 0.50-0.55 | 0.50-0.60 | 微改善 vs v8c | partial finding |
| > 0.55 | > 0.60 | 跟 v8c 沒差別 | combo 不夠 → Path B |

### Step 6: 同步回 mac
```bash
git add experiments/results/exp8d_snr_curiosity_pilot_seed42_*.json
git add experiments/results/exp8d_snr_curiosity_seed42_*.json

git commit -m "data: exp8d SNR + Curiosity combo results

Pilot ep4 top-1: <填>  (v8c-rerun: 0.447)
Full ep23-29 mean: <填>  (v8c: 0.555)
Full ep29: <填>  (v8c: 0.682)

Combo verdict: <strong PASS / PASS / partial / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

---

## 失敗模式

| 症狀 | 處理 |
|------|------|
| Pilot ep4 > 0.50 | **不跑 full**, 回報 mac 評估 |
| Full ep5-15 之間崩（中期失敗） | 記錄但跑完 |
| Curiosity bonus 從未出現在 reward decomposition | wiring 沒接上, 停下回報 |
| Red LoRA rollback | 記錄但繼續（rollback handler 設計就允許） |
| Traceback / OOM | 立刻停下 |

## 不要做的事

- ❌ 不要動 yaml 任何參數（SNR + Curiosity 設定都已論證）
- ❌ pilot FAIL 不要硬跑 full
- ❌ 不要嘗試 β=0.5 或 β=0.7（v8b 已 sweep，0.3 是最佳）
- ❌ 不要先跑 seed 123，先確認 seed 42 PASS
```

---

## 結果判讀指南（給使用者）

| Pilot | Full ep23-29 | Full ep29 | 結論 |
|-------|--------------|-----------|------|
| < 0.47 | < 0.45 | < 0.45 | **強 PASS** — combo 解 temporal failure，論文 §5 main result candidate |
| < 0.47 | 0.45-0.50 | < 0.50 | PASS — 顯著好過 v8c (mean 0.555) |
| < 0.47 | 0.50-0.55 | 0.50-0.60 | 部分改善（mid-improvement, late-spike less severe） |
| < 0.47 | > 0.55 | > 0.60 | combo 不夠，attractor 仍反撲，Path B reminder 重新 active |
| ≥ 0.50 | n/a | n/a | Curiosity 干擾 SNR，pilot 階段就不跑 full |
