# Server Execution Prompt — exp8 Attractor Mitigation Pilots

**Date**: 2026-05-06
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: 2 pilots × 1.5–3 hours each = 3–6 hours total
**Goal**: 篩選 GAPO / Curiosity / (SNR) 三個方向，找出能打破 attractor 的方法

---

## Pilot 設計脈絡

v7 EPO 結果：top-1 share = 0.546（v6e 0.566），entropy +35.6% 但 attractor 沒鬆動。
→ token-level entropy regularization 失敗，要試其他方向。

研究員調研（`docs/research/2026-05-06-attractor-mitigation-survey.md`）找出 4 個高評分可實作方向，本次 pilot 涵蓋 2 個（SNR 因 trainer.py rollout loop 改動風險高，暫時 scaffolding-only，不在本 pilot 跑）：

| Pilot | Mechanism | 預期 epoch-5 top-1 |
|-------|-----------|--------------------|
| **GAPO** | 對歷史出現太多次的 combo 加 -w·max(0, freq − 0.4)·weight reward penalty | 0.45–0.50 |
| **Curiosity** | 對歷史 count 少的 combo 加 +β/√count 探索 bonus | 0.40–0.45 |
| ~~SNR~~ | scaffolded only — 跑下去會 raise NotImplementedError，**不要跑** | n/a |

判讀標準（pass/fail）：
- pilot epoch-5 top-1 < v7 同期（v7 epoch 4-5 約 0.55–0.60）→ **PASS**，值得跑全量 30 epoch
- pilot epoch-5 top-1 ≈ v7 同期 → **FAIL**，方向無效，砍掉換下一個

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
任務：跑 2 個 5-epoch pilot 實驗，篩選 attractor mitigation 方向。

## 任務範圍
1. Pilot A: GAPO frequency penalty (5 epochs, ~1.5-3 小時)
2. Pilot B: Curiosity count-based bonus (5 epochs, ~1.5-3 小時)
3. **不要跑 SNR pilot**（scaffolding only，會 raise NotImplementedError）
4. 兩個 pilot 跑完後比較 epoch-5 top-1 share，回報結果

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- GPU: 1 號（yaml 已寫死 gpu_id: "1"）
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

預期最近 commit 包含：
- `feat: exp8 attractor mitigation pilots (GAPO + Curiosity + SNR scaffold)`
- 或同功能 commit 包含 exp8 字樣

確認新檔案：
```bash
ls experiments/configs/exp8_gapo_pilot.yaml \
   experiments/configs/exp8_curiosity_pilot.yaml \
   experiments/configs/exp8_snr_pilot.yaml
ls tests/training/test_gapo_penalty.py \
   tests/training/test_curiosity_bonus.py \
   tests/training/test_episode_schema.py
```
全部應存在。

### Step 2: Smoke test（5 分鐘，無 GPU 也能跑）
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_gapo_penalty.py \
              tests/training/test_curiosity_bonus.py \
              tests/training/test_episode_schema.py \
              -v --no-header
```
預期：39 passed, 0 failed。

Config-only 驗證（30 秒，不啟 GPU）：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
for p in ['exp8_gapo_pilot.yaml', 'exp8_curiosity_pilot.yaml']:
    cfg = yaml.safe_load(open(f'experiments/configs/{p}'))
    tc = create_trainer_config(cfg, seed=42)
    assert tc.phase1_epochs == 5, f'BAD epochs in {p}: {tc.phase1_epochs}'
    assert tc.epo_entropy_coef == 0.0, f'BAD epo_coef in {p} (should be off)'
print('OK: GAPO + Curiosity pilot configs wired')
print(f'GAPO weight: {create_trainer_config(yaml.safe_load(open(\"experiments/configs/exp8_gapo_pilot.yaml\")), seed=42).gapo_frequency_penalty_weight}')
print(f'Curiosity coef: {create_trainer_config(yaml.safe_load(open(\"experiments/configs/exp8_curiosity_pilot.yaml\")), seed=42).curiosity_bonus_coef}')
"
```
預期輸出：
- OK: GAPO + Curiosity pilot configs wired
- GAPO weight: 0.5
- Curiosity coef: 0.3

任何 fail → **停下來向使用者報告**，不要繼續。

### Step 3: Pilot A — GAPO（~1.5–3 小時）

```bash
mkdir -p logs/exp8_gapo_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_gapo_pilot.yaml \
    --seed 42 \
    > logs/exp8_gapo_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8_gapo_pilot/seed42_${TS}.log"
```

監控（每 30 分鐘看一次）：
```bash
tail -50 logs/exp8_gapo_pilot/seed42_*.log
nvidia-smi
grep "Epoch.*top1\|combo_top1_share" logs/exp8_gapo_pilot/seed42_*.log | tail -10
```

關鍵監控點：
- **Epoch 0 結束**：應 ~25-30 分鐘，看 top-1 share
- **Epoch 4 結束（pilot 最後一輪）**：抓 top-1 share，這是 pilot 判讀標準

如果 epoch 0 跑超過 50 分鐘或出現 traceback，停下來貼錯誤。

完成後檢查：
```bash
ls experiments/results/exp8_gapo_pilot_seed42_*.json
$PY -c "
import json, glob
f = sorted(glob.glob('experiments/results/exp8_gapo_pilot_seed42_*.json'))[-1]
d = json.load(open(f))
# 從 result JSON 抓 epoch-4 top-1 share
# 結構可能是 results.epochs[4].combo_top1_share 或 results.per_epoch[4].combo_top1_share
# 用 keys() 偵測
top = d.get('results', d)
keys = list(top.keys())
print('Top-level keys:', keys[:15])
"
```

把 result JSON 路徑記下來，後面要對比。

### Step 4: Pilot B — Curiosity（~1.5–3 小時）

```bash
mkdir -p logs/exp8_curiosity_pilot
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_curiosity_pilot.yaml \
    --seed 42 \
    > logs/exp8_curiosity_pilot/seed42_${TS}.log 2>&1 &
echo "PID: $!"
```

監控同 Step 3。

### Step 5: 比較 + 回報

跑完兩個 pilot 後，比較：

```bash
$PY -c "
import json, glob
for tag in ['gapo', 'curiosity']:
    files = sorted(glob.glob(f'experiments/results/exp8_{tag}_pilot_seed42_*.json'))
    if not files:
        print(f'{tag}: NO RESULT FILE')
        continue
    d = json.load(open(files[-1]))
    print(f'--- {tag} pilot ---')
    # 印關鍵 metric（結構依實際 JSON adapt）
    print(json.dumps(d.get('summary', {}), indent=2)[:1000])
"
```

回報格式（給使用者）：

#### Pilot A (GAPO) 結果
- 實際時長
- Epoch 0 top-1 share / Epoch 4 top-1 share
- Red WR mean (epoch 0-4)
- Misleader type 分佈 top-3
- 任何 traceback / OOM / red lora rollback

#### Pilot B (Curiosity) 結果
- 同上格式

#### 比較
- v7 epoch-5 top-1: 0.55–0.60（baseline）
- v6e epoch-5 top-1: 估 0.55+（baseline）
- GAPO epoch-5 top-1: <填>
- Curiosity epoch-5 top-1: <填>
- **判讀**：哪個 < v7 baseline 5pp 以上 → PASS，建議跑全量 30 epoch
- **若兩個都 FAIL** → SFT-based 框架窮盡，請使用者決定是否進 RL paradigm 或直接寫論文

### Step 6: 把結果同步回 mac
```bash
git add experiments/results/exp8_gapo_pilot_seed42_*.json
git add experiments/results/exp8_curiosity_pilot_seed42_*.json
git add logs/exp8_gapo_pilot/ logs/exp8_curiosity_pilot/

git commit -m "data: exp8 GAPO + Curiosity pilot results (5-epoch)

Pilot A (GAPO weight=0.5, threshold=0.4):
  epoch-5 top-1 share: <填>

Pilot B (Curiosity coef=0.3):
  epoch-5 top-1 share: <填>

v7 baseline epoch-5: ~0.55-0.60

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git push origin feature/vl7b-adversarial
```

---

## 失敗模式處理

| 症狀 | 處理 |
|------|------|
| Smoke test fail (39 個 unit test 沒全綠) | 停下來貼錯誤，不要繼續 |
| Pilot 啟動 5 分鐘內 traceback | 停下來貼最後 50 行 stderr |
| Epoch 0 跑超過 50 分鐘 | nvidia-smi 看是不是 vLLM hang，必要時 kill 重啟 |
| Red LoRA finetune 失敗 | v7 修過的 EPO patches 應仍生效，如果再炸貼 worker stderr |
| 兩個 pilot 結果都跟 v7 一樣 | 不要嘗試第三個 pilot，回報「SFT 框架窮盡」結論 |

## 不要做的事

- ❌ 不要跑 SNR pilot（scaffolding only，會 NotImplementedError）
- ❌ 不要修改 yaml 參數（如 GAPO weight、Curiosity coef）— 這是 pilot baseline，調參要等 pilot 結果出來再說
- ❌ 不要跳過 smoke test
- ❌ Red LoRA rollback 出現時，不要手動 disable rollback——記錄就好
```

---

## 結果判讀指南（給使用者參考）

| GAPO ep-5 | Curiosity ep-5 | 結論 | 建議下一步 |
|-----------|----------------|------|------------|
| < 0.45 | < 0.45 | 兩個都成功，選低的跑全量 | 跑 30 epoch + seed 123 confirm |
| < 0.45 | ≥ 0.50 | GAPO 有效，Curiosity 無效 | 跑 GAPO 全量 30 epoch |
| ≥ 0.50 | < 0.45 | Curiosity 有效，GAPO 無效 | 跑 Curiosity 全量 30 epoch |
| 0.45-0.50 | 0.45-0.50 | 兩個微改善，效果有限 | **不跑全量**，論文寫 partial findings |
| ≥ 0.55 | ≥ 0.55 | 兩個都 FAIL | **SFT 框架窮盡** → 論文 future work 列 GRPO/RAGEN-2 SNR full |

不論成敗，pilot 結果**都會進論文 §5/§6**：
- PASS → 主要 positive contribution
- FAIL → 強 negative ladder evidence（v5 / v6e / v7 / GAPO / Curiosity 五層系統性排除）

跑完之後 mac claude-code 會 pull 結果做完整分析、整合到論文 §5/§6。
