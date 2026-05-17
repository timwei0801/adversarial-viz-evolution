# Server Execution Prompt — exp8 Pilot Round 2

**Date**: 2026-05-06
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: 30 min GAPO 驗證 + 2.5h Curiosity 重跑 = ~3 hours
**Goal**: 確認 GAPO penalty 是否真的觸發 + Curiosity 拉高 coef 嘗試突破 5pp 門檻

---

## Pilot v1 結果回顧（給 server claude code 參考）

| 指標 | v7 ep4 | GAPO v1 (w=0.5) | Curiosity v1 (β=0.3) |
|------|--------|------------------|----------------------|
| top-1 share | 0.506 | 0.641 (+13.5pp ❌) | 0.461 (-4.5pp ⚠) |
| combo_entropy | 3.160 | 2.408 (worse) | 3.414 (better) |
| red_diversity | n/a | 0.401 | 0.537 (best) |

**Curiosity 三項指標都對方向**，差 0.5pp 沒過 5pp 門檻 → 拉高 coef 試試。

**GAPO 看似反效果**，但 v1 server 報告查的是 `red_reward_combo_penalty`（v6e legacy 欄位）—— GAPO 的真實值是寫在 `gapo_penalty` 欄位。需要先**驗證 v1 GAPO penalty 是否真的有觸發**，再決定要不要重跑。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
這是 exp8 pilot round 2，分兩個 task：

Task 1: 從既有 v1 GAPO result JSON 驗證 penalty 是否真的觸發（不重跑）
Task 2: 用 coef=0.7 重跑 Curiosity pilot 5 epochs（拉高強度試突破 5pp 門檻）

GPU 配置：用 GPU 1（v5/v6e/v7 都在這跑）。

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
- `feat: exp8 pilot v2 — Curiosity coef=0.7 + GAPO penalty audit`
- 或同功能 commit

確認新 yaml：
```bash
ls experiments/configs/exp8_curiosity_pilot_v2.yaml
```

---

### Step 2: GAPO Penalty Audit（30 分鐘，不重跑）

我們要驗證 v1 GAPO 跑出來的 result JSON 是否真的有非零 `gapo_penalty`。

#### Step 2a: 找 v1 GAPO result JSON
```bash
ls -lt experiments/results/exp8_gapo_pilot_seed42_*.json | head -3
GAPO_JSON=$(ls -t experiments/results/exp8_gapo_pilot_seed42_*.json | head -1)
echo "Auditing: $GAPO_JSON"
```

#### Step 2b: 檢查 reward 欄位是否包含 gapo_penalty
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY << EOF
import json, glob
f = sorted(glob.glob('experiments/results/exp8_gapo_pilot_seed42_*.json'))[-1]
d = json.load(open(f))

# 找 per-episode 紀錄（schema 可能在 d['episodes'] 或 d['per_epoch'][i]['episodes']）
print('=== Top-level keys ===')
print(list(d.keys()))
print()

# 嘗試從 epochs 結構抓 reward breakdown
if 'epochs' in d:
    e0 = d['epochs'][0] if isinstance(d['epochs'], list) else d['epochs']
    print('=== Epoch 0 keys ===')
    print(list(e0.keys())[:20] if isinstance(e0, dict) else 'not dict')

# 找 reward breakdown 平均值
print()
print('=== Looking for gapo_penalty in any nested struct ===')
def find_gapo(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if 'gapo' in k.lower() or 'penalty' in k.lower():
                print(f'  {path}.{k} = {v if not isinstance(v, (list, dict)) else type(v).__name__}')
            find_gapo(v, f'{path}.{k}')
    elif isinstance(obj, list) and len(obj) > 0:
        find_gapo(obj[0], f'{path}[0]')
find_gapo(d)
EOF
```

#### Step 2c: 從 episode log 抽樣（有沒有 gapo_penalty 非零）
```bash
# 找 episode JSONL（如果有）
ls logs/exp8_gapo_pilot_seed42/episodes/ 2>&1 | head -5

# 抓 epoch 4 任一 episode 的 reward breakdown
$PY << EOF
import json, glob, os
ep_dir = glob.glob('logs/exp8_gapo_pilot_seed42*/episodes/')
if not ep_dir:
    print('NO episode log dir found')
else:
    files = sorted(glob.glob(f'{ep_dir[0]}/episodes_epoch_4*.json'))
    if not files:
        print(f'No epoch-4 files in {ep_dir[0]}')
        print('Available:', sorted(os.listdir(ep_dir[0]))[:5])
    else:
        with open(files[0]) as f:
            episodes = json.load(f)
        # 找前 5 個 attack episodes，看 reward breakdown
        print(f'Total episodes in epoch 4: {len(episodes)}')
        attack_eps = [e for e in episodes if e.get('misleader_type', 'none') != 'none'][:5]
        for ep in attack_eps:
            print(f"  ep_id={ep.get('episode_id')}, type={ep.get('misleader_type')}, "
                  f"red_reward={ep.get('red_reward')}, "
                  f"strategy_combo={ep.get('strategy_combo')}")
            # gapo_penalty 在哪裡？也許在 reward_breakdown 或類似 nested struct
            for k in ep.keys():
                if 'gapo' in k.lower() or 'penalty' in k.lower() or 'breakdown' in k.lower():
                    print(f"    {k}: {ep[k]}")
EOF
```

判讀：
- **如果 `gapo_penalty` 欄位存在且有非零值**（即使少數 episode 有）→ GAPO wiring 正確，v1 結果是「機制反效果」（penalty 觸發但讓訓練更糟），這是 paper-ready negative finding，不需要重跑
- **如果完全找不到 `gapo_penalty` 欄位** → result JSON 沒 serialize 這個欄位（schema bug），但 wiring 可能仍生效。回報給 mac claude，**不要自行修**
- **如果 `gapo_penalty` 全為 0** → wiring 真的壞掉，回報 mac

把 audit 結果（找到/沒找到 gapo_penalty、看到的數值範圍）回報，**不要修 code**，由 mac 端決定下一步。

---

### Step 3: Curiosity coef=0.7 重跑（~2.5 小時）

不論 GAPO audit 結果如何，**直接跑 Curiosity v2**（mac 已經產出 yaml）。

#### Step 3a: Smoke test（5 分鐘，無 GPU）
```bash
$PY -m pytest tests/training/test_curiosity_bonus.py -v --no-header
```
預期 12 passed。

Config 驗證：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp8_curiosity_pilot_v2.yaml'))
tc = create_trainer_config(cfg, seed=42)
assert tc.curiosity_bonus_coef == 0.7, f'BAD coef: {tc.curiosity_bonus_coef}'
assert tc.phase1_epochs == 5, f'BAD epochs: {tc.phase1_epochs}'
assert tc.epo_entropy_coef == 0.0, f'BAD epo: {tc.epo_entropy_coef}'
print(f'OK: curiosity_v2 coef={tc.curiosity_bonus_coef}, epochs={tc.phase1_epochs}')
"
```
預期：`OK: curiosity_v2 coef=0.7, epochs=5`

#### Step 3b: 啟動訓練
```bash
mkdir -p logs/exp8_curiosity_pilot_v2
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8_curiosity_pilot_v2.yaml \
    --seed 42 \
    > logs/exp8_curiosity_pilot_v2/seed42_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8_curiosity_pilot_v2/seed42_${TS}.log"
```

#### Step 3c: 監控（每 30 分鐘）
```bash
tail -50 logs/exp8_curiosity_pilot_v2/seed42_*.log
nvidia-smi
grep "Epoch.*top1\|combo_top1_share\|curiosity_bonus" logs/exp8_curiosity_pilot_v2/seed42_*.log | tail -15
```

關鍵監控點：
- **Epoch 0 完成（~25 分鐘）**：top-1 share，跟 v1 比（v1 ep0 = 0.481）
- **Epoch 4 完成（~2.2-2.5h 總計）**：抓 top-1 share，這是判讀依據
- **Curiosity bonus 強度**：grep `curiosity_bonus`，coef=0.7 應該看到約是 v1 (coef=0.3) 的 2.3 倍 magnitude

如果 epoch 0 跑超過 50 分鐘或出 traceback，停下來貼錯誤。

---

### Step 4: 比較 + 回報

跑完後：
```bash
$PY << EOF
import json, glob
files = sorted(glob.glob('experiments/results/exp8_curiosity_pilot_v2_seed42_*.json'))
if not files:
    print('NO RESULT FILE FOUND')
else:
    d = json.load(open(files[-1]))
    print(f'File: {files[-1]}')
    # 印 epoch-level top-1 share
    if 'epochs' in d and isinstance(d['epochs'], list):
        for i, e in enumerate(d['epochs']):
            top1 = e.get('combo_top1_share', e.get('summary', {}).get('combo_top1_share'))
            ce = e.get('combo_entropy', e.get('summary', {}).get('combo_entropy'))
            print(f'  Epoch {i}: top1={top1}, combo_entropy={ce}')
EOF
```

回報格式（給使用者）：

#### Curiosity v2 (coef=0.7) 結果
- 實際時長
- 每 epoch top-1 share + combo_entropy（5 個數字 each）
- Red WR mean
- 任何 traceback / OOM / red lora rollback

#### GAPO v1 audit 結果（Step 2 的）
- gapo_penalty 欄位：存在/不存在、數值範圍
- 結論：wiring 正確 / serialization bug / wiring 真壞

#### 對照判讀
- v7 ep4 top-1: 0.506
- Curiosity v1 (β=0.3) ep4: 0.461 (-4.5pp)
- **Curiosity v2 (β=0.7) ep4: <填>**
  - < 0.456（過 5pp 門檻）→ **PASS**，建議跑全量 30 epoch
  - 0.456-0.476 → 改善但未達門檻，coef 邊際遞減
  - ≥ 0.480 → coef=0.7 沒有比 0.3 更好，coef 已過最佳點

---

### Step 5: 同步回 mac
```bash
git add experiments/results/exp8_curiosity_pilot_v2_seed42_*.json
git add logs/exp8_curiosity_pilot_v2/

git commit -m "data: exp8 Curiosity pilot v2 (coef=0.7) + GAPO audit

Curiosity v2 ep4 top-1: <填>  (v1 β=0.3: 0.461, v7: 0.506)
GAPO v1 audit: <填: penalty 真實觸發 / 沒觸發 / serialize bug>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

---

## 失敗模式處理

| 症狀 | 處理 |
|------|------|
| Step 2 找不到 episode log 目錄 | OK，從 result JSON 看就好；audit 結果寫「無 episode log，僅看 top-level result JSON」 |
| Step 2 result JSON 沒 gapo_penalty 欄位 | 不修，回報 mac，繼續做 Step 3 |
| Step 3 smoke test fail | 停下來貼錯誤 |
| Step 3 訓練 epoch 0 超過 50 分鐘 | nvidia-smi 看 vLLM hang |
| Step 3 Red LoRA cold-start 失敗 | 貼 worker stderr 最後 100 行 |

## 不要做的事

- ❌ 不要修改 GAPO wiring code（即使 audit 發現 bug，由 mac 決定）
- ❌ 不要重跑 GAPO（先 audit，下個 round 才決定要不要重跑）
- ❌ 不要嘗試 coef 以外的 Curiosity 參數（只動 coef=0.7 baseline）
```

---

## 結果判讀指南（給使用者參考）

| Curiosity v2 ep4 | GAPO audit | 結論 | 建議下一步 |
|-------------------|------------|------|------------|
| < 0.456 | wiring 正確 | Curiosity PASS, GAPO 機制反效果 | 跑 Curiosity 全量 30 epoch；GAPO 寫進論文 negative finding |
| < 0.456 | serialization bug | Curiosity PASS | 跑 Curiosity 全量；GAPO 待 schema fix 後重跑 |
| 0.456-0.476 | (任何) | Curiosity 邊際遞減 | 不再加碼，論文寫 partial improvement finding |
| ≥ 0.480 | (任何) | coef=0.7 反而退步 | Curiosity 已最佳化，宣告 SFT 框架窮盡 → Phase 2 + 論文 |

**不論結果如何，pilot 結果都進論文 §5/§6**：
- Curiosity v2 PASS → §5 paper-ready positive contribution
- 全 FAIL → §5/§6 強 negative ladder（v5/v6e/v7/GAPO/Curiosity 五層系統性排除）→ future work 列 RAGEN-2 SNR full / GRPO
