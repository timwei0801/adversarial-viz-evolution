# Server Execution Prompt — exp8d Full RETRY (memory fragmentation fix)

**Date**: 2026-05-08
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**: ~17 hours

---

## v8d Full 上次崩盤回顧（2026-05-08）

### Pilot PASS（之前已確認）
ep4 top-1 = **0.362** — 9 次 Phase 1 實驗最佳，比 v8c-rerun (0.447) 好 8.5pp。

### Full 在 ep2 崩盤
第二次 vLLM 重啟（載入 SNR-filtered Red LoRA v2 adapter）時：
- GPU 1 nvidia-smi 報告 free 47.988 GiB
- 但 vLLM KV cache 算出 **−6.47 GiB**
- 300s timeout → trainer raise RuntimeError

**Root cause**: GPU memory **fragmentation**（不是 ollama / 不是別的 process）。每次 LoRA finetune 完，PyTorch caching allocator 留下碎片；nvidia-smi 看「free」但 vLLM 拿不到連續 KV cache block。

### v8d setup 為何特別脆弱

```
A6000 49 GB × util 0.45 = 22 GB 預算
- VL-7B + vision + tower-connector: ~17 GB
- max-loras 4 × rank 16 預留:        ~2 GB
                                    ─────
KV cache 餘裕:                       ~3 GB（極限）
```

3 GB 餘裕 ≈ 0 fragmentation tolerance。第 1 次重啟剛好過（+3.05 GiB），第 2 次有殘留碎片就崩。

## 本次 retry 修了什麼（commit `<HEAD>`）

| 改動 | From | To | 增加 KV headroom |
|------|------|----|-----------------|
| `gpu_memory_utilization` (yaml × 2) | 0.45 | **0.55** | +5 GiB |
| `--max-loras` (vllm_client.py:286) | 4 | **2** | +2 GiB |
| **總計** | | | **+7 GiB** |

訓練流程實際只同時用 Red + Blue 兩個 adapter，max-loras 4→2 對行為**零影響**。0.55 util 在 A6000 49GB 上等於 ~27 GB 預算（仍很保守）。

→ 預期 ~10 次 vLLM 重啟全部 OK。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機 GPU 1 = RTX 6000 Ada 49GB。
任務：retry v8d SNR + Curiosity combo full 30-epoch run（上次 ep2 因
GPU memory fragmentation 崩盤，這次 mac 已 push fix）。

GPU 1 應該空著（v8d 上次崩了、ollama 在 GPU 0 不影響我們）。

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
- `fix: v8d full memory fragmentation — raise vllm util 0.55 + max-loras 2`

確認 fix 真的在 code 裡：
```bash
grep "gpu_memory_utilization" experiments/configs/exp8d_snr_curiosity.yaml
# 預期：0.55

grep '"--max-loras"' src/llm/vllm_client.py
# 預期："--max-loras", "2",
```
兩個都對才能繼續。

### Step 2: Smoke test（5 分鐘）
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_snr_filter.py tests/training/test_curiosity_bonus.py -q --no-header
# 預期：30 passed
```

Config 驗證：
```bash
$PY -c "
import yaml, sys
sys.path.insert(0, '.')
from experiments.exp7_vl7b_adversarial import create_trainer_config
cfg = yaml.safe_load(open('experiments/configs/exp8d_snr_curiosity.yaml'))
tc = create_trainer_config(cfg, seed=42)
import yaml as _y
import os
# vllm util 從 yaml 進去要驗
util = cfg['vllm'].get('gpu_memory_utilization', cfg['vllm'].get('gpu_memory_util'))
assert util == 0.55, f'BAD util: {util}'
assert tc.snr_aware_filtering_enabled is True
assert tc.curiosity_bonus_coef == 0.3
print(f'OK: util={util}, snr+curiosity wired')
"
```

### Step 3: Pre-flight GPU 檢查
```bash
echo '=== GPU 1 status ==='
nvidia-smi --query-gpu=memory.free,memory.used --format=csv -i 1

free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU 1 free: ${free_mb} MB"
if [ "$free_mb" -lt 30000 ]; then
    echo "⚠️ GPU 1 less than 30GB free — abort or wait"
    exit 1
fi
echo "✓ GPU 1 has ≥30GB free, proceeding"

# 也順便看 GPU 0 (僅資訊用，不擋啟動)
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,name --format=csv | head -5
```

### Step 4: 啟動 v8d Full retry
```bash
mkdir -p logs/exp8d_full
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp8d_snr_curiosity.yaml \
    --seed 42 \
    > logs/exp8d_full/seed42_retry_${TS}.log 2>&1 &
echo "PID: $!"
echo "Log: logs/exp8d_full/seed42_retry_${TS}.log"
```

### Step 5: 監控（這次特別關注 vLLM 重啟）

每 1-2 小時抽看一次：

```bash
# 進度
tail -50 logs/exp8d_full/seed42_retry_*.log

# vLLM 重啟健康度（這是上次崩盤點，必看）
grep -E "vLLM.*restart|KV cache|Available KV|register_adapter" logs/exp8d_full/seed42_retry_*.log | tail -30

# Top-1 趨勢
grep -E "combo_top1_share|Epoch.*top1" logs/exp8d_full/seed42_retry_*.log | tail -20

# SNR filter 觸發 (預期 ~10 次, ep 2/5/8/.../29)
grep "\[SNR\] Filter:" logs/exp8d_full/seed42_retry_*.log
```

關鍵守關：
- **ep2 第 1 次 SNR-filtered finetune + vLLM 重啟（~16:30 等距時間點）**: 上次崩盤點，這次必須過
- **每次 vLLM 重啟 KV cache 應 ≥ +3 GiB**（不再是負數）
- **連續 3 次 vLLM 重啟成功** = fix work 確定

### Step 6: 失敗模式停手條件

| 症狀 | 處理 |
|------|------|
| 又看到 "Available KV cache memory: -X GiB" | fix 沒生效，停下貼 vLLM log |
| epoch 0 跑超過 60 分鐘 | nvidia-smi 看 vLLM hang |
| GPU 1 free 突然降到 < 20GB | 別人在搶卡，記錄但繼續 |
| Red LoRA rollback 出現 | 記錄但繼續 |
| 連續 3 個 epoch top-1 > 0.65 | v8d 跟 v8c 一樣 sustain failure，記錄繼續跑完 |
| Traceback / OOM | 立刻停下，貼 stderr 最後 100 行 |

### Step 7: 完成後完整回報

```bash
$PY << EOF
import json, glob, statistics
f = sorted(glob.glob('experiments/results/exp8d_snr_curiosity_seed42_*.json'))[-1]
d = json.load(open(f))
r = d['results']

print(f"Duration: {d['duration_hours']:.2f}h")
print()
print('Per-epoch top-1 / entropy / WR:')
for i in range(30):
    print(f"  ep{i:2d}: lvl={r['curriculum_level'][i]} "
          f"top1={r['combo_top1_share'][i]:.3f} "
          f"entropy={r['combo_entropy'][i]:.3f} "
          f"WR={r['red_win_rate'][i]:.3f}")

print()
print('=== v8d full vs v8c full 對比 ===')
v8c_top1 = [0.553,0.571,0.520,0.587,0.455,0.660,0.535,0.510,0.455,0.468,0.578,0.467,0.426,0.378,0.469,0.511,0.490,0.520,0.469,0.500,0.426,0.511,0.532,0.600,0.610,0.500,0.431,0.531,0.529,0.682]
print(f"ep0-13 mean:  v8d={statistics.mean(r['combo_top1_share'][:14]):.3f} | v8c={statistics.mean(v8c_top1[:14]):.3f}")
print(f"ep14-22 mean: v8d={statistics.mean(r['combo_top1_share'][14:23]):.3f} | v8c={statistics.mean(v8c_top1[14:23]):.3f}")
print(f"ep23-29 mean: v8d={statistics.mean(r['combo_top1_share'][23:]):.3f} | v8c={statistics.mean(v8c_top1[23:]):.3f}")
print(f"ep29 final:   v8d={r['combo_top1_share'][29]:.3f} | v8c={v8c_top1[29]:.3f}")
EOF

grep "\[SNR\] Filter:" logs/exp8d_full/seed42_retry_*.log | wc -l
echo "(SNR filter trigger count)"
```

回報必填：

#### A. 訓練摘要
- 實際時長
- vLLM 重啟次數 / 是否全部成功
- Final / Max / Min Blue Acc
- Final / Max / Mean Red WR
- Final Curriculum Level + 各 level 範圍
- LoRA finetune 次數（Blue + Red, 含 rollback）
- 任何 traceback / OOM

#### B. 核心對照（v8d vs v8c full）
| 區段 | v8d | v8c |
|------|-----|-----|
| ep0-13 mean | <填> | 0.512 |
| ep14-22 mean | <填> | 0.492 |
| ep23-29 mean | <填> | **0.555** |
| ep29 | <填> | **0.682** |

#### C. SNR Filter 統計
- 觸發次數（預期 ~9-10）
- 平均 cull rate
- 任何 cull > 80% 的 epoch（可能後期 Red 收斂太狠）

#### D. 結果判讀
| ep23-29 mean | ep29 | 結論 |
|-------------|------|------|
| < 0.45 | < 0.45 | **強 PASS — 論文 §5 main result candidate** |
| 0.45-0.50 | < 0.50 | PASS — combo 解決了 v8c temporal failure |
| 0.50-0.55 | < 0.60 | 部分改善 |
| > 0.55 | > 0.60 | combo 不夠強，attractor 仍反撲 |

### Step 8: 同步回 mac
```bash
git add experiments/results/exp8d_snr_curiosity_seed42_*.json
git add logs/exp8d_full/

git commit -m "data: exp8d full SNR + Curiosity combo (retry, fragmentation fixed)

ep4 top-1: <填> (pilot: 0.362)
ep23-29 mean: <填> (v8c: 0.555)
ep29: <填> (v8c: 0.682)
vLLM restarts: <N>/9 successful

Combo verdict: <strong PASS / PASS / partial / FAIL>

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"

git push origin feature/vl7b-adversarial
```

## 不要做的事

- ❌ 不要降 gpu_memory_utilization 回 0.45（fix 就在這裡）
- ❌ 不要把 max-loras 改回 4（fix 就在這裡）
- ❌ 不要中途調 yaml — 跑完整 30 epoch 才有 paper-grade 數據
- ❌ 看到 ep5+ top-1 微幅升高不要停，看完整 30 epoch
```
