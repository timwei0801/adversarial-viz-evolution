# Server Execution Prompt — Phase 2 α + γ

**Date**: 2026-05-02
**Branch**: `feature/vl7b-adversarial`
**Estimated duration**:
- α (v4 Blue):  1–2 hours on RTX 6000 Ada (any GPU with vLLM)
- α (v5 Blue):  1–2 hours
- γ (30 epochs, N=4, 80 datasets, v5 Blue): ~36–48 hours on GPU 0

**Phase 2 hypothesis**:
- **H4a (α)**: Phase-1-trained Blue acting as Critic measurably improves Generator output across the 6-dim quality reward (paired with-vs-without-critic).
- **H4b (γ)**: SFT best-of-N over the same 6-dim reward yields a Generator whose mean reward improves monotonically across epochs.

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB。
這是 Phase 2（自進化視覺化系統）的 server 執行步驟，分三跑：
  1) α 用 v4 Blue（對照 baseline）
  2) α 用 v5 Blue（主結果，等 v5 訓練完成後跑）
  3) γ 用 v5 Blue（30 epochs SFT best-of-N）

GPU 配置：
  - 如果 v5 Phase 1 還在 GPU 1 跑，α 用 GPU 0；γ 也用 GPU 0
  - 如果 v5 已完成，α 與 γ 都可以用 GPU 1（49GB 對 VL-7B + LoRA 充裕）
  - **不要**和 v5 Phase 1 同時搶 GPU

## 任務
1. 跑 α (v4 critic) → ~1-2 小時 → 出 paired t-test 對比
2. 跑 α (v5 critic) → ~1-2 小時 → 主結果
3. 跑 γ (v5 critic, 30 epoch) → ~36-48 小時 → 訓練曲線 + finetune history
4. 把所有結果 push 回 mac（experiments/results/ + outputs/phase2/）

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- vLLM server: 訓練腳本會自動啟動/重啟（埠 8001）
- Blue checkpoint:
  - v4: outputs/exp6sysopt_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/finetune_v4_epoch39/lora_adapter
  - v5: outputs/exp6sysopt_v5_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/finetune_v3_epoch29/lora_adapter
        （v5 共 3 次 finetune at epoch 9/19/29，使用最終 epoch29 checkpoint）

---

### Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -10
```

預期最近的 commit 應包含：
- `feat: phase2 alpha+gamma implementation`
- `docs: phase2 implementation ADR + QA report`
（commit subject 以實際為準，包含 phase2 字樣即可）

確認 ADR 與 QA 報告：
```bash
ls -la docs/decisions/2026-05-02-phase2-implementation.md \
       docs/test-reports/phase2-implementation-qa.md
```

確認測試資料集：
```bash
wc -l src/data/phase2_test_datasets.jsonl
# 預期 80
head -1 src/data/phase2_test_datasets.jsonl | python -m json.tool | head -10
```

### Step 2: Smoke test（5 分鐘，無 GPU 也能跑）
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_phase2_*.py -q --no-header
```
預期：66 passed, 1 skipped。

CLI smoke：
```bash
$PY experiments/phase2_alpha.py --smoke-test \
    --config experiments/configs/phase2_alpha_v4critic.yaml
$PY experiments/phase2_gamma.py --smoke-test \
    --config experiments/configs/phase2_gamma_v5critic.yaml
```
兩個都應 exit 0。如果 fail，貼錯誤訊息向使用者確認，**不要繼續**。

### Step 3: 確認 Blue checkpoint 存在
```bash
# v4（一定要存在）
ls outputs/exp6sysopt_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/v4/

# v5（5/2 已完成，3 次 finetune at epoch 9/19/29，使用最終 v3）
ls outputs/exp6sysopt_v5_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/finetune_v3_epoch29/lora_adapter/ 2>/dev/null \
  || echo "[!] v5 checkpoint 尚未存在或路徑不同，請 ls outputs/exp6sysopt_v5_vl7b_adversarial/ 確認"
```

如果 v5 checkpoint 還沒就緒，**先只執行 Step 4**（α v4），等 v5 完成後再回頭執行 Step 5 + 6。

---

### Step 4: 跑 α with v4 Blue critic（~1-2 小時）

```bash
mkdir -p logs/phase2/alpha_v4critic
nohup $PY experiments/phase2_alpha.py \
    --config experiments/configs/phase2_alpha_v4critic.yaml \
    > logs/phase2/alpha_v4critic/run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "PID: $!"
```

監控：
```bash
tail -f logs/phase2/alpha_v4critic/run_*.log
nvidia-smi
```

完成後檢查：
```bash
ls outputs/phase2/alpha_v4critic/
# 預期: alpha_results.json + episode JSONLs
$PY -c "
import json
d = json.load(open('outputs/phase2/alpha_v4critic/alpha_results.json'))
print('per_dataset:', len(d.get('per_dataset', [])))
print('with_critic_mean total:',  d['summary']['with_critic']['mean']['total'])
print('without_critic_mean total:', d['summary']['without_critic']['mean']['total'])
print('reward_gain_mean:', d.get('reward_gain_mean'))
print('ttest total:', d['summary']['ttest']['total'])
"
```

判讀：
- **reward_gain_mean > 0 且 t-test p < 0.05** → 支持 H4a（v4 critic 有實際引導效用）
- **gain ≈ 0 或 p > 0.10** → v4 critic 引導效果不顯著（可能是 attractor 限制）
- 不論結果如何，6 維度 per-dimension delta 都要記錄進論文 §5.X

---

### Step 5: 跑 α with v5 Blue critic（~1-2 小時，**必須在 v5 Phase 1 完成後**）

```bash
mkdir -p logs/phase2/alpha_v5critic
nohup $PY experiments/phase2_alpha.py \
    --config experiments/configs/phase2_alpha_v5critic.yaml \
    > logs/phase2/alpha_v5critic/run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "PID: $!"
```

完成後同 Step 4 檢查 `outputs/phase2/alpha_v5critic/alpha_results.json`。

**論文敘事**：v4 critic gain vs v5 critic gain → "Critic 能力提升直接傳遞到 Generator 表現"。

---

### Step 6: 跑 γ training with v5 Blue critic（~36-48 小時）

⚠️ **長跑作業**：30 epochs × 80 datasets × N=4 candidates = 9600 次 generate；
LoRA finetune 每 5 epoch 觸發一次（共 6 次 finetune）。

```bash
mkdir -p logs/phase2/gamma_v5critic
nohup $PY experiments/phase2_gamma.py \
    --config experiments/configs/phase2_gamma_v5critic.yaml \
    > logs/phase2/gamma_v5critic/run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo "PID: $!"
```

監控（每 1-2 小時看一次）：
```bash
tail -100 logs/phase2/gamma_v5critic/run_*.log
nvidia-smi

# 看當前 epoch 與 reward 趨勢
grep "Epoch.*mean_reward" logs/phase2/gamma_v5critic/run_*.log | tail -10
```

關鍵監控點：
1. **Epoch 0 baseline reward**：通常 0.55–0.70（規則式 Generator + v5 critic）
2. **Epoch 5 第一次 finetune**：should_finetune 觸發，LoRA 訓練 ~10-15 分鐘
3. **Epoch 10-20**：reward 應該開始上升，如果完全不動 → finetuner 沒吃到 ChatML
4. **Epoch 30 final reward** vs baseline → improvement_vs_baseline

### Resume（中斷時）
```bash
$PY experiments/phase2_gamma.py \
    --config experiments/configs/phase2_gamma_v5critic.yaml \
    --resume outputs/phase2/gamma_v5critic/checkpoints/checkpoint_epoch_<N>.json
```

---

### Step 7: 完成後回報

請依序提供：

**α 結果（v4 + v5 critic）**
1. v4 critic: with vs without 6 維度 mean、reward_gain_mean、t-test p
2. v5 critic: 同上
3. v4 vs v5 gain delta（v5 應比 v4 更高，否則回報異常）

**γ 結果**
4. 實際完成 epoch 數、實際時長
5. Baseline reward (epoch 0) vs Final reward (epoch 29)
6. improvement_vs_baseline
7. Finetune history（6 次 LoRA train loss 走勢）
8. Per-epoch mean reward 曲線（提供 list）
9. 任何 traceback / OOM / finetune rollback

**結果檔案位置**
- `outputs/phase2/alpha_v4critic/alpha_results.json`
- `outputs/phase2/alpha_v5critic/alpha_results.json`
- `outputs/phase2/gamma_v5critic/gamma_results.json`
- `outputs/phase2/gamma_v5critic/checkpoints/checkpoint_epoch_*.json`
- `outputs/phase2/gamma_v5critic/episodes/gamma_chatml_*.jsonl`（SFT 訓練資料）
- `logs/phase2/{alpha_v4critic,alpha_v5critic,gamma_v5critic}/run_*.log`

---

### Step 8: 把結果同步回 mac
```bash
# 排除大檔（LoRA adapter 不要 push，太大）
git add outputs/phase2/alpha_v4critic/alpha_results.json
git add outputs/phase2/alpha_v5critic/alpha_results.json
git add outputs/phase2/gamma_v5critic/gamma_results.json
git add outputs/phase2/gamma_v5critic/checkpoints/
git add outputs/phase2/gamma_v5critic/episodes/  # ChatML JSONL，研究用
git add logs/phase2/

# LoRA adapter 太大，不 push（如果需要回 mac 用 rsync 或 scp）
# git add outputs/phase2/gamma_v5critic/lora/  ← 不要這行

git commit -m "data: phase2 alpha v4+v5 + gamma v5 results"
git push origin feature/vl7b-adversarial
```

---

## 結果判讀指南

### α 結果
- **v5 critic gain > v4 critic gain，p < 0.05** → 強支持 H4a，"Critic 能力傳遞" 寫進論文 §5.X
- **v5 critic gain > 0 但與 v4 無顯著差異** → critic coverage gap 限制，論文 §6 討論
- **v5 critic gain ≈ 0 或負值** → 強 negative result：「Phase 1 attractor robustness 透過 Phase 2 表現為 Generator blind spot inheritance」（這是預期的 finding，已在策略文件記錄）

### γ 結果
- **improvement_vs_baseline > 0.10，per-epoch 單調上升** → 大成功，H4b 成立
- **improvement 0.03–0.10，曲線有波動** → 部分成功，討論 LoRA capacity vs critic coverage 的 trade-off
- **improvement < 0.03 或下降** → SFT collapse / modal collapse，回頭考慮 DPO（時程允許的話）
- **finetune loss 不下降** → 檢查 ChatML messages 是否非空（QA 已驗 Bug #1 修復）

不論成敗，所有 episode JSONL + checkpoints 都要保留進論文素材。
```
