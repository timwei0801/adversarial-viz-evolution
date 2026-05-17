# Server Execution Prompt — exp6sysopt seed 42

**Date**: 2026-04-29
**Branch**: `feature/vl7b-adversarial`
**Target commit**: latest after exp6sysopt merge
**Estimated duration**: ~30 hours on RTX Pro 6000 96GB

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX Pro 6000 96GB（GPU 1）。

## 任務
跑 exp6sysopt seed 42 的完整對抗訓練（100 epochs，~30 小時）。
這是綜合 11 個系統優化修復的實驗（修1-11）。
詳細修改說明見 commit log 與 docs/handoff/2026-04-28-optimization-handoff.md。

## 環境
- 專案路徑：/path/to/adversarial-viz-evolution（請替換成 server 上的實際路徑）
- Python：使用 conda env `adviz` 裡的 python（路徑請依 server 設定，例如
  `/home/<user>/miniconda3/envs/adviz/bin/python`）
- GPU：1 號（exp6sysopt yaml 已寫死 gpu_id: "1"）
- vLLM server：訓練腳本會自動啟動/重啟（埠 8001）

## 執行步驟

### Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -8   # 確認看到 109eb11 (exp6sysopt yaml) 與 0bfb564 (修1+3) 等
```

預期最近的 commit（HEAD = e62e3a6 或更新）：
- `e62e3a6 fix: address QA review findings on exp6sysopt (1 HIGH, 2 MED, 1 LOW)`
- `d5f4ae8 Merge feature/exp6sysopt-system-optimization: comprehensive 11-fix optimization`
- `dbc17ee docs: server execution prompt for exp6sysopt seed 42 training`
- `109eb11 feat: exp6sysopt yaml config for comprehensive system optimization`
- `0bfb564 fix: novelty signature + vllm adapter cleanup (修1, 修3)`
- `7781425 feat(red_agent): clamp severity to per-type metadata range (修9)`
- `9d8a967 feat(freeform): allow data.* field paths in freeform mode (修7)`
- `f785bfc feat(manipulators): add cherry/outlier/baseline data manipulators (修6)`
- `c37b31c feat(curriculum): wire lower_level_ratio from yaml config (修8)`
- `9ebc0be feat(bandit): add UCB pseudocount smoothing flag (修10)`

如果 pull 後沒看到這些 commit，停下來向使用者確認 — 可能 push 還沒完成。

### Step 2: Smoke test（10 分鐘）
跑 unit test 確認環境正常：
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python   # 改成 server 上實際路徑
$PY -m pytest tests/training/test_data_manipulators.py \
              tests/training/test_severity_clamping.py \
              tests/training/test_bandit_pseudocount.py \
              tests/training/test_combo_global_search.py \
              tests/training/test_learnability_reward.py \
              tests/test_freeform_data_fields.py \
              tests/llm/test_vllm_client_shared_state.py \
              -q --no-header
```
**預期**：106 passed（87 原始 + 12 learnability v2 + 7 shared adapter）

整體 baseline：
```bash
$PY -m pytest tests/ --no-header -q 2>&1 | tail -3
```
應顯示 `2 failed, 1051 passed, 19 skipped, 0 errors`。
2 個 fail (`test_create_trainer_config_updated_epochs`, `test_create_baseline_chart`)
是 pre-existing，與 11+QA 修復無關。**0 errors** 是 QA 修復後的關鍵指標。

如果有任何 fail，停下來貼錯誤訊息向使用者確認，不要繼續訓練。

### Step 3: Dry-run（2-5 分鐘）
```bash
$PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_vl7b_adversarial.yaml \
    --seed 42 \
    --dry-run 2>&1 | tee logs/exp6sysopt_dry_run_seed42.log
```
**檢查 log 中應出現**：
- `Severity mapping default (seed=42): {...}`（修2 確認）
- `Blue Agent confidence_threshold = 0.4 (from yaml)`（修4 確認）
- `Red Agent freeform mode initialized`（freeform 模式正確）
- `CurriculumScheduler initialized with 5 levels`
- 任何 traceback / ImportError → 停下來，貼 log 找使用者確認

### Step 4: 啟動正式訓練（背景跑）
```bash
mkdir -p logs/exp6sysopt
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_vl7b_adversarial.yaml \
    --seed 42 \
    > logs/exp6sysopt/seed42_$(date +%Y%m%d_%H%M%S).log 2>&1 &

echo "Training PID: $!"
```

把 PID 記下來，並輸出：
```
Training started.
PID: <pid>
Log: logs/exp6sysopt/seed42_<timestamp>.log
Wandb run name: exp6sysopt_vl7b_adversarial
```

### Step 5: 前 30 分鐘監控
等 30 分鐘後（vLLM 啟動 + 第一個 epoch 大約需要 15-20 分鐘），用 `tail -200`
看 log 並回報以下指標：
1. vLLM server 是否成功啟動（搜尋 `vLLM ... ready`）
2. Epoch 1 是否完成（搜尋 `Epoch 1/100 complete` 或 `phase1/blue_accuracy`）
3. 第一輪 freeform Red Agent 的 LLM 呼叫是否正常（不要 OOM、不要 timeout）
4. 有沒有出現 `data.cherry_pick_keep_ratio` 或其他 `data.*` 欄位（修7 動起來的訊號）
5. 第一輪 Blue accuracy 數字（用來和 exp5e baseline ~0.80 比對）

如果 OOM：減少 vllm.gpu_memory_utilization (yaml 預設 0.45)，重啟。
如果 vLLM 啟動失敗：貼最後 100 行 log 給使用者。

### Step 6: 長期監控（每 2-4 小時抽查一次）
- `tail -50 logs/exp6sysopt/seed42_*.log` 看最新 epoch
- `wandb` 已啟用，遠端可看到 dashboard
- 重點監控：
  - `phase1/curriculum_level`：應該逐步從 1 升到 5
  - `phase1/blue_accuracy`：應該在 0.65-0.80 區間（比 exp5e 的 0.80 更低代表
    threshold/learnability 修復生效）
  - `phase1/red_win_rate`：應該 ≥ 0.05
  - 有沒有 finetune rollback（`finetune_rolled_back > 0` 表示 LoRA 訓壞）

## 完成後輸出
訓練跑完（約 30 小時）後，輸出：
1. 總 epoch 數（理想 100，可能因為 patience 提早停）
2. 最終 blue_accuracy 與 max blue_accuracy
3. 最終 curriculum level
4. 訓練總時長
5. Log 路徑、wandb URL、checkpoint 路徑
6. Outputs 目錄完整路徑（要回傳分析）

## 關鍵驗收（訓練後使用者會檢查）
1. attractor 是否換掉（不再是 baseline+color+truncated）
2. 至少 3 個之前 0% 的類型（cherry/outlier/baseline）出現 > 2%
3. L2 top-1 combo share < 35%（exp5e 是 56.5%）

## 不要做的事
- 不要修改任何程式碼或 yaml
- 不要 commit 或 push
- 不要重新跑 exp5/5b/5c/5d/5d2/5e
- 不要動其他 GPU
- 訓練中斷後不要自己 restart — 先回報使用者
```

---

## 給原始使用者（chwei9181@gmail.com）的提示

把上面 ``` ``` 框起來的內容整段複製，把 `path/to/adversarial-viz-evolution` 和
`/home/<user>/miniconda3/envs/adviz/bin/python` 改成 server 上實際路徑後，貼給
server 那台機器的 Claude Code。

Server Claude 跑完訓練後（30 小時），把 outputs 目錄與 log 帶回本地，叫我幫你分析
並產出 attractor 對比 / per-type detection rate / curriculum 進展圖。
