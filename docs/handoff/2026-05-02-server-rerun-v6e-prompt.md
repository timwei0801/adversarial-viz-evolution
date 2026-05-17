# Server Execution Prompt — exp6sysopt v6e seed 42

**Date**: 2026-05-02
**Branch**: `feature/vl7b-adversarial`
**Commits to verify on server**:
- `91acb72` feat: add R_empirical_success reward dimension (exp6sysopt-followup B)
- `8b37ee1` config: exp6sysopt v6e yaml (R_empirical_success weight=0.15)

**Estimated duration**: ~17-22 hours on RTX 6000 Ada 49GB (GPU 1) — comparable to v5 (17.4h).

**v6e hypothesis**: v5's 12x SFT scale only relaxed the attractor 7.9pp (59.2% → 51.3%). Baseline-attack samples were used at only 2.4% despite SFT supplying them at 15%. This indicates the bottleneck is **reward landscape**, not demonstration supply. v6e adds a 6th reward dimension `R_empirical_success` = mean success rate of each combo in recent episode history, directly signalling "cherry+color succeeds 33% of the time, attractor only 5%".

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
注意：v6e 訓練要跑在 GPU 1 (49GB)，不是 GPU 0。yaml 已寫死 gpu_id: "1"。
49GB 對 Qwen2.5-VL-7B + LoRA 足夠（v1-v5 都在這跑過）。

## 任務
跑 exp6sysopt v6e seed 42 的對抗訓練（30 epochs，~17-22 小時）。
這是 v5 的後繼版本，差異**僅在 reward 加第 6 維 R_empirical_success**，
其他訓練設定（SFT 資料、curriculum、threshold、learnability v2）全部繼承 v5。

## v5 vs v6e 對比
- v5: 12x SFT (350 條 anti-attractor) → L2 attractor share 51.3%（target <50%, FAIL by 1.3pp）
       baseline-attack 樣本 SFT 餵 15% 但 Red 實戰只用 2.4%
       → 強指向 reward landscape 是瓶頸而非 demonstration supply
- v6e: 加第 6 維 R_empirical_success (weight=0.15)
       公式：R_empirical(combo) = mean(success_rate of this combo in last 100 episodes)
            其中 success = render_success AND NOT blue_detected
       cold_start=5：少於 5 次觀察的 combo 給中性值 0.5（避免單次成功就 R=1.0）
       hypothesis: 直接告訴 Red「cherry+color 在你自己歷史上成功率 33%，
                  attractor 只有 5%」會把 reward gradient 從 attractor 拉開

## v6e acceptance criteria（vs v5 baseline）
Primary（任 2/3 = 成功）：
  - L2 combo_top1_share < 0.45 (was 0.51 in v5) — 跨過 strict 50% goal
  - cherry+outlier (attack-only) > 30% (was 21.5% in v5)
  - Top-1 combo 身份**改變**（不再是 baseline+color+truncated）

Secondary（資訊性）：
  - Red WR mean > 0.10 (was 0.08 final / 0.17 max in v5)
  - L2 combo entropy > 3.5 (was ~3.0 in v5)
  - avg_severity 維持 > 0.4（如果掉到 0.3 以下 = R_empirical 把 Red 拉去找弱攻擊鑽 Blue 盲點）

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution（請替換成 server 上的實際路徑）
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- GPU: 1 號（v6e yaml 已寫死 gpu_id: "1"）
- vLLM server: 訓練腳本會自動啟動/重啟（埠 8001）

## 執行步驟

### Step 1: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -3
```

預期最近 2 個 commit：
- `8b37ee1 config: exp6sysopt v6e yaml (R_empirical_success weight=0.15)`
- `91acb72 feat: add R_empirical_success reward dimension (exp6sysopt-followup B)`

如果 commit hash 不對或缺少這兩個 commit，停下來向使用者確認。

### Step 2: 確認新檔案存在
```bash
ls experiments/configs/exp6sysopt_v6e_vl7b_adversarial.yaml
ls tests/training/test_red_empirical_success.py
ls docs/dev_log/2026-05-02-empirical-success-reward.md
ls docs/qa/2026-05-02-empirical-success-review.md
```
全部應存在。

### Step 3: Smoke test（5 分鐘，最重要）
跑新加的 reward 測試 + 既有 reward regression：
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_red_empirical_success.py \
              tests/training/test_red_reward_v2.py \
              tests/training/test_combo_penalty_reward.py \
              tests/training/test_learnability_reward.py \
              -v --no-header 2>&1 | tail -20
```
預期：83 passed（30 v6e 新測試 + 53 既有）。

如果有任何 fail，**停下來向使用者報告**，不要繼續訓練。

### Step 4: 確認 v5 SFT 資料還在（v6e 沿用 v5 SFT）
```bash
wc -l data/red_agent_coldstart_sft_v5.jsonl
```
預期 ~350 行（v5 已驗證過、不需重檢）。如果不存在，停下來確認。

### Step 5: Config-only 驗證（30 秒，**不要用 --dry-run**）

⚠️ 警告：`--dry-run` flag 不是 quick config check。它會跑真的 25 epochs +
LoRA cold-start + vLLM restart，要好幾小時。改用純 in-process 驗證：

```bash
$PY -c "
import yaml
from experiments.exp5_vl7b_adversarial import create_trainer_config

with open('experiments/configs/exp6sysopt_v6e_vl7b_adversarial.yaml') as f:
    cfg = yaml.safe_load(f)

tc = create_trainer_config(cfg)

# v6e 三個新欄位必須正確
assert tc.red_empirical_success_weight == 0.15, f'BAD weight: {tc.red_empirical_success_weight}'
assert tc.red_empirical_success_window == 100, f'BAD window: {tc.red_empirical_success_window}'
assert tc.red_empirical_success_cold_start == 5, f'BAD cold_start: {tc.red_empirical_success_cold_start}'

# v5 既有 learnability v2 防回歸
assert tc.red_learnability_v2 is True, f'BAD v2 flag: {tc.red_learnability_v2}'
assert tc.red_learnability_detection_threshold == 0.4, f'BAD threshold: {tc.red_learnability_detection_threshold}'

# 訓練 epochs 是 yaml 真實值（不是 dry-run 縮減值）
assert tc.phase1_epochs == 30, f'BAD epochs: {tc.phase1_epochs}'

print('OK: all v6e + v5 critical fields wired correctly')
"
```

預期：所有 assert 通過，最後印 OK。如果任何 assert fail，**停下來貼錯誤訊息**，
不要進 Step 6。這個檢查純 Python，不啟 vLLM、不燒 GPU、不跑訓練，
30 秒內結束。

如果發現 launcher 沒讀某個 yaml field（assert fail），這代表 v6e yaml
的設定形同虛設，**必須在 launcher 補 wiring 後再跑**，不要硬上訓練。

### Step 6: 開始全量訓練
```bash
mkdir -p logs/exp6sysopt_v6e
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6sysopt_v6e_vl7b_adversarial.yaml \
    --seed 42 \
    > logs/exp6sysopt_v6e/seed42_${TS}.log 2>&1 &

echo "PID: $!"
echo "Log file: logs/exp6sysopt_v6e/seed42_${TS}.log"
```

### Step 7: 監控
每 30-60 分鐘檢查：
```bash
# 最新進度
tail -50 logs/exp6sysopt_v6e/seed42_*.log

# GPU 使用
nvidia-smi

# epoch 結果
ls -lt logs/exp6sysopt_v6e_vl7b_adversarial_seed42/epochs/ 2>/dev/null | head -5
```

關鍵監控點：

1. **Cold-start LoRA finetune (epoch 0)**：應 ~10-15 分鐘完成（350 條 SFT，與 v5 同）

2. **Epoch 1-5 (L1)**：
   - cherry_picking 應出現（v5 是 21.4%）
   - **看 red_reward_empirical_success 數值**：第一輪 epochs 應接近 0.5（cold-start 中性值）

3. **Epoch 5-15**：
   - red_reward_empirical_success 應開始分化：成功 combo 的值升、失敗 combo 的值降
   - 如果整體 empirical_success 平均值 < 0.1 持續多個 epoch，代表幾乎所有 combo 都失敗 → 訊號失效，記錄但繼續跑

4. **L1→L2 advance**：v5 在 epoch 19 advance，v6e 預期類似（threshold 0.07 同 v5）

5. **L2 epoch 20-29（v6e 的關鍵測試窗）**：
   - 看 combo_top1_share：
     * < 0.45 → v6e 大成功，第 6 維機制有效
     * 0.45-0.50 → 中等成功，跨過 strict goal
     * 0.50-0.55 → 跟 v5 同等級，邊際效應
     * \> 0.55 → 完全失敗，論文寫成「reward landscape 第 5 個 axis 也打不破」
   - 看 top-1 combo 身份：
     * 仍是 baseline+color+truncated → attractor 結構性穩定（Finding 17 升級為 5 axes robust）
     * 改變身份 → reward 機制有效，新攻擊路徑出現

6. **avg_severity 監控**：
   - 維持在 0.4-0.6 區間 → 健康
   - 掉到 < 0.3 → R_empirical 把 Red 拉去找弱攻擊（Blue 盲點），記錄並回報
     （這是已預料的 failure mode，不算 bug，但要寫進論文）

### Step 8: 完成後回報

訓練結束（30 epochs 完成 或 patience early-stop），請報告以下完整數據：

#### A. 訓練摘要
- 實際時長（hours）
- 完成的 epochs 數 / 是否 early-stop
- Final Blue Accuracy / Max Blue Accuracy / Min Blue Accuracy
- Final Red WR / Max Red WR / mean Red WR
- Final Curriculum Level + 各 level 的 epoch 範圍
- LoRA finetune 次數（Blue/Red 各幾次、有無 rollback）
- 任何 traceback / OOM / 異常事件

#### B. Acceptance criteria 評估
依照前面列的 v6e acceptance criteria 逐項打勾或叉，**並列出實際數值**：
- [ ] L2 combo_top1_share < 0.45 (實際: ___)
- [ ] cherry+outlier (attack-only) > 30% (實際: ___)
- [ ] Top-1 combo 身份改變（實際 top-1: ___）
- [ ] Red WR mean > 0.10 (實際: ___)
- [ ] L2 combo entropy > 3.5 (實際: ___)
- [ ] avg_severity > 0.4 (實際: ___)

#### C. L2 詳細分佈（最重要）
從 epochs 20-29 的 attack-only episodes 抓：
- L2 combo top-5（含 share %）
- L2 misleader type 分佈 top-10（vs v5 對照）
- L2 平均 reward 分解（validity / learnability / severity / diversity / **empirical_success**）

#### D. R_empirical_success 動態（v6e 獨有）
- 各 epoch 的 red_reward_empirical_success 平均值（30 個數字）
- 從哪個 epoch 開始分化（不再都是 0.5）
- 哪些 combo 的 empirical_success 最高 / 最低
- attractor combo 的 empirical_success 在訓練後期是多少（預期應該被 Red 觀察到「我自己都打不過 5%」）

#### E. 檔案保存清單
確認以下檔案存在且可讀：
- experiments/results/exp6sysopt_v6e_vl7b_adversarial_seed42_*.json
- logs/exp6sysopt_v6e_vl7b_adversarial_seed42/{epochs,episodes,charts}/
- outputs/exp6sysopt_v6e_vl7b_adversarial/{red,blue}-agent-evolved_lora_checkpoints_seed42/

### Step 9: 把結果同步回 mac
```bash
# 只 commit results JSON（logs 和 checkpoints 因 gitignored）
git add experiments/results/exp6sysopt_v6e_*.json
git commit -m "data: exp6sysopt v6e seed 42 results

Empirical-success-aware reward (weight=0.15) result vs v5 baseline.
L2 combo_top1_share: <填實際值>%  (v5: 51.3%)
cherry+outlier: <填實際值>%  (v5: 21.5%)
Top-1 combo: <填實際 combo>  (v5: baseline+color+truncated)

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git push origin feature/vl7b-adversarial
```

## 結果判讀指南（給使用者參考，server 不需自己判斷）

| L2 top-1 share | cherry+outlier | 結論 | 後續動作 |
|---|---|---|---|
| < 0.40 | > 35% | **大成功** — reward 機制 break attractor | 跑 seed 123 confirm，寫論文 §5.X 為強 positive result |
| 0.40-0.50 | 25-35% | **中等成功** — 跨過 strict goal | 跑 seed 123 confirm，寫成「Finding 17 加固，attractor robust to 5 axes including success-aware reward」|
| 0.50-0.55 | 20-30% | **微改善** — v5 同等級 | N=1 即可，論文寫 negative result，N axes 從 4 升 5 |
| > 0.55 | < 20% | **完全失敗** | 檢查 avg_severity：若 < 0.3 表示 R_empirical 找弱攻擊；若 > 0.4 表示機制 inert。論文寫 strong negative |

不論成敗，請完整保留：
- experiments/results/*.json
- logs/exp6sysopt_v6e_vl7b_adversarial_seed42/{epochs,episodes}/
- outputs/exp6sysopt_v6e_vl7b_adversarial/*_lora_checkpoints_seed42/

跑完之後 mac claude-code 會 pull 結果做完整分析。
```

---

## Acceptance summary（給使用者快速參考）

跟 v5 完全一樣的 setup，只多一個 reward 維度。風險低（weight=0.0 時程式碼路徑與 v5 完全一致，已測 53 個 regression test）。

預期效果機率分配（前次討論結論）：
- **大成功（top-1 < 45%）**：20%
- **中等改善（top-1 45-50%）**：45%
- **微改善（top-1 50-55%）**：30%
- **失敗（top-1 > 55% 或 severity 崩）**：5%

期望值約 47-49% L2 top-1 share（v5 是 51.3%，預期再鬆 3-5pp）。

不論落在哪個情境，**論文價值都正向**：
- 大成功 → 多 1 個 positive result（OpenAI 機制有效），但 Finding 17 從鐵證降為條件成立
- 中等改善 → 最理想，跨過 strict goal + Finding 17 加固
- 微改善 → Finding 17 從「robust to 4 axes」升為「robust to 5 axes including the most theoretically motivated one」
- 失敗 → strong negative result，DAPO/GRPO 必要性論證更強
