# Server Execution Prompt — exp7 EPO seed 42

**Date**: 2026-05-03
**Branch**: `feature/vl7b-adversarial`
**Commits to verify on server** (HEAD → older):
- `2ba84f1` feat: add EPO (entropy-regularized policy optimization) for Red LoRA
- `46a871b` docs: EPO implementation master prompt for handoff
- `1620123` docs: phase 1 final diagnosis and paper narrative (post-validation)
- `a558b0f` data: exp6sysopt v6e seed 42 results

**Estimated duration**: ~17-22 hours on RTX 6000 Ada 49GB (GPU 1) — comparable to v5/v6e.

**v7 hypothesis**: v6e 的 R_empirical_success (weight=0.15) 仍未打破 attractor combo (color_manipulation + truncated_axis, top-1 share 0.566)。Phase 1 的 9-10 次跑共同診斷：**root cause 是 policy entropy collapse，不是 reward 設計**。Red LoRA SFT finetune 早期就把 logits 分佈塌成 peaky，無論後續 reward signal 怎麼改，policy 都無法重新探索其他 misleader type。v7 在 Red LoRA 的 SFT compute_loss 加 EPO entropy bonus `-β·H(π_θ)` (β=0.05)，強制保持 logit 分佈廣度，讓 vLLM inference 時能 sample 到非 attractor 的 token。Reference: arXiv:2509.22576 (PPO setup)；本實作為 SFT-LoRA adaptation (novel contribution，詳見 dev log)。

---

## Copy-paste prompt for Server Claude Code

```
你是運行在 GPU server 上的 Claude Code。本機有 RTX 6000 Ada 49GB (GPU 1)。
注意：v7 訓練要跑在 GPU 1 (49GB)，不是 GPU 0。yaml 已寫死 gpu_id: "1"。
49GB 對 Qwen2.5-VL-7B + LoRA 足夠（v1-v6e 都在這跑過）。

## 任務
跑 exp7_epo seed 42 的對抗訓練（30 epochs，~17-22 小時）。
這是 v6e 的後繼版本，差異**僅在 Red LoRA SFT compute_loss 加 EPO
entropy bonus**（β=0.05），其他訓練設定（SFT 資料、curriculum、threshold、
learnability v2、R_empirical_success weight=0.15）全部繼承 v6e。

## v6e vs v7 對比
- v6e: 6 維 reward + R_empirical_success (weight=0.15)
       L2 attractor share = 0.566（vs strict goal <0.45 FAIL by 11.6pp）
       per-combo table: attractor 6% success vs cherry 50% — 證實
       問題不是「Red 不知道 attractor 失敗率高」，而是 policy entropy
       早期就塌掉、無法 sample alternative
- v7:  Red LoRA SFTTrainer.compute_loss 加 -β·H(π_θ) entropy bonus
       β = 0.05（保守 scale，~3-7% of typical SFT loss）
       Token-mean entropy on (labels != -100) positions, fp32-cast for bf16
       Cold-start SFT 強制 coef=0（不套 EPO）— 只在 LoRA finetune rounds 套用
       hypothesis: 強制 logits 分佈不要塌，留下 mass 給非 attractor token；
                   vLLM sampling 時就能跳出單一 strategy

## v7 acceptance criteria（vs v6e baseline）
Primary（任 2/3 = 成功）：
  - L2 combo_top1_share < 0.45 (was 0.566 in v6e)
  - red_policy_entropy_mean 沒有跌破 epoch 0 初始值的 70%
  - 至少 3 種 misleader type 各佔 > 5% (v6e 只有 2 種)

Secondary（資訊性）：
  - Red WR mean > 0.10 (was 0.08 in v6e)
  - LoRA training_loss 仍正常收斂（entropy bonus 沒搞壞訓練、不漲超過 v6e 20%）
  - L2 combo entropy > 3.5
  - avg_severity 維持 > 0.4

失敗模式（記錄但不停跑）：
  - Entropy 拉太高（H_mean > 0.9·log(V) ≈ 10.7）→ subprocess 會在 result
    JSON 加 epo_warning 欄位、parent log warning 但繼續跑
  - Entropy 維持但 attractor 不變 → β=0.05 不夠，下次 v7b 試 0.1
  - Curriculum 卡 L1 → entropy bonus 干擾 advance、需要降 advance threshold

## 環境
- 專案路徑: /path/to/adversarial-viz-evolution（請替換成 server 上的實際路徑）
- Python: /home/<user>/miniconda3/envs/adviz/bin/python
- GPU: 1 號（v7 yaml 已寫死 gpu_id: "1"）
- vLLM server: 訓練腳本會自動啟動/重啟（埠 8001）

## 執行步驟

### Step A: Pull 最新 code
```bash
cd /path/to/adversarial-viz-evolution
git fetch origin
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git log --oneline -4
```

預期最近 4 個 commit（HEAD → older）：
- `2ba84f1 feat: add EPO (entropy-regularized policy optimization) for Red LoRA`
- `46a871b docs: EPO implementation master prompt for handoff`
- `1620123 docs: phase 1 final diagnosis and paper narrative (post-validation)`
- `a558b0f data: exp6sysopt v6e seed 42 results`

如果 commit hash 不對或缺少 `2ba84f1`，停下來向使用者確認。

### Step B: 確認新檔案存在
```bash
ls experiments/configs/exp7_epo_vl7b_adversarial.yaml
ls experiments/configs/exp7_baseline_vl7b_adversarial.yaml
ls experiments/exp7_vl7b_adversarial.py
ls tests/training/test_epo_entropy.py
ls docs/dev_log/2026-05-03-epo-implementation.md
ls docs/qa/2026-05-03-epo-review.md
```
全部應存在。

### Step C: Smoke test（5 分鐘，最重要）
跑既有 reward 測試 + 新加 EPO 測試 — **必須 98 全綠**：
```bash
PY=/home/<user>/miniconda3/envs/adviz/bin/python
$PY -m pytest tests/training/test_red_reward_v2.py \
              tests/training/test_combo_penalty_reward.py \
              tests/training/test_learnability_reward.py \
              tests/training/test_red_empirical_success.py \
              tests/training/test_epo_entropy.py \
              -v --no-header 2>&1 | tail -20
```
預期：83 + 15 = 98 passed, 0 failed。

如果有任何 fail，**停下來向使用者報告**，不要繼續訓練。

### Step D: 確認 v6e SFT 資料還在（v7 沿用 v6e SFT）
```bash
wc -l data/red_agent_coldstart_sft_v5.jsonl
```
預期 ~350 行（v5/v6e 已驗證、不需重檢）。如果不存在，停下來確認。

### Step E: Config-only 驗證（30 秒，**不要用 --dry-run**）

⚠️ 警告：`--dry-run` flag 不是 quick config check（v6e 教訓：會跑真的 25
epochs + LoRA cold-start + vLLM restart，要好幾小時）。改用純 in-process
驗證：

```bash
$PY -c "
import yaml
from experiments.exp7_vl7b_adversarial import create_trainer_config

with open('experiments/configs/exp7_epo_vl7b_adversarial.yaml') as f:
    cfg = yaml.safe_load(f)

tc = create_trainer_config(cfg)

# v7 EPO 三個新欄位必須正確
assert tc.epo_entropy_coef == 0.05, f'BAD coef: {tc.epo_entropy_coef}'
assert tc.epo_apply_to == 'red', f'BAD apply_to: {tc.epo_apply_to}'
assert tc.epo_min_entropy_threshold == 0.0, f'BAD threshold: {tc.epo_min_entropy_threshold}'

# Red LoRA 收到 EPO 設定（apply_to == 'red'）
assert tc.red_lora_config.epo_entropy_coef == 0.05, \
    f'BAD red_lora coef: {tc.red_lora_config.epo_entropy_coef}'

# Blue LoRA 不應收到 EPO（apply_to == 'red' only）
# 若 LoRAConfig 預設為 0.0，這條 assert 會幫忙確認 wiring 沒誤把 Blue 也打開
if hasattr(tc, 'blue_lora_config'):
    assert tc.blue_lora_config.epo_entropy_coef == 0.0, \
        f'BAD blue_lora coef: {tc.blue_lora_config.epo_entropy_coef}'

# v6e 既有設定防回歸（v7 = v6e + EPO）
assert tc.red_empirical_success_weight == 0.15, \
    f'BAD empirical weight: {tc.red_empirical_success_weight}'
assert tc.red_learnability_v2 is True, f'BAD v2 flag: {tc.red_learnability_v2}'
assert tc.red_learnability_detection_threshold == 0.4, \
    f'BAD threshold: {tc.red_learnability_detection_threshold}'
assert tc.phase1_epochs == 30, f'BAD epochs: {tc.phase1_epochs}'

print('OK: all v7 EPO + v6e critical fields wired correctly')
print(f'  epo_entropy_coef = {tc.epo_entropy_coef}')
print(f'  epo_apply_to = {tc.epo_apply_to}')
print(f'  red_lora.epo_entropy_coef = {tc.red_lora_config.epo_entropy_coef}')
"
```

預期：所有 assert 通過，最後印 OK + 三個 EPO 欄位值。如果任何 assert
fail，**停下來貼錯誤訊息**，不要進 Step F。這個檢查純 Python，不啟
vLLM、不燒 GPU、不跑訓練，30 秒內結束。

如果發現 launcher 沒讀某個 yaml field（assert fail），這代表 v7 yaml
的設定形同虛設，**必須在 launcher 補 wiring 後再跑**，不要硬上訓練。

### Step F: 開始全量訓練
```bash
mkdir -p logs/exp7_epo
TS=$(date +%Y%m%d_%H%M%S)
nohup $PY experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp7_epo_vl7b_adversarial.yaml \
    --seed 42 \
    > logs/exp7_epo/seed42_${TS}.log 2>&1 &

echo "PID: $!"
echo "Log file: logs/exp7_epo/seed42_${TS}.log"
```

### Step G: 監控（v7 獨有重點：盯 entropy 數值）
每 30-60 分鐘檢查：
```bash
# 最新進度
tail -50 logs/exp7_epo/seed42_*.log

# GPU 使用
nvidia-smi

# epoch 結果（含 entropy_mean）
ls -lt logs/exp7_epo_vl7b_adversarial_seed42/epochs/ 2>/dev/null | head -5

# 抓最新 epoch 的 entropy（**v7 關鍵指標**）
grep -E "red_policy_entropy_mean|red_lora_training_loss|epo_warning" \
    logs/exp7_epo/seed42_*.log | tail -20
```

關鍵監控點：

1. **Cold-start LoRA finetune (epoch 0)**：應 ~10-15 分鐘完成（350 條 SFT，
   與 v5/v6e 同）。注意 cold-start 強制 coef=0，**不會** log entropy_mean
   （JSON 中為 null/None）— 這是預期行為，不是 bug。

2. **Epoch 1-5 (L1, EPO warmup)**：
   - `red_policy_entropy_mean` 第一次出現（cold-start 完成後第一輪 LoRA
     finetune 才會 log）
   - 數值應接近 base model 的初始 entropy（典型 1.5-3.0 nats/token）
   - 如果第一個 entropy_mean > 0.9·log(V) ≈ 10.7（vocab≈151936），
     **subprocess 會自動 set epo_warning 欄位**、parent log warning 但
     繼續跑。**請記下這個 warning，server prompt 完成回報時要列出**

3. **Epoch 5-15 (L1→L2 過渡)**：
   - 如果 `red_policy_entropy_mean` 開始下降 → β=0.05 不夠強，記錄
     per-epoch 數值但繼續跑（這是 v7b 要重試 0.1 的訊號）
   - 如果 `red_lora_training_loss` 比 v6e 高 > 20% → entropy bonus 干擾
     SFT 收斂，記錄並回報（過強 failure mode）
   - cherry_picking 應出現（v6e 是 50% 成功率但只用 2.4%）

4. **L1→L2 advance**：v6e 在 epoch ~19 advance，v7 預期類似（threshold
   0.07 同 v6e）。若 entropy bonus 干擾 advance（卡 L1 超過 epoch 25），
   記錄但繼續跑。

5. **L2 epoch 20-29（v7 的關鍵測試窗）**：
   - **看 combo_top1_share**：
     * < 0.40 → v7 大成功，EPO 真的破 attractor
     * 0.40-0.50 → 中等成功，EPO 鬆動 attractor 但未完全打破
     * 0.50-0.55 → 跟 v6e 同等級，β 太弱（v7b 試 0.1）
     * \> 0.55 → 完全失敗，連 entropy regularization 都打不破
   - **看 red_policy_entropy_mean 趨勢**：
     * 維持平穩或上升 → EPO 起作用、attractor 應該被打破
     * 仍持續下降到 < 0.7×初始值 → β 不夠強
   - **看 misleader type 分佈**：v6e 只有 2 種 type 各 > 5%，v7 目標 ≥ 3 種

6. **avg_severity 監控**：
   - 維持在 0.4-0.6 區間 → 健康
   - 掉到 < 0.3 → entropy bonus 把 Red 推向隨機 → reward 暴跌、訓練崩潰
     （這是已預料的 failure mode，不算 bug，但要寫進論文）

### Step H: 完成後回報

訓練結束（30 epochs 完成 或 patience early-stop），請報告以下完整數據：

#### A. 訓練摘要
- 實際時長（hours）
- 完成的 epochs 數 / 是否 early-stop
- Final Blue Accuracy / Max Blue Accuracy / Min Blue Accuracy
- Final Red WR / Max Red WR / mean Red WR
- Final Curriculum Level + 各 level 的 epoch 範圍
- LoRA finetune 次數（Blue/Red 各幾次、有無 rollback）
- 任何 traceback / OOM / 異常事件
- **任何 epo_warning 出現的 epoch + entropy 數值**（v7 獨有）

#### B. Acceptance criteria 評估
依照前面列的 v7 acceptance criteria 逐項打勾或叉，**並列出實際數值**：
- [ ] L2 combo_top1_share < 0.45 (實際: ___, v6e baseline: 0.566)
- [ ] red_policy_entropy_mean 沒跌破初始值 70% (epoch 1: ___, final: ___)
- [ ] 至少 3 種 misleader type 各 > 5% (實際: ___, v6e: 2 種)
- [ ] Red WR mean > 0.10 (實際: ___, v6e: 0.08)
- [ ] LoRA training_loss 沒漲超過 v6e 20% (實際 mean: ___, v6e mean: ___)
- [ ] L2 combo entropy > 3.5 (實際: ___)
- [ ] avg_severity > 0.4 (實際: ___)

#### C. L2 詳細分佈（最重要）
從 epochs 20-29 的 attack-only episodes 抓：
- L2 combo top-5（含 share %，**vs v6e top-5 對照**）
- L2 misleader type 分佈 top-10（**vs v6e 對照**）
- L2 平均 reward 分解（validity / learnability / severity / diversity /
  empirical_success / **EPO bonus contribution**）

#### D. R_empirical_success 動態（沿用 v6e 監控）
- 各 epoch 的 red_reward_empirical_success 平均值（30 個數字）
- 從哪個 epoch 開始分化
- 哪些 combo 的 empirical_success 最高 / 最低
- attractor combo 的 empirical_success 在訓練後期是多少

#### E. 檔案保存清單
確認以下檔案存在且可讀：
- experiments/results/exp7_epo_vl7b_adversarial_seed42_*.json
- logs/exp7_epo_vl7b_adversarial_seed42/{epochs,episodes,charts}/
- outputs/exp7_epo_vl7b_adversarial/{red,blue}-agent-evolved_lora_checkpoints_seed42/

#### F. Entropy 動態（v7 獨有，最關鍵）
**這是 v7 的核心 signal，請務必完整列出：**
- 各 epoch 的 `red_policy_entropy_mean`（30 個數字，cold-start epoch 為
  null/None）
- 趨勢分析：是維持平穩、緩慢下降、急速塌陷、還是上升？
- Entropy 跟 combo_top1_share 的相關性（高 entropy epoch 是不是 top-1
  share 較低？）
- 任何 epo_warning 出現的 epoch 與當下 entropy / 建議的下次 coef

#### G. EPO vs v6e 對照（v7 獨有，paper §5 直接用）
三組對比表（精確到小數第 3 位）：

```
                              v6e seed 42       v7 seed 42
L2 combo_top1_share           0.566             ___
L2 type_entropy               ___ (取 v6e 數據)  ___
L2 combo_entropy              ___ (取 v6e 數據)  ___
attractor combo share         ___ (~0.566)      ___
cherry+outlier share          ~0.025 (2.5%)     ___
red_policy_entropy mean       n/a (沒 log)       ___ (30-epoch mean)
red_lora_training_loss mean   ___               ___
Red WR mean                   0.08              ___
LoRA finetune rollback count  ___               ___
```

### Step I: 把結果同步回 mac
```bash
# 只 commit results JSON（logs 和 checkpoints 因 gitignored）
git add experiments/results/exp7_epo_*.json
git commit -m "data: exp7 EPO seed 42 results

EPO entropy regularization (β=0.05) result vs v6e baseline.
L2 combo_top1_share: <填實際值>%  (v6e: 56.6%)
red_policy_entropy_mean (final): <填實際值>  (v6e: n/a)
Top-1 combo: <填實際 combo>  (v6e: baseline+color+truncated)
Misleader types > 5%: <填數量>  (v6e: 2)

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>"
git push origin feature/vl7b-adversarial
```

## 結果判讀指南（給使用者參考，server 不需自己判斷）

| L2 top-1 share | entropy 趨勢 | 結論 | 後續動作 |
|---|---|---|---|
| < 0.40 | 維持/上升 | **大成功** — EPO 真的破 attractor | 跑 seed 123 confirm，寫論文 §5 為主要 positive contribution |
| 0.40-0.50 | 維持/緩降 | **中等改善** — EPO 鬆動 attractor 但未完全打破 | 跑 seed 123 confirm，論文寫成 partial finding + future work 試 0.1 |
| 0.50-0.55 | 緩降/急降 | **微改善** — v6e 同等級 | 跑 v7b (β=0.1) 試更強 entropy；entropy 數據仍可寫進論文 |
| > 0.55 | 急降到 <70% | **完全失敗** — mode collapse 比預期更深 | 論文最強 negative result：連 entropy regularization 都打不破 attractor |
| n/a | 訓練崩（loss 暴漲、severity <0.3） | **EPO 過強** — β=0.05 太強 | 跑 v7b (β=0.005) 試極弱；論文 methodological finding (coef tuning 重要) |

不論成敗，請完整保留：
- experiments/results/*.json
- logs/exp7_epo_vl7b_adversarial_seed42/{epochs,episodes}/
- outputs/exp7_epo_vl7b_adversarial/*_lora_checkpoints_seed42/

跑完之後 mac claude-code 會 pull 結果做完整分析、整合到論文 §5。
```

---

## Acceptance summary（給使用者快速參考）

跟 v6e 的 setup 差異**僅在 Red LoRA SFT compute_loss 加 entropy bonus**。
風險中等：β=0.05 是保守起點，但 SFT-vs-PPO adaptation 是 novel
（dev log §C 已記錄為 paper contribution），實作有 backwards compat
guarantee（coef=0 完全 short-circuit、98 個 test 全綠）。

預期效果機率分配（master prompt §8）：
- **大成功（top-1 < 0.40）**：25%
- **中等改善（top-1 0.40-0.50）**：30%
- **微改善（top-1 0.50-0.55）**：25%
- **EPO 過強（訓練崩）**：15%
- **完全失敗（top-1 > 0.55）**：5%

不論落在哪個情境，**論文 narrative 都正向**：
- 大成功 → §5 主要 positive contribution（EPO 破 attractor）
- 中/微改善 → §5 partial finding + §7 future work（試 β=0.1）
- EPO 過強 → §5 methodological finding（coef tuning 重要）
- 完全失敗 → §5 strongest negative result（mode collapse 比預期更深）

## Baseline 對照組（後續決定）

`experiments/configs/exp7_baseline_vl7b_adversarial.yaml` (β=0.0) 是
ablation control，**先做主實驗（exp7_epo β=0.05）一次完整 30 epoch
run**，主實驗結果出來後再決定要不要跑 baseline 確認 backwards compat。
理論上 baseline 應與 v6e 結果完全一致（coef=0 short-circuit），跑它
主要是為了論文 ablation table 的「v6e code path」vs「v7 code path with
β=0」的可重現性證明。
