# EPO 實作 Master Prompt — 給另一個 Claude Code 用

**Date**: 2026-05-03
**Author**: Mac 端 Claude (Opus 4.7) handoff to 另一個 Claude Code instance
**Branch**: feature/vl7b-adversarial
**Target**: 實作 Entropy-regularized Policy Optimization (EPO) 到 Red LoRA 訓練 loop，跑 v7 seed 42 驗證能否打破 attractor

---

## 把整段以下貼給另一個 Claude Code

```
你是運行在 Mac 的 Claude Code，代我（使用者）指揮 agent team 開發 EPO
（Entropy-regularized Policy Optimization）。這是論文研究專案的 Phase 1
最後一次優化嘗試。所有歷史脈絡、學術文獻、設計決定都已準備好，請按本
prompt 執行。

═══════════════════════════════════════════════════════════════════
0. 整體任務
═══════════════════════════════════════════════════════════════════

實作 EPO loss term（entropy regularization）到 Red Agent 的 LoRA 訓練流程，
跑 exp7_epo seed 42 一次完整訓練（~17-22 hours GPU），驗證能否打破過去
9-10 次跑都觀察到的 attractor combo（color_manipulation + truncated_axis）。

完成標準：
1. EPO loss term 正確整合進 Red LoRA finetune subprocess
2. 既有 53 個 reward 測試 + 既有訓練 pipeline 不受影響（weight=0 時行為不變）
3. 新增單元測試覆蓋 entropy 計算、loss 加權、邊界條件
4. v7 yaml config 完成（entropy_coef 預設 0.01）
5. Server 跑完 seed 42 後回報結果（mac 端分析）

═══════════════════════════════════════════════════════════════════
1. 必讀的歷史脈絡
═══════════════════════════════════════════════════════════════════

請先讀以下檔案（按順序）：

  1. CLAUDE.md（專案指南、Python 路徑、Conda 環境）
  2. docs/analysis/2026-05-03-phase1-final-diagnosis-and-paper-narrative.md
     （Phase 1 完整診斷、為什麼選 EPO、論文敘事）
  3. docs/analysis/2026-05-02-phase1-optimization-options.md
     （v5 結果後的優化方向分析，為什麼之前的 reward shaping 都失敗）
  4. experiments/configs/exp6sysopt_v6e_vl7b_adversarial.yaml
     （v6e 完整 config，v7 yaml 將以此為基礎修改）
  5. src/training/trainer.py 的 _calculate_red_freeform_reward
     （現有 6 維 reward，v6e 加的 R_empirical_success）
  6. src/training/lora_subprocess_worker.py
     （Red LoRA finetune subprocess，EPO loss 要加在這裡）

讀完應該能回答以下問題（不需要回答給我，自己心裡確認）：
  - Attractor 是什麼？（color_manipulation + truncated_axis）
  - 為什麼前 6 種干預失敗？（policy entropy collapse, not reward issues）
  - EPO 的機制是什麼？（loss 加 -β × H(π_θ) 鼓勵 policy entropy 不要塌）
  - v6e 的 per-combo table（attractor 6% vs cherry 50%）怎麼解讀？
  - 為什麼 reward signal 改不了 low-entropy policy？

═══════════════════════════════════════════════════════════════════
2. EPO 的學術依據
═══════════════════════════════════════════════════════════════════

主要援引：EPO (arXiv:2509.22576, 2025-09 → 2026-02 update)
標題：Entropy-regularized Policy Optimization for LLM Agents Reinforcement Learning

核心發現：
  「exploration-exploitation cascade failure」—— 稀疏 reward 環境下，
   agent 在訓練早期 commit 到單一策略，policy entropy 急速下降。低 entropy
   之後，無論 reward 訊號怎麼改，policy 都無法重新探索。

EPO 解法：在 RL loss 加 entropy bonus 強制 policy 保持高 entropy：

  loss = -E[reward(τ)] + λ × KL(π_θ || π_ref) - β × H(π_θ)
                                                  ↑
                                                  entropy bonus
                                                  鼓勵 token-level entropy

注意：我們的訓練是 SFT-based LoRA finetune（不是 PPO），所以 EPO 移植
要做適配 — 詳見規格 §4。

輔助參考（不是主要援引，但可看）：
  - DyJR (arXiv:2603.16157)：dynamic Jensen-Shannon replay
  - LaDi-RL (arXiv:2602.01705)：latent space exploration
  - QDRT (arXiv:2506.07121)：Quality-Diversity red-teaming

═══════════════════════════════════════════════════════════════════
3. Agent Team 分工
═══════════════════════════════════════════════════════════════════

按以下順序派 agents（串行，後者依賴前者輸出）：

3.1 Plan agent（先派、必派）
    任務：閱讀歷史脈絡 + 規格 §4，產出 EPO 整合計畫
    輸入：本 prompt + 上面 §1 列的所有檔案
    輸出：
      - 詳細的 implementation plan（要動哪些檔案、哪些函式）
      - 風險識別（特別是 SFT-LoRA 跟 RL-PPO 的差異）
      - 對既有測試的影響評估
    停下來等使用者審查 plan，**不要直接動程式碼**

3.2 Backend-engineer agent（plan 通過後派）
    任務：依 plan 實作 EPO loss term
    分支：feature/vl7b-adversarial（不要切其他分支）
    詳細規格：見 §4
    輸出：
      - 程式碼修改 diff
      - 單元測試
      - dev log
    停下來等審查，**不要 commit**

3.3 QA-code-reviewer agent（backend 完成後派）
    任務：審查 backwards compatibility + EPO 數學正確性
    詳細規格：見 §5
    輸出：
      - QA report（APPROVED / APPROVED_WITH_NITS / CHANGES_REQUESTED）
      - 對發現的 nits 提出具體修正建議
    停下來等審查

3.4 主 agent（你）整合 + commit + push（QA 通過後）
    這部分你自己做，不派 agent

3.5 Server execution prompt（commit 後派）
    任務：寫 server 端執行 prompt（類似 docs/handoff/ 既有格式）
    詳細規格：見 §6

═══════════════════════════════════════════════════════════════════
4. Backend Engineer 規格（核心）
═══════════════════════════════════════════════════════════════════

4.1 EPO loss term 加在哪裡

我們的 Red LoRA finetune 用 SFT loss（不是 PPO）。這跟 EPO 原論文的
PPO setup 不同。實作要做以下適配：

  原論文 (PPO)：在 RL loss 加 -β × H(π_θ)，每個 token 算 entropy
  我們的版本 (SFT-LoRA)：在 SFTTrainer 的 compute_loss 加 entropy term

具體位置：src/training/lora_subprocess_worker.py
  找到 SFTTrainer 的訓練 loop（搜 "SFTTrainer" 或 "compute_loss"）
  在 loss 計算之後加：

    # EPO entropy regularization (token-level)
    if config.epo_entropy_coef > 0:
        # logits: [batch, seq_len, vocab_size]
        # 計算每個 token 的 entropy: H = -Σ p_i log p_i
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        token_entropy = -(probs * log_probs).sum(dim=-1)  # [batch, seq_len]
        
        # 只在 attention mask = 1 的位置算（忽略 padding）
        valid_entropy = (token_entropy * attention_mask).sum() / attention_mask.sum()
        
        # 加進 loss（負號因為要 maximize entropy）
        loss = loss - config.epo_entropy_coef * valid_entropy

4.2 Config 欄位

在 src/training/trainer.py 的 TrainerConfig 加：

  # exp7 EPO: entropy regularization for Red LoRA finetune.
  # Targets policy entropy collapse (mode collapse on attractor combo).
  # Reference: EPO arXiv:2509.22576
  # Default 0.0 keeps backwards compatibility with v6e and prior runs.
  epo_entropy_coef: float = 0.0
  epo_apply_to: str = "red"  # "red" | "blue" | "both"
  epo_min_entropy_threshold: float = 0.0  # 0 = always apply

也要在 lora_subprocess_worker 的 config 傳遞鏈裡加（subprocess 經由 yaml/json
傳 config，需要把 epo_entropy_coef 加進序列化路徑）。

4.3 Entropy 監控（重要）

訓練時每個 epoch 記錄 mean policy entropy 到 epoch_results：

  - 如果 entropy 一直高 → EPO 起作用了
  - 如果 entropy 仍然下降 → coef 太小、要調

加到：
  src/training/trainer.py 的 epoch_results dict
  欄位名：red_policy_entropy_mean
  wandb log: phase1/red_policy_entropy_mean

實作：在 LoRA finetune 結束後，從 subprocess 回傳的 stats 抓 entropy。
這個需要 lora_subprocess_worker 多 log 一個 metric 到 stdout 給 parent
process 解析（看現有 stats 怎麼回傳，例如 training_loss 是怎麼回傳的）。

4.4 Backwards compatibility（極重要）

  - epo_entropy_coef = 0 時，整段邏輯 short-circuit，**不能影響既有訓練**
  - 既有 53 個 reward 測試必須全綠（test_red_reward_v2、
    test_combo_penalty_reward、test_learnability_reward、
    test_red_empirical_success）
  - v6e yaml 不變、v6e 訓練流程不變
  - 既有 v6e/v5/v4 LoRA checkpoints 不受影響

4.5 不要做的事

  - 不要動 reward function（reward 系統不是這次的問題）
  - 不要把 EPO 加到 Blue LoRA（Blue 沒有 mode collapse 問題，加了只會干擾 Blue 偵測）
  - 不要重寫 SFTTrainer（太大、超出範圍）
  - 不要 commit、不要切分支
  - 不要把 entropy_coef 預設值設成 > 0（必須 backwards compat）

4.6 單元測試

寫 tests/training/test_epo_entropy.py：

  1. test_disabled_by_default：epo_entropy_coef=0 時不加任何 entropy term
  2. test_entropy_calculation_correct：手算 entropy vs implementation 對拍
  3. test_uniform_distribution_max_entropy：均勻分佈的 entropy = log(vocab_size)
  4. test_one_hot_zero_entropy：one-hot 分佈的 entropy = 0
  5. test_attention_mask_excludes_padding：padding 位置不算進 entropy
  6. test_loss_decreases_with_higher_coef：coef 越大、entropy 越被推高（mock training step）
  7. test_config_serialization_roundtrip：epo_entropy_coef 經 yaml 載入後值正確
  8. test_subprocess_config_passes_epo_coef：subprocess worker 收到正確的 coef 值

4.7 Coef 預設值（v7 yaml 用）

  epo_entropy_coef: 0.01

理由：
  - EPO 論文（PPO setup）建議 0.01-0.1
  - 我們 SFT-LoRA setup gradient scale 不同，先從保守的 0.01 開始
  - 如果 0.01 entropy 沒拉起來，下次調 0.05
  - 不要直接設 0.1（太強會讓 LoRA 訓練不收斂）

4.8 交付清單

  1. src/training/trainer.py 的 TrainerConfig 修改
  2. src/training/lora_subprocess_worker.py 的 EPO loss 整合
  3. 任何 subprocess config 傳遞鏈的修改
  4. tests/training/test_epo_entropy.py 新檔案
  5. experiments/configs/exp7_epo_vl7b_adversarial.yaml 新 yaml（基於 v6e）
  6. docs/dev_log/2026-05-03-epo-implementation.md 開發日誌

═══════════════════════════════════════════════════════════════════
5. QA Code Reviewer 規格
═══════════════════════════════════════════════════════════════════

5.1 P0：Backwards compatibility

  跑：
    /Users/weiqihong/miniconda3/envs/adviz/bin/pytest \
      tests/training/test_red_reward_v2.py \
      tests/training/test_combo_penalty_reward.py \
      tests/training/test_learnability_reward.py \
      tests/training/test_red_empirical_success.py \
      tests/training/test_epo_entropy.py \
      -v
  
  預期：83 + 8 = 91 passed, 0 failed
  
  另外驗證：
    - v6e yaml 載入時 epo_entropy_coef 預設為 0.0
    - epo_entropy_coef=0 時 lora_subprocess_worker 不執行 entropy 計算
    - 用 grep 確認 entropy 計算被 if 條件 short-circuit

5.2 P1：EPO 數學正確性

  - 對拍實作的 entropy 公式 vs scipy.stats.entropy 或手算
  - 驗證 attention mask 確實排除 padding 位置
  - 驗證 loss 符號正確（entropy term 是 -β × H, 不是 +β × H）
  - 驗證 gradient 方向：高 entropy 時 loss 較低（gradient 把 policy 推向更高 entropy）

5.3 P2：Subprocess 整合

  - epo_entropy_coef 從 yaml → TrainerConfig → subprocess yaml/json → subprocess worker 全鏈通暢
  - 用 mock subprocess 驗證 worker 收到正確的 coef 值
  - 驗證 worker 回傳的 stats 包含 entropy_mean

5.4 P3：Code quality

  /Users/weiqihong/miniconda3/envs/adviz/bin/python -m flake8 \
    src/training/lora_subprocess_worker.py \
    src/training/trainer.py \
    tests/training/test_epo_entropy.py \
    --max-line-length=100 --select=F,E9
  
  預期：0 critical errors

5.5 QA 報告位置
  docs/qa/2026-05-03-epo-review.md

═══════════════════════════════════════════════════════════════════
6. Server Execution Prompt 規格
═══════════════════════════════════════════════════════════════════

6.1 寫進 docs/handoff/2026-05-03-server-rerun-v7-epo-prompt.md

格式仿照既有 docs/handoff/2026-05-02-server-rerun-v6e-prompt.md，但要包含：

  Step A: git pull + 確認 4 個 commit hash
  Step B: 跑 91 個測試（83 既有 + 8 新增 EPO）必過
  Step C: Config-only 驗證（不要用 --dry-run，記取 v6e 教訓）
    驗證 epo_entropy_coef = 0.01 從 yaml 正確載入
  Step D: 啟動全量訓練（17-22h）
  Step E: 監控（多盯 entropy 數值！這是 EPO 的關鍵 signal）

6.2 監控重點（v7 獨有）

  Epoch 0-5（warmup）：entropy 應接近初始值（base model 的 entropy）
  Epoch 5-15：如果 entropy 開始下降 = EPO coef 不夠強，記錄但繼續跑
  Epoch 15-30：如果 entropy 維持平穩 = EPO 起作用、attractor 應該被打破

  關鍵指標：
    - red_policy_entropy_mean per epoch（30 個數字）
    - L2 combo_top1_share（vs v6e 0.566 baseline）
    - L2 misleader type 分佈（vs v6e）

6.3 v7 acceptance criteria

  Primary（任 2/3 = 成功）：
    - L2 combo_top1_share < 0.45（vs v6e 0.566）
    - red_policy_entropy_mean 沒有跌破初始值的 70%
    - 至少 3 種 misleader type 各佔 > 5%（v6e 只有 2 種）
  
  Secondary：
    - Red WR mean > 0.10
    - LoRA 訓練 loss 仍正常收斂（entropy bonus 沒搞壞訓練）

  失敗模式（記錄但不停跑）：
    - Entropy 拉太高 → policy 變隨機 → reward 暴跌、訓練崩潰
    - Entropy 維持但 attractor 不變 → 0.01 coef 不夠、需要 v7b 試 0.05
    - Curriculum 卡 L1 → entropy bonus 干擾 advance、需要降 advance threshold

6.4 完成回報模板

仿照 v6e prompt 的 Step 8，但多兩區：
  - F. Entropy 動態（30 個 per-epoch 數字 + 趨勢分析）
  - G. EPO vs v6e 對照（top-1 share、type entropy、combo entropy 三組對比）

═══════════════════════════════════════════════════════════════════
7. 重要的 process discipline
═══════════════════════════════════════════════════════════════════

  - 每個 agent 完成後**停下來等使用者審查**，不要自動推進
  - 發現 bug **殺進程後停下、貼 log、等指示**，不要自動修
  - 不要用 --dry-run（v6e 教訓：跑真的 25 epochs LoRA + vLLM）
  - 不要 force push、不要 amend、不要 squash
  - 預算 guardrails：
    * GPU 1 次跑 17-22h 是預期的（不算意外）
    * EPO API 沒有外部費用（純 GPU 訓練）
    * 不需要 Claude API key

═══════════════════════════════════════════════════════════════════
8. 預期結果情境分配（給期望管理用）
═══════════════════════════════════════════════════════════════════

| 情境 | 機率 | top-1 share | 論文價值 |
|---|---|---|---|
| 大成功 | 25% | < 0.40 | EPO 真的破 attractor，論文有 positive contribution |
| 中等改善 | 30% | 0.40-0.50 | 部分有效，論文寫成「EPO 鬆動 attractor 但未完全打破」 |
| 微改善 | 25% | 0.50-0.55 | 跟 v6e 同等級，但 entropy 數據仍可寫進論文 |
| EPO 過強 | 15% | n/a | 訓練崩、需要降 coef 重跑（v7b 用 0.005） |
| 完全失敗 | 5% | > 0.55 | 連 EPO 都打不破，論文最強 negative result |

不論落在哪個情境，**論文 narrative 都正向**：
  - 大成功 → §5 主要 positive finding
  - 中/微改善 → §5 partial finding + §7 future work（試 0.05/0.1）
  - EPO 過強 → §5 methodological finding（coef tuning 重要）
  - 完全失敗 → §5 strongest negative result（mode collapse 比預期更深）

═══════════════════════════════════════════════════════════════════
9. 時程預估（給使用者規劃用）
═══════════════════════════════════════════════════════════════════

  Day 1: Plan agent + 使用者審查
  Day 2-3: Backend agent 實作
  Day 3: QA agent 審查
  Day 3-4: 整合 + commit + push + server prompt
  Day 4-5: Server 跑訓練（17-22h）
  Day 5-6: 結果分析 + 整合到論文 §5

  總計：5-6 天（vs 預估的 5-7 天，符合）

═══════════════════════════════════════════════════════════════════
10. 開始執行
═══════════════════════════════════════════════════════════════════

第一步：派 Plan agent，輸入是本 prompt + §1 列的所有檔案。
等 Plan agent 出計畫後，停下來請使用者審查。
使用者批准後再派 Backend agent。

不要跳過 Plan agent 直接派 Backend。

開始吧。
```

---

## 附註（給 Mac 端使用者看的，不要貼給另一個 Claude Code）

這份 prompt 我設計成**可直接整段複製給另一個 Claude Code instance**。
它包含：
- 完整歷史脈絡（必讀檔案清單）
- EPO 學術依據
- 三個 agent 的分工 + 串行順序
- backend/QA/server 三個 agent 的詳細規格
- backwards compat 防護
- 期望管理（情境分配）
- process discipline（不要 --dry-run、不要自動 commit 等）

如果另一個 Claude Code 開了 plan 之後你覺得方向不對，可以直接讓它停下來、把 plan 帶回 Mac 這邊跟我討論，不需要繼續推進。

Server 跑完後，請把結果回 Mac 端讓我做完整 v6e vs v7-EPO 對照分析，整合進論文 §5。
