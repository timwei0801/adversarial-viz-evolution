# Phase 2 Agent Team Execution Prompt

**Target audience**: Another Claude Code instance acting as orchestrator for an agent team.
**Date**: 2026-05-01
**Estimated total work**: ~2-3 days of agent execution time
**Working directory**: `/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/`

---

## ⚡ Copy-paste prompt (give this to the other Claude Code)

```
你是這個碩士論文專案的 Phase 2 開發協調者。你需要指揮 agent team 完成
Phase 2 (對抗式自進化視覺化系統的第二階段) 的開發工作。

## 專案概述

這是「對抗式自進化視覺化系統」碩士論文專案。
- Phase 1：Red Agent vs Blue Agent 對抗訓練（已完成 8 次跑、產出 Blue Agent LoRA）
- Phase 2：以 Phase 1 訓練的 Blue 作為 Critic，引導 Generator 產生高品質視覺化（這是你的工作）

詳細策略 + 架構決策請先讀：
1. docs/thesis/phase2_strategy.md         （策略總覽，必讀）
2. docs/decisions/2026-05-01-phase2-architecture.md  （技術決策，必讀）
3. docs/thesis/論文待修清單.md              （論文待修事項）

## 環境

- 開發環境：Mac（你目前所在）
- Python：/Users/weiqihong/miniconda3/envs/adviz/bin/python
- Git branch: feature/vl7b-adversarial
- Git 權限：全權 (commit + push 到 origin)
- 訓練環境：Server（這次不執行訓練，只開發 + push）

## 任務範圍

實作 Phase 2 完整系統，包含 α (no-training) 和 γ (with LoRA training) 兩個變體。

### 必交付物

#### A. 共用基礎模組 (src/training/)
1. `phase2_pipeline.py` — Generator + Critic + RewardCalculator 的 pipeline 抽象
   - 載入 Phase 1 trained Blue checkpoint
   - 整合 src/training/reward.py 的 6 維度 RewardCalculator
   - 處理 Generator 與 Critic 的互動（含 critic.evaluate 呼叫）
   - 輸出標準化的 evaluation result

2. `phase2_episode_collector.py` — 收集 (dataset, chart, score, critique) episodes
   - α 用簡化版（只記錄 final result）
   - γ 用完整版（記錄所有 candidates + 選中的 + reward）
   - JSONL 輸出格式

#### B. Phase 2-α 實作
3. `experiments/phase2_alpha.py` — α 主腳本
   - 載入測試資料集
   - 對每個 dataset：跑 generator.generate() with critic vs without critic
   - 產出每個 dataset 的兩組 6 維度評分
   - 統計分析 (mean, std, paired t-test)
   - 支援 --smoke-test mode（只跑 5 個 dataset 用 mock Blue）

4. `experiments/configs/phase2_alpha_v4critic.yaml` — α 配置 (用 v4 Blue checkpoint)
5. `experiments/configs/phase2_alpha_v5critic.yaml` — α 配置 (用 v5 Blue checkpoint, 等 v5 完成後用)

#### C. Phase 2-γ 實作
6. `src/training/phase2_gamma_trainer.py` — γ 訓練器
   - SFT (best-of-N) 範式：每個 dataset 產 N 個候選 → critic 排序 → SFT on best
   - LoRA finetune Generator (用 Unsloth + TRL，與 Phase 1 一致)
   - 每 K epoch 評估一次（用 α 的同套 dataset + critic）
   - 支援 checkpoint resume

7. `experiments/phase2_gamma.py` — γ 主腳本
   - 含完整訓練 loop
   - 整合 wandb logging
   - 支援 --smoke-test mode（1 epoch, 5 dataset, N=2）

8. `experiments/configs/phase2_gamma_v5critic.yaml` — γ 配置

#### D. 測試資料集
9. `data/phase2_test_datasets.jsonl` — 50-100 個測試資料集
   - 來源優先順序：(1) ChartQA test split (如果 server 上有) (2) 手動構造
   - 格式：{"id", "domain", "data", "requirement", "metadata"}
   - 多元 domain：business, finance, science, demographics, tech

#### E. 文件
10. `docs/handoff/2026-05-XX-phase2-server-execution-prompt.md`
    格式參考 docs/handoff/2026-05-01-server-rerun-v5-prompt.md
    包含：α 跑、γ 跑、結果回收 push 步驟

11. `docs/decisions/2026-05-XX-phase2-implementation.md`
    記錄實作過程中的關鍵技術決策

#### F. 測試
12. `tests/training/test_phase2_pipeline.py`
13. `tests/training/test_phase2_alpha.py`
14. `tests/training/test_phase2_gamma.py`
    要求 ≥80% coverage on new code

## Agent Team 組成建議

你可以使用任何 agent type，但**必須**包含 QA 工程師做隔離檢查。建議組合：

1. **tech-lead** — 設計階段
   - 詳讀策略 + ADR 文件
   - 規劃 module 分工
   - 確認 API 設計與既有 src/agents/generator/agent.py 兼容

2. **backend-engineer** (1-2 個並行)
   - 實作 phase2_pipeline.py + alpha
   - 實作 gamma_trainer
   - 實作測試資料集生成器

3. **qa-code-reviewer** (必須)
   - 在 backend 完成後進行隔離檢查
   - 確認驗收標準達成
   - 跑 smoke test，確認無 import error / runtime error
   - 提出 bug 或設計改善建議

4. **(optional) research-analyst**
   - 如果碰到 6 維度 reward 計算的學術問題
   - 如果需要 best-of-N SFT 範式的最新文獻

## 重要技術約束

### 必須遵守
1. **不可修改 Phase 1 既有 code**（src/agents/red_agent/, src/agents/blue_agent/, 
   src/training/{trainer, red_episode_collector, lora_finetuner}.py 等）
   - 只能讀、不能改
   - Phase 2 是 add-on，不是重構

2. **必須使用既有 src/agents/generator/agent.py**
   - 不要寫新的 Generator
   - 可以加 hook（例如 LoRA support），但要 backwards-compatible

3. **必須使用既有 src/training/reward.py 的 RewardCalculator**
   - 不要重寫 6 維度 reward
   - Blue 的 critique 接口已經整合在裡面

4. **Mock 設計**
   - smoke test 必須能在沒有 GPU、沒有 vLLM、沒有 LoRA checkpoint 的情況下跑
   - 用 unittest.mock 模擬 Blue evaluate / Generator generate

### 應該遵守
5. **Code style**：遵循專案既有風格 (Black, type hints, dataclass, loguru)
6. **Logging**：用 loguru，不要用 print
7. **Error handling**：失敗 graceful，不要靜默吞掉
8. **Config-driven**：不 hardcode 路徑、模型 ID、超參數

## 執行流程

### Step 1: Tech Lead 規劃 (1 hour)
- 讀策略 + ADR 文件
- 產出 docs/decisions/2026-05-XX-phase2-implementation.md
- 確認 module 分工
- 寫一份開發任務清單給 backend engineers

### Step 2: Backend 平行開發 (4-6 hours)
- 實作所有 .py 檔案
- 寫 yaml configs
- 寫 unit tests
- 每個 module 完成 + tests pass 後 commit

### Step 3: QA 隔離檢查 (1-2 hours)
- 開新 sub-agent (qa-code-reviewer)
- 執行所有驗收標準（見 ADR §決策 9）
- 出測試報告 → docs/test-reports/phase2-implementation-qa.md
- 如有 bug → 退回 backend 修

### Step 4: 整合測試 (1 hour)
- 跑 phase2_alpha.py --smoke-test 用 mock Blue
- 跑 phase2_gamma.py --smoke-test 用 mock Blue
- 確認無 error

### Step 5: 寫 server execution prompt (30 min)
- 仿照 docs/handoff/2026-05-01-server-rerun-v5-prompt.md 格式
- 提供完整 server 執行指令

### Step 6: Git commit + push (10 min)
- Commit message 格式: "feat: phase2 alpha+gamma implementation"
- Push 到 origin/feature/vl7b-adversarial

## 驗收標準

### α 驗收
- [ ] `python experiments/phase2_alpha.py --smoke-test` 用 mock Blue 跑 5 dataset 不出錯
- [ ] 6 維度 reward 數值都在 [0, 1] 範圍
- [ ] 「有 critic」vs「無 critic」分數有差異（不論方向）
- [ ] 輸出 JSON 結構完整（per-dataset scores + summary stats）

### γ 驗收
- [ ] `python experiments/phase2_gamma.py --smoke-test` 跑 1 epoch 不出錯
- [ ] LoRA adapter 能成功 finetune + reload (用 mock 或 tiny model)
- [ ] Reward signal 能進入 SFT 訓練資料
- [ ] Episode JSON 完整

### 整體驗收
- [ ] 所有新 module 有 unit test (≥80% coverage on new code)
- [ ] `pytest tests/training/test_phase2_*.py` 全 pass
- [ ] Git commit history 清楚
- [ ] Server execution prompt 完整可用

## 不在範圍內的事

❌ **不要實際跑訓練**（沒有 GPU 的環境）
❌ **不要修改 Phase 1 既有 code**
❌ **不要重寫既有 Generator / Blue Agent / RewardCalculator**
❌ **不要碰論文 docx 檔**
❌ **不要動 .env 或 secret**

## 完成後回報

完成所有工作後，產出一份簡短摘要回報給使用者：
- 完成的 modules 清單
- pytest 結果
- smoke test 結果
- git commit hash
- 給使用者的下一步指示（什麼時候可以到 server 跑訓練）

## 開始

請先讀以下文件，然後制定執行計畫：
1. /Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/docs/thesis/phase2_strategy.md
2. /Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/docs/decisions/2026-05-01-phase2-architecture.md
3. /Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/src/agents/generator/agent.py
4. /Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/src/training/reward.py

讀完後用 TodoWrite 建立工作清單，spawn 適當的 sub-agents 開始執行。
```

---

## 給使用者的補充說明

### 為什麼這份 prompt 是這樣設計的

1. **有「不可修改」的紅線**：避免另一個 Claude Code 為了「重構」而動到 Phase 1 已工作的 code
2. **必須先讀策略文件**：避免它自己重新發明 α/γ 設計
3. **強制 QA**：避免「看起來寫完了但實際跑不起來」
4. **Smoke test 要求**：避免要等到 server 才發現 bug
5. **不訓練、只開發 + push**：符合你的 mac 開發定位

### 你貼這份 prompt 後要做的事

1. 在新的 Claude Code session 貼整段 ⚡ 區塊內的 prompt
2. 看它規劃 → 你 review 一下
3. 看它執行 → 中間有問題隨時打斷
4. 完成後 → 你 git pull + 看 commit 內容
5. 如果 OK → server 端拉新 code 跑訓練

### 如果它做出來不對怎麼辦

- 它違反「不修改 Phase 1 code」 → 你叫它 revert
- QA 沒做或做不徹底 → 你叫它再開一個 qa-code-reviewer agent
- 它寫太複雜 → 你叫它重新讀 ADR 簡化

### 預期完成時間

- Mac 開發：2-3 天 wall-clock（agent 跑時間）
- 你監督時間：~1-2 小時（review + 確認）

完成後，等 v5 跑完 → 拉新 code → server 跑 Phase 2-α (5/3-5/4) → α 結果分析 (5/5-5/8) → γ 訓練 (5/10-5/20)
