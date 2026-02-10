# 技術決策記錄：Phase 1 GPU 訓練執行與結果

## 基本資訊
- **Issue**: #14 [M3] Phase 1 實驗與調優 (Part B)
- **日期**: 2026-02-10
- **狀態**: 已完成

## 背景

Issue #14 Part A 建立了實驗基礎設施（configs, run_experiment.py, analyze_results.py）。
Part B 在 GPU 伺服器上執行實際訓練，使用 Ollama 本地 LLM 推理。

### 硬體環境
- GPU: NVIDIA RTX PRO 6000 Blackwell (98GB) + NVIDIA RTX A6000 (49GB)
- CUDA: 13.0
- LLM: Ollama (qwen2.5:14b + llava:13b)

## 執行結果

### Exp 1: Baseline
- **結果**: Early stop at epoch 31（共 32 epochs, index 0~31）, Blue Accuracy 0.94, Curriculum Level 5
- **耗時**: 2 小時 23 分
- **結論**: 框架可行，Blue Agent 能有效偵測所有 5 級誤導類型

### Exp 2: Curriculum Comparison
- **with_curriculum**: 0.960 accuracy, Level 5, 穩定
- **without_curriculum**: 0.880 accuracy, 波動大（最低 0.76）
- **結論**: Curriculum learning 有效提升訓練穩定性和最終準確率

### Exp 3: LLM Comparison
- **qwen2.5:14b** (14.8B): 1.000 accuracy, Level 4 — 最佳
- **mistral:7b** (7.2B): 0.950 accuracy, Level 3 — 表現良好
- **llama3.2:3b** (3.2B): 0.400 accuracy, Level 1 — 完全無法勝任
- **結論**: 模型參數量對偵測能力有顯著影響，7B 以上為最低門檻

### Exp 4: Hyperparameter Search

前 10 組合（`itertools.product` 順序，advance_patience=2, regress_patience=1 固定）：

| Trial | min_epochs | threshold | reward | Accuracy | Level |
|-------|-----------|-----------|--------|----------|-------|
| 0 | 3 | strict | balanced | 0.867 | 1 |
| 1 | 3 | strict | accuracy_focused | 0.967 | 4 |
| 2 | 3 | strict | quality_focused | **1.000** | **5** |
| 3 | 3 | moderate | balanced | 0.933 | 5 |
| 4 | 3 | moderate | accuracy_focused | 0.900 | 5 |
| 5 | 3 | moderate | quality_focused | 0.967 | 5 |
| 6 | 3 | lenient | balanced | 0.933 | 3 |
| 7 | 3 | lenient | accuracy_focused | 0.967 | 5 |
| 8 | 3 | lenient | quality_focused | **1.000** | **5** |
| 9 | 5 | strict | balanced | 0.933 | 2 |

- **最佳配置**: strict/lenient + quality_focused（trial 2, 8: 1.000 accuracy, Level 5）
- **關鍵發現**: quality_focused rewards 在所有 threshold 下都能推進到 Level 5
- **最弱配置**: strict + balanced 容易卡在 Level 1-2（trial 0: Level 1, trial 9: Level 2）
- **accuracy_focused 表現**: 中上，strict 下仍達 Level 4 (trial 1: 0.967)，非失敗配置
- **結論**: 獎勵權重的平衡性比晉級門檻更影響訓練效果；quality_focused 最穩健，balanced 在嚴格門檻下最弱

> 注意：前 10 組合中 advance_patience 和 regress_patience 未變化，
> 連續型參數（red_subtlety_bonus 等）在 grid 模式下使用 TrainerConfig 預設值。

## 決策與偏離

### 偏離 1: Exp 3 使用本地模型替代 API 模型

**原設計**: 比較 Ollama vs Anthropic Claude vs OpenAI GPT-4
**實際執行**: 比較 qwen2.5:14b vs llama3.2:3b vs mistral:7b（全部 Ollama）

**原因**: GPU 伺服器無 Anthropic/OpenAI API Key
**正當性**: 仍達到「比較不同 LLM 對偵測效果的影響」的研究目標，
且本地模型比較消除了網路延遲變因，結果更具控制性。
可在後續補充 API 模型對比實驗。

### 偏離 2: run_experiment.py 需要修改才能正常運作

**發現的問題**:
1. `run_experiment.py` 未將 OllamaClient 注入 Blue Agent，導致 LLM 不被呼叫
2. Exp 4 的 grid search 超參數無法套用到 nested CurriculumConfig/RewardConfig

**修復**:
1. 新增 `create_agents()` 方法，根據 YAML config 建立帶 LLM 的 agents
2. 在 `run_experiment()` 中新增 nested config override 邏輯

**影響**: 這些是 Part A 的遺漏，Part A 只用 mock agent 測試，
未能發現真實 LLM 整合時的問題。已在 Part B 中修復。

## 產出檔案

```
experiments/
├── results/                           # 16 個結果 JSON
│   ├── exp1_baseline_20260209_124640.json
│   ├── exp2_curriculum_with_curriculum_20260209_152357.json
│   ├── exp2_curriculum_without_curriculum_20260209_170609.json
│   ├── exp3_llm_comparison_ollama_qwen_20260209_211401.json
│   ├── exp3_llm_comparison_ollama_llama_20260209_213209.json
│   ├── exp3_llm_comparison_ollama_mistral_20260209_215140.json
│   └── exp4_hyperparam_trial_{0-9}_*.json
├── analysis/
│   ├── report_20260210_105721.md       # 分析報告（已移除 dry-run 汙染）
│   └── training_curves_20260210_105720.png  # 訓練曲線圖
checkpoints/
├── exp1_baseline/phase1_epoch_{0,10,20,30}/
├── exp2_curriculum_with_curriculum/
├── exp2_curriculum_without_curriculum/
├── exp3_llm_comparison_*/
└── exp4_hyperparam_trial_*/
```

## 後續工作

- 將結果摘要更新到 GitHub Issue #14
- 進入 M4: Phase 2 自進化訓練
- 考慮補充 Anthropic API 的 Exp 3 對比實驗
- 基於 Exp 4 最佳配置（quality_focused）作為 Phase 2 的基礎設定
