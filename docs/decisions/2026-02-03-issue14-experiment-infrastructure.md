# 技術決策記錄：實驗基礎設施設計

## 基本資訊
- **Issue**: #14 [M3] Phase 1 實驗與調優 (Part A)
- **日期**: 2026-02-03
- **狀態**: 已完成

## 背景

Issue #14 需要進行 Phase 1 對抗訓練實驗，但在實際訓練（需要 GPU 設備）之前，需要先建立完整的實驗基礎設施，包括：
- 實驗配置管理
- 實驗執行腳本
- 結果分析工具
- 報告生成模板

## 決策

### 1. 目錄結構設計

```
experiments/
├── __init__.py
├── configs/                    # 實驗配置檔 (YAML)
│   ├── exp1_baseline.yaml
│   ├── exp2_curriculum.yaml
│   ├── exp3_llm_comparison.yaml
│   └── exp4_hyperparam.yaml
├── results/                    # 實驗結果 (JSON)
├── analysis/                   # 分析產出 (plots, reports)
├── templates/                  # 報告模板 (Markdown)
│   ├── experiment_report.md
│   └── comparison_report.md
├── run_experiment.py           # 實驗執行腳本
└── analyze_results.py          # 結果分析腳本
```

**理由**：
- 配置與程式碼分離，便於調整實驗參數
- YAML 格式易讀且支援複雜結構（如 variants）
- 結果與分析分開存放，便於管理

### 2. 配置檔設計

採用 YAML 格式，支援以下功能：

1. **實驗元資料**：名稱、描述、版本
2. **訓練參數**：epochs、episodes、batch_size 等
3. **課程學習設定**：level thresholds、patience 等
4. **獎勵權重**：六維度權重配置
5. **Agent 設定**：LLM backend、model 等
6. **Variants**：同一實驗的不同配置變體（用於 exp2, exp3）

**理由**：
- 實驗可重現性：完整記錄所有參數
- 靈活性：支援 variants 減少配置重複
- 可讀性：研究人員可快速理解實驗設置

### 3. 實驗執行腳本設計

`run_experiment.py` 支援：

```bash
# 執行特定實驗
python run_experiment.py --exp 1

# 執行實驗變體
python run_experiment.py --exp 2 --variant with_curriculum

# Dry run 模式（驗證設置）
python run_experiment.py --exp 1 --dry-run

# 超參數搜索
python run_experiment.py --exp 4 --n-trials 10
```

**功能**：
- 從 YAML 載入配置並建立 TrainerConfig
- 支援 dry-run 模式（2 epochs, 3 episodes）驗證設置
- 自動記錄結果到 JSON
- 支援 curriculum comparison 一次跑兩個 variants
- 支援 hyperparameter grid/random search

**理由**：
- 命令列介面便於批次執行
- Dry-run 可在本機快速驗證，減少 GPU 資源浪費
- 自動化減少人為錯誤

### 4. 結果分析腳本設計

`analyze_results.py` 支援：

```bash
# 分析特定實驗
python analyze_results.py --exp 1

# 比較實驗變體
python analyze_results.py --exp 2 --compare

# 產生完整報告
python analyze_results.py --all --report --plot
```

**功能**：
- 載入 JSON 結果並解析
- 繪製訓練曲線（Blue Accuracy, Red Win Rate, Curriculum Level）
- 計算統計指標（final, max, avg, convergence epoch）
- 執行統計檢定（t-test, Mann-Whitney U）
- 分析超參數重要性
- 產生 Markdown 報告

**理由**：
- 自動化分析減少手動計算錯誤
- 統一的報告格式便於比較
- 統計檢定為論文提供科學依據

### 5. 四個實驗的設計

| 實驗 | 目標 | 關鍵配置 |
|------|------|----------|
| Exp 1: Baseline | 驗證框架可行性 | 100 epochs, 50 episodes, curriculum=True |
| Exp 2: Curriculum | 比較課程學習效果 | variants: with/without curriculum |
| Exp 3: LLM Comparison | 比較不同 LLM | variants: gpt4, claude, 混合 |
| Exp 4: Hyperparam | 超參數搜索 | grid search on thresholds, rewards |

**Exp 3 特別注意**：
- 減少 epochs (30) 和 episodes (20) 控制 API 成本
- 包含成本追蹤配置

**Exp 4 搜索空間**：
- `advance_patience`: [2, 3, 5]
- `threshold_preset`: [strict, moderate, lenient]
- `reward_preset`: [balanced, accuracy_focused, quality_focused]
- `red_subtlety_bonus`: [0.05, 0.25]
- `blue_confidence_bonus`: [0.05, 0.20]

## 考慮過的替代方案

### 替代方案 1：使用 Hydra 配置框架

**未採用原因**：
- 增加依賴項
- 專案規模不需要 Hydra 的複雜功能
- 團隊對簡單 YAML + argparse 更熟悉

### 替代方案 2：使用 Optuna 做超參數搜索

**未採用原因**：
- Exp 4 的搜索空間較小，grid search 足夠
- 可在 Part B 實際訓練時視需要引入

### 替代方案 3：Jupyter Notebook 做分析

**未採用原因**：
- 腳本更易於版本控制和自動化
- 報告模板提供結構化輸出
- 可在 Part B 補充 notebook 做互動式探索

## 測試結果

- Dry run 測試成功執行 2 epochs × 3 episodes
- Final Blue Accuracy: 1.000（mock agent）
- Final Red Win Rate: 0.000（mock agent）
- 所有 411 個單元測試通過

## 影響

### 正面影響
- 實驗可重現：完整配置記錄
- 易於擴展：新增實驗只需新增 YAML
- 自動化分析：減少人工錯誤
- 支援 dry-run：可在本機驗證後再到 GPU 訓練

### 潛在風險
- Mock agent 測試可能無法反映真實 LLM 行為
- 超參數搜索空間可能需要根據初步結果調整

## 後續工作

- **Part B**：在 GPU 設備執行實際訓練
- 根據 Exp 1 結果調整 Exp 2-4 配置
- 考慮引入 Optuna 做更複雜的超參數優化
- 補充 Jupyter Notebook 做結果視覺化探索

## 產出檔案清單

```
experiments/
├── __init__.py
├── configs/
│   ├── __init__.py
│   ├── exp1_baseline.yaml
│   ├── exp2_curriculum.yaml
│   ├── exp3_llm_comparison.yaml
│   └── exp4_hyperparam.yaml
├── run_experiment.py
├── analyze_results.py
└── templates/
    ├── experiment_report.md
    └── comparison_report.md
```
