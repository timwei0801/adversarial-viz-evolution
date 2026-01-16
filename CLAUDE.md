# Claude Code 專案指南

## 專案概述

這是一個**對抗式自進化視覺化系統**的碩士論文研究專案。核心理念是透過 AI 紅藍對抗訓練，讓 AI 學會產生高品質且無誤導的視覺化圖表。

### 系統架構

```
Phase 1: Red Agent vs Blue Agent 對抗訓練
         ↓
         Evolved Blue Agent (Critic)
         ↓
Phase 2: Generator + Critic 自進化訓練
         ↓
         能產生高品質視覺化的 AI
```

### 核心模組

| 模組 | 位置 | 功能 |
|------|------|------|
| Red Agent | `src/agents/red_agent/` | 生成誤導性圖表 |
| Blue Agent | `src/agents/blue_agent/` | 偵測誤導性圖表 |
| Generator | `src/agents/generator/` | 生成高品質視覺化 |
| Training | `src/training/` | 訓練框架 |
| Evaluation | `src/evaluation/` | 評估與基準測試 |
| Data | `src/data/` | 圖表配置與誤導類型定義 |

---

## 開發環境

### Python 虛擬環境

本專案使用 Conda 虛擬環境，**所有 Python 相關指令都必須使用以下路徑**：

```bash
# Python 執行
/Users/weiqihong/miniconda3/envs/adviz/bin/python script.py

# pip 安裝
/Users/weiqihong/miniconda3/envs/adviz/bin/pip install xxx

# pytest
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest

# 其他工具（bandit, flake8, mypy 等）
/Users/weiqihong/miniconda3/envs/adviz/bin/python -m bandit -r <files> -ll
/Users/weiqihong/miniconda3/envs/adviz/bin/python -m flake8 <files>
/Users/weiqihong/miniconda3/envs/adviz/bin/python -m mypy <files>
```

> ⚠️ **重要**：不要使用系統的 `python` 或 `pip`，一律使用上述完整路徑。

---

## 文件結構

### docs/ 目錄

```
docs/
├── prompts_template.md   # Claude Code 角色 prompt 範本
├── decisions/            # 技術決策記錄（ADR）
│   └── YYYY-MM-DD-issueX-標題.md
└── known-issues.md       # 已知問題追蹤
```

### 技術決策記錄 (ADR)

當開發過程中有重要技術決策時，在 `docs/decisions/` 建立記錄：
- 選擇某個函式庫/工具
- 設計新的資料結構
- 效能優化方案選擇
- 任何「未來可能會忘記為什麼這樣做」的決策

檔名格式：`YYYY-MM-DD-issue編號-簡短標題.md`

### known-issues.md

記錄開發、品管、測試過程中發現的問題和待處理事項。

---

## 開發指南

### 程式碼風格

- 使用 **Python 3.10+**
- 遵循 **PEP 8** 風格指南
- 使用 **type hints** 進行類型標註
- 使用 **dataclass** 定義資料結構
- 使用 **loguru** 進行日誌記錄

### 命名慣例

```python
# 類別：PascalCase
class RedAgent:
    pass

# 函數和變數：snake_case
def generate_misleading_chart():
    chart_config = {}

# 常數：UPPER_SNAKE_CASE
MAX_ITERATIONS = 10
MISLEADER_TYPES = {}
```

### Import 順序

```python
# 1. 標準庫
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# 2. 第三方庫
import pandas as pd
from loguru import logger

# 3. 本地模組
from ..agents.base import BaseAgent
from ..data.chart_config import ChartConfig
```

---

## GitHub Issues 追蹤

### 查看當前任務

```bash
# 列出所有 issues
gh issue list

# 按 milestone 篩選
gh issue list --milestone "M1: Phase 1 核心開發 - Red Agent"

# 按 label 篩選
gh issue list --label "red-agent"
gh issue list --label "priority-high"
```

### 開始處理 Issue

```bash
# 查看 issue 詳情
gh issue view <issue-number>

# 建立對應分支
git checkout -b feature/issue-<number>-<short-description>
```

### 關閉 Issue

在 commit message 中使用：
```
feat: 實作 Red Agent 基礎誤導生成

Closes #5
```

---

## Milestone 進度

| Milestone | 截止日期 | 說明 |
|-----------|----------|------|
| M0 | 2026-01-04 | 專案基礎設置 |
| M1 | 2026-01-18 | Red Agent 開發 |
| M2 | 2026-02-01 | Blue Agent 開發 |
| M3 | 2026-02-28 | Phase 1 對抗訓練 |
| M4 | 2026-03-31 | Phase 2 自進化 |
| M5 | 2026-04-30 | 評估與論文 |

---

## 關鍵檔案說明

### 誤導類型定義
`src/data/misleader_types.py`
- 定義 21 種誤導類型
- 每種類型有偵測難度、嚴重度範圍
- 包含課程學習順序 (CURRICULUM_ORDER)

### 圖表配置
`src/data/chart_config.py`
- `ChartConfig`: 完整圖表配置
- `AxisConfig`: 軸配置
- `ColorConfig`: 顏色配置

### 訓練框架
`src/training/trainer.py`
- `AdversarialTrainer`: 對抗訓練主類別
- `_train_phase1()`: Red vs Blue 訓練
- `_train_phase2()`: Generator 自進化訓練

### 獎勵計算
`src/training/reward.py`
- 六維度獎勵：no_misleading, chart_type_fit, visual_clarity, data_ink_ratio, aesthetic, accessibility

---

## 常用開發任務

### 新增誤導類型

1. 在 `src/data/misleader_types.py` 的 `MisleaderType` enum 新增
2. 在 `MISLEADER_TAXONOMY` 新增對應的 `MisleaderMetadata`
3. 在 `CURRICULUM_ORDER` 適當位置加入
4. 在 `src/agents/red_agent/strategies.py` 實作生成邏輯

### 新增偵測規則

1. 在 `src/agents/blue_agent/agent.py` 的對應分析方法中新增
2. 視覺分析：`_visual_analysis()`
3. 配置分析：`_config_analysis()`
4. 數據分析：`_data_consistency_analysis()`

### 調整獎勵權重

在 `src/training/reward.py` 的 `RewardConfig` 中修改 `weights` 字典

---

## 實驗追蹤

使用 **wandb** 追蹤實驗：

```python
import wandb

wandb.init(project="adversarial-viz-evolution", name="experiment-name")
wandb.log({"accuracy": 0.85, "loss": 0.15})
```

---

## 測試

```bash
# 運行所有測試
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest

# 運行特定模組測試
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest tests/test_red_agent.py

# 顯示覆蓋率
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest --cov=src --cov-report=term-missing
```

---

## 注意事項

1. **API 金鑰**: 不要將 API 金鑰提交到 git，使用 `.env` 檔案
2. **大型檔案**: 模型檔案和數據集不要提交，使用 `.gitignore`
3. **實驗結果**: 重要實驗結果要記錄在 GitHub Issues (使用 Experiment 模板)
4. **論文相關**: 任何可能寫入論文的發現，都要詳細記錄
5. **虛擬環境**: 所有 Python 指令都要使用 Conda 虛擬環境路徑

---

## 快速參考

### 專案結構
```
adversarial-viz-evolution/
├── src/
│   ├── agents/          # 三個核心 Agent
│   ├── data/            # 資料結構定義
│   ├── training/        # 訓練框架
│   ├── evaluation/      # 評估模組
│   └── utils/           # 工具函數
├── tests/               # 測試
├── experiments/         # 實驗腳本
├── notebooks/           # Jupyter notebooks
├── docs/                # 文檔（含 prompt 範本、技術決策、已知問題）
└── outputs/             # 輸出結果
```

### 重要連結
- [GitHub Repo](https://github.com/timwei0801/adversarial-viz-evolution)
- [Issues](https://github.com/timwei0801/adversarial-viz-evolution/issues)
- [Milestones](https://github.com/timwei0801/adversarial-viz-evolution/milestones)
