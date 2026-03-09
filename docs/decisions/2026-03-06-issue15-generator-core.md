# Issue #15: 完善 Generator Agent 核心功能

**日期**: 2026-03-06
**狀態**: 完成
**Milestone**: M4 - Phase 2 自進化系統

## 決策背景

Generator Agent 是 Phase 2 自進化系統的核心元件，需要能根據數據特性和用戶需求自動生成合理的視覺化初始設計，以供 Critic (Blue Agent) 迴圈改進。

## 技術決策

### 1. 多維度圖表類型推薦系統

**決策**: 採用基於評分的圖表類型推薦，而非簡單的硬編碼 mapping。

**方法**:
- 基礎分數：由 `(analysis_goal, primary_type)` 組合查表得到候選類型及基礎分數
- 數據調整：根據相關性強度、離群值、偏態等特徵加分/減分
- 約束懲罰：違反 best practice 的類型（如類別過多用 pie chart）會被扣分

**理由**: 單一 mapping 無法處理邊界情況，評分系統可以在多個因素間權衡。

### 2. 增強型 DataProfile

**決策**: 在原有基礎統計之上加入相關性分析、偏態檢測、離群值偵測、cardinality 分類。

**新增欄位**:
- `correlations`: 數值欄位兩兩相關係數
- `skewness`: 偏態係數
- `has_outliers`: IQR 法離群值檢測
- `high_cardinality_cols` / `low_cardinality_cols`: 基於 unique 數量分類

### 3. 結構化需求解析

**決策**: 支援多目標分析（primary + secondary goals）、欄位名稱提取、聚合意圖偵測。

**方法**: 關鍵字比對（未來可替換為 LLM）。圖表類型關鍵字檢測改為有序列表，確保更具體的類型（如 stacked_bar）優先匹配。

### 4. 視覺編碼自動選擇

**決策**: 根據數據類型和分析目標自動選擇 x/y/color/size encoding。

**策略**:
- X 軸：優先時間欄 > 用戶指定欄 > 低 cardinality 分類欄
- Y 軸：優先用戶指定的數值欄 > 第一個可用數值欄
- Color：僅在適用圖表類型中使用，選低 cardinality 分類欄
- Size：僅 bubble chart 使用

### 5. Best Practice 約束表

**決策**: 為每種圖表類型定義 `CHART_CONSTRAINTS`，包含 aspect ratio、是否 y 軸從零開始、最大類別數等。

## 支援的圖表類型

bar, grouped_bar, stacked_bar, line, area, scatter, bubble, pie, histogram, box, violin, heatmap, treemap, radar（共 14 種，超過要求的 5 種）

## 測試結果

- 86 個專屬測試全部通過
- 504 個全專案測試通過（含 8 個 skip）
- 覆蓋：DataProfile、ParsedRequirement、圖表推薦、視覺編碼、初始設計生成、理由生成、邊界情況

## 檔案變更

| 檔案 | 變更 |
|------|------|
| `src/agents/generator/agent.py` | 大幅重寫，強化所有模組 |
| `tests/test_generator.py` | 新建，86 個測試案例 |
