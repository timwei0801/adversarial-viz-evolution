# 決策：Blue Agent 配置分析模組設計

**日期**：2026-01-16
**Issue**：#9
**狀態**：已採用

## 背景

Blue Agent 需要從圖表配置 (`ChartConfig`) 中偵測誤導性設計，實現「灰盒」模式的偵測能力（有圖片 + 配置資訊）。這是 Blue Agent 三層偵測架構的第二層。

## 決策

採用**可擴展的規則引擎架構**，在 `RuleBasedChecker` 類別中實作：

### 1. 規則組織結構

```python
class RuleBasedChecker:
    def check(config) -> List[DetectionIssue]:
        # 統一入口，呼叫所有檢查方法

    def _check_axis_config(config) -> List[DetectionIssue]:
        # 檢查軸配置（truncated, inverted, non-linear, missing labels）

    def _check_dual_axis(config) -> List[DetectionIssue]:
        # 檢查雙軸操控

    def _check_aspect_ratio(ratio) -> List[DetectionIssue]:
        # 檢查比例失真

    def _check_3d_settings(config) -> List[DetectionIssue]:
        # 檢查 3D 效果

    def _check_color_config(config) -> List[DetectionIssue]:
        # 檢查顏色配置

    def _check_chart_type_fit(config) -> List[DetectionIssue]:
        # 檢查圖表類型適配性
```

### 2. 規則設計原則

每個檢查方法：
- 返回 `List[DetectionIssue]`（可能偵測到多個問題）
- 包含詳細的 `description` 說明問題
- 提供動態計算的 `severity` 和 `confidence`
- 標記 `location` 指出問題位置
- 使用 `try-except` 處理無效數值（防止 Mock 物件錯誤）

### 3. 嚴重度計算策略

不同問題採用不同的嚴重度計算：

| 問題類型 | 嚴重度計算邏輯 | 範圍 |
|---------|--------------|------|
| Truncated Axis | `0.3 + abs(min_value) * 0.01` | 0.3-0.9 |
| Inverted Axis | 固定 | 0.6-0.7 |
| Aspect Ratio | 基於偏離正常比例的程度 | 0.5-0.9 |
| 3D Distortion | 基於圖表類型和角度 | 0.5-0.8 |
| Dual Axis | 基於比例差異 | 0.6-0.7 |
| Color | 固定 | 0.3-0.4 |
| Chart Type | 固定 | 0.4-0.6 |

### 4. 圖表類型特定規則

某些規則僅適用於特定圖表類型：

- **Truncated Axis**: 僅檢查 bar, grouped_bar, stacked_bar, area
- **Chart Type Mismatch**:
  - Pie chart + TIME scale → 標記問題
  - Line chart + CATEGORICAL scale → 標記問題
- **3D Severity**: Pie/Bar 圖的 3D 效果嚴重度更高

## 原因

### 為什麼採用規則引擎而非 LLM？

1. **確定性**：配置檢查需要確定性結果，規則引擎可保證一致性
2. **效率**：不需要 API 呼叫，速度快且無成本
3. **可解釋性**：規則邏輯清晰，易於理解和調試
4. **互補性**：與視覺分析（LLM）互補，提供不同層次的檢測

### 為什麼採用方法分離設計？

1. **可讀性**：每個檢查方法職責單一，易於理解
2. **可維護性**：新增規則時只需新增方法，不影響現有規則
3. **可測試性**：每個方法可獨立測試
4. **可擴展性**：未來可輕鬆新增新的檢查類型

## 影響

### 程式碼變更

1. **擴展 `RuleBasedChecker`**（[agent.py:659-923](src/agents/blue_agent/agent.py#L659-L923)）
   - 從簡單的 2 個檢查擴展到 6 個檢查類別
   - 新增約 270 行程式碼

2. **錯誤處理增強**
   - 添加 `try-except` 處理 Mock 物件和無效數值
   - 確保在測試和生產環境都能正常運作

### 測試覆蓋

新增 27 個測試用例：
- 7 個軸配置測試
- 3 個雙軸測試
- 4 個比例測試
- 3 個 3D 設定測試
- 2 個顏色配置測試
- 2 個圖表類型測試
- 3 個整合測試
- 3 個邊界條件測試

### 效能考量

- **執行時間**：每個配置檢查 < 1ms（純 Python 運算）
- **記憶體**：幾乎無額外記憶體開銷
- **可停用**：通過 `enable_rule_checker=False` 可停用整個規則引擎

## 未來擴展方向

1. **動態規則載入**：從配置檔載入規則定義
2. **自訂閾值**：允許使用者調整嚴重度閾值
3. **規則權重**：為不同規則設定權重，用於綜合評分
4. **統計學習**：根據訓練結果動態調整規則參數

## 與其他模組的關係

```
視覺分析 (Issue #8)
    ↓
配置分析 (Issue #9) ← 當前
    ↓
數據一致性分析 (Issue #10)
    ↓
多模態融合 (Issue #11)
```

配置分析是 Blue Agent 偵測流程的第二層，與視覺分析互補：
- 視覺分析：從圖片偵測視覺問題
- **配置分析**：從配置偵測結構性問題
- 數據分析：從數據偵測一致性問題

## 參考資料

- Issue #9: [M2] 實作 Blue Agent 配置分析模組
- `CLAUDE.md`: 專案開發指南
- `src/data/misleader_types.py`: 誤導類型定義
- `src/data/chart_config.py`: 圖表配置資料結構
