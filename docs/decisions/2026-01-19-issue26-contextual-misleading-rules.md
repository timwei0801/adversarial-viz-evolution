# 決策：上下文相依的誤導判斷規則

**日期**：2026-01-19
**Issue**：#26
**狀態**：已採用

## 背景

導師審查意見指出：「Y軸不從0開始 ≠ 一定是誤導」。

原本系統對誤導的判斷過於絕對，缺乏**上下文考量**。例如：
- ❌ 股價圖慣例不從 0 開始 → 被錯誤判為誤導
- ❌ 溫度圖的 0 沒有特殊意義 → 被錯誤判為誤導
- ✅ Bar chart 的 Y 軸不從 0 開始 → 幾乎總是誤導（這個判斷是正確的）

這會導致高 False Positive，降低系統的實用性和可信度。

## 決策

採用**上下文相依的規則引擎架構**，在 `misleader_types.py` 中集中定義規則：

### 1. 新增資料結構

```python
class DataDomain(Enum):
    """資料領域類型"""
    GENERAL = "general"      # 預設，無特定領域
    STOCK = "stock"          # 金融數據（股價、指數）
    TEMPERATURE = "temperature"  # 溫度測量

@dataclass
class ContextualRule:
    """上下文判斷規則"""
    chart_type: str
    data_domain: Optional[str] = None
    is_misleading: bool = True
    rationale: str = ""
    severity_modifier: float = 1.0
```

### 2. 規則定義（Single Source of Truth）

```python
TRUNCATED_AXIS_CONTEXT: Dict[Tuple[str, Optional[str]], ContextualRule] = {
    # Bar charts: 總是誤導
    ("bar", None): ContextualRule(is_misleading=True, ...),
    ("grouped_bar", None): ContextualRule(is_misleading=True, ...),
    ("stacked_bar", None): ContextualRule(is_misleading=True, ...),
    ("area", None): ContextualRule(is_misleading=True, ...),

    # Line charts: 上下文相依
    ("line", "stock"): ContextualRule(is_misleading=False, ...),
    ("line", "temperature"): ContextualRule(is_misleading=False, ...),
    ("line", "general"): ContextualRule(is_misleading=True, ...),
    ("line", None): ContextualRule(is_misleading=True, ...),  # 預設

    # Scatter/Bubble: 通常不算誤導
    ("scatter", None): ContextualRule(is_misleading=False, ...),
    ("bubble", None): ContextualRule(is_misleading=False, ...),
}
```

### 3. API 函數

```python
def get_contextual_rule(misleader_type, chart_type, data_domain) -> Optional[ContextualRule]
def is_contextually_misleading(misleader_type, chart_type, data_domain) -> bool
def get_contextual_severity_modifier(misleader_type, chart_type, data_domain) -> float
```

### 4. 影響的模組

| 模組 | 修改內容 |
|------|---------|
| `chart_config.py` | 新增 `DataDomain` enum 和 `ChartConfig.data_domain` 欄位 |
| `misleader_types.py` | 新增 `ContextualRule`、規則字典、查詢函數 |
| `red_agent/manipulators/axis.py` | `TruncatedAxisManipulator.validate()` 加入上下文判斷 |
| `blue_agent/agent.py` | `_check_axis_config()` 和 `_check_axis_data_consistency()` 加入上下文判斷 |

## 原因

### 為什麼採用集中式規則定義？

1. **Single Source of Truth**：規則定義在一個地方，避免不一致
2. **可維護性**：新增/修改規則只需改一個檔案
3. **可測試性**：規則獨立於業務邏輯，易於單元測試
4. **可擴展性**：未來可輕鬆新增其他誤導類型的上下文規則

### 為什麼只實作核心層 Domain？

1. **學術依據明確**：
   - Stock: 金融慣例，有大量文獻支持
   - Temperature: 物理意義明確（0 不是特殊基準）
2. **避免過度設計**：先實作有明確 use case 的，其他（percentage, rate 等）待有需求再擴展

### 為什麼預設仍然標記為誤導？

保守原則：當無法確定上下文時，寧可標記為可能誤導，讓使用者自行判斷。

## 影響

### 行為變更

| 圖表類型 | 資料領域 | 之前 | 之後 |
|---------|---------|------|------|
| Bar | 任何 | 誤導 | 誤導 |
| Line | Stock | 誤導 | **不誤導** |
| Line | Temperature | 誤導 | **不誤導** |
| Line | General | 誤導 | 誤導 |
| Line | 未指定 | 不檢查 | 誤導（預設） |
| Scatter | 任何 | 不檢查 | **不誤導** |

### 測試覆蓋

新增 41 個測試用例（`tests/data/test_contextual_rules.py`）：
- ContextualRule 資料結構：2 個
- TRUNCATED_AXIS_CONTEXT 字典：8 個
- get_contextual_rule：4 個
- is_contextually_misleading：9 個
- get_contextual_severity_modifier：4 個
- Red Agent 整合：5 個
- Blue Agent 整合：4 個
- DataDomain enum：5 個

### 現有測試修改

更新 `test_blue_agent_config.py::test_truncated_axis_allowed_for_line_chart`：
- 原測試假設「所有 line chart 截斷軸都允許」
- 修改為明確指定 `DataDomain.STOCK` 才允許
- 新增測試驗證 general line chart 仍會被標記

## 未來擴展方向

### 1. 新增更多 DataDomain

```python
class DataDomain(Enum):
    PERCENTAGE = "percentage"  # 百分比 (0-100%)
    RATE = "rate"              # 比率/速率
    INDEX = "index"            # 指數 (基準值 = 100)
    RANKING = "ranking"        # 排名
```

### 2. 其他誤導類型的上下文規則

```python
# 例如：INVERTED_AXIS 在某些情況下可能不算誤導
INVERTED_AXIS_CONTEXT = {
    ("bar", "ranking"): ContextualRule(is_misleading=False, ...),  # 排名圖倒轉是常見做法
}
```

### 3. 自動推斷 DataDomain

未來可透過分析：
- 欄位名稱（price, temperature, %）
- 數據範圍（-40~40 可能是溫度）
- 圖表標題

## 與其他模組的關係

```
ChartConfig.data_domain
         │
         ▼
┌─────────────────────────────────────────────────┐
│  misleader_types.py                             │
│  - ContextualRule                               │
│  - TRUNCATED_AXIS_CONTEXT                       │
│  - get_contextual_rule()                        │
│  - is_contextually_misleading()                 │
│  - get_contextual_severity_modifier()           │
└─────────────────────────────────────────────────┘
         │
         ├──────────────────────────────────┐
         ▼                                  ▼
┌─────────────────────┐        ┌─────────────────────┐
│  Red Agent          │        │  Blue Agent         │
│  TruncatedAxis      │        │  RuleBasedChecker   │
│  Manipulator        │        │  DataConsistency    │
│  .validate()        │        │  Analysis           │
└─────────────────────┘        └─────────────────────┘
```

## 參考資料

### 學術文獻

- Pandey et al. (2015): "How Deceptive are Deceptive Visualizations?" - 討論截斷軸的上下文影響
- Few, S. (2007): "Save the Pies for Dessert" - 提及 bar chart vs line chart 的軸處理差異
- Cairo, A. (2019): "How Charts Lie" - 深入討論誤導視覺化的上下文因素

### 相關 Issue

- Issue #26: [M2] 上下文相依的誤導判斷
- Issue #9: [M2] Blue Agent 配置分析模組
- Issue #10: [M2] Blue Agent 數據一致性分析

## 附錄：完整規則表

| 圖表類型 | 資料領域 | 是否誤導 | 嚴重度調整 | 說明 |
|---------|---------|---------|-----------|------|
| bar | 任何 | ✓ 是 | 1.0 | Bar chart 用長度編碼數值，截斷破壞這個編碼 |
| grouped_bar | 任何 | ✓ 是 | 1.0 | 同 bar chart |
| stacked_bar | 任何 | ✓ 是 | 1.0 | 同 bar chart |
| area | 任何 | ✓ 是 | 1.0 | Area chart 用面積編碼數值 |
| line | stock | ✗ 否 | 0.0 | 金融慣例：觀眾期望看價格變動，非絕對值 |
| line | temperature | ✗ 否 | 0.0 | 物理意義：0°C/0°F 不是特殊基準 |
| line | general | ✓ 是 | 0.8 | 可能誇大趨勢，但比 bar chart 輕微 |
| line | 未指定 | ✓ 是 | 0.8 | 預設保守處理 |
| scatter | 任何 | ✗ 否 | 0.3 | 散布圖關注變數關係，非絕對大小 |
| bubble | 任何 | ✗ 否 | 0.3 | 同 scatter |
