# 技術決策記錄：載入外部評估 Benchmark

## 基本資訊
- **Issue**: #28 [M3] 載入外部評估 Benchmark
- **日期**: 2026-02-10
- **狀態**: 已完成

## 背景

導師審查意見 #3 指出「用 Red 訓練 Blue，又用 Red 評估 Blue = 自己評自己」，
需要外部 benchmark 來驗證 Blue Agent 的真實偵測能力，避免循環論證。

## 決策

### 1. 三個外部資料集

| 資料集 | 角色 | 大小 | 說明 |
|--------|------|------|------|
| **Misviz** | 主要 benchmark | 2,604 張 | 真實世界誤導圖表，12 種類型，多標籤 |
| **Misleading ChartQA** | 輔助驗證 | 305 個 | QA 格式，20 種類型，含難度標註 |
| **HTP** | 負樣本 baseline | 92,522 張 | Plotly 圖表，無誤導標籤，測 FPR |

**理由**：Misviz 數量最多且為真實世界資料，最有說服力。ChartQA 覆蓋更多類型作為補充。
HTP 本來就在 `data/external/` 中，雖無誤導標籤，但可作為非誤導的負樣本測試假陽性。

### 2. 統一的 BenchmarkSample 資料結構

所有外部資料都統一轉換為 `BenchmarkSample`：

```python
@dataclass
class BenchmarkSample:
    sample_id: str
    image_path: Optional[Path]
    image: Optional[Image.Image]
    is_misleading: bool
    misleader_types: List[MisleaderType]
    severity: Optional[float]
    explanation: Optional[str]
    chart_type: Optional[str]
    source: str
    metadata: Dict[str, Any]
```

### 3. 誤導類型映射策略

外部資料集的類型名稱各不相同，統一映射到專案的 `MisleaderType` enum。

映射原則：
- 精確匹配：`truncated axis` → `TRUNCATED_AXIS`
- 語意對應：`inappropriate use of pie chart` → `CHART_TYPE_MISMATCH`
- 合併相似：`discretized continuous variable` → `BINNING_MANIPULATION`
- 無法映射的記錄在 metadata 中，不丟棄

**覆蓋率**：
- Misviz: 12/12 types 全部映射 (100%)
- ChartQA: 20/20 types 全部映射 (100%)

### 4. Misviz 圖片未下載

Misviz 的真實世界圖片需另外執行下載腳本（從 Wayback Machine 抓取）。
目前只有 JSON 元資料。載入器設計為圖片缺失時正常跳過，不影響統計和結構測試。

**後續**：在 GPU 伺服器上執行 `download_misviz_images.py` 下載圖片。

### 5. 遷移測試框架

`transfer_test.py` 提供 `run_transfer_test()` 函式，計算 **generalization gap**：

```
gap = 訓練時 Red 生成圖上的準確率 - 外部 benchmark 準確率
```

- gap < 0.1 → 良好泛化能力
- gap < 0.2 → 中等泛化能力
- gap >= 0.2 → 泛化差，可能記住 Red 的套路

## 程式碼變更

### 新增檔案
```
src/evaluation/
├── benchmarks/
│   ├── __init__.py              # 模組匯出
│   ├── base.py                  # BenchmarkDataset + BenchmarkSample + 類型映射
│   ├── misviz.py                # Misviz 載入器
│   ├── misleading_chartqa.py    # Misleading ChartQA 載入器
│   └── htp.py                   # HTP 負樣本載入器
├── transfer_test.py             # 遷移測試框架

tests/evaluation/
├── __init__.py
├── test_benchmarks.py           # 65 個測試

data/external/
├── arxiv2025-misviz/            # Misviz 資料（JSON 元資料）
└── MisleadingChartQA/           # ChartQA 資料（含圖片）
```

### 修改檔案
- `src/evaluation/__init__.py` — 新增 benchmarks 和 transfer_test 匯出

## 測試結果

- 新增測試：65 個，全部通過
  - Mock 資料單元測試：52 個
  - 真實資料整合測試：13 個（Misviz 4 + ChartQA 3 + HTP 2 + Transfer 4）
- 全部測試：499 passed, 5 skipped, 0 failed
- 既有測試未受影響

## 未偏離原計畫

完全按照 Issue #28 的任務清單和檔案結構實作，無偏離。

## 後續工作

- 在 GPU 伺服器下載 Misviz 圖片
- Issue #19: 使用這些 benchmark 進行完整評估
- 在論文中報告 transfer test 的 generalization gap
