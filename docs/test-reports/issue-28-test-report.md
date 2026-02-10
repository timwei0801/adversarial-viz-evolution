# Issue #28 測試報告：載入外部評估 Benchmark

## 測試摘要

| 項目 | 結果 |
|------|------|
| 新增測試數 | 65 |
| 通過 | 65 |
| 失敗 | 0 |
| 跳過 | 0 |
| 全部測試 | 499 passed, 5 skipped |

## 測試分類

### 1. BenchmarkSample 基礎類別 (5 tests)
- 建立 sample, 載入圖片, 缺失圖片處理, 預載入圖片

### 2. 誤導類型映射 (4 tests)
- Misviz 名稱映射, ChartQA 名稱映射, 未知類型, 映射有效性

### 3. MisvizDataset 載入器 (16 tests)
- 載入全部/分割/dev, 誤導標記, 類型映射, 圖片路徑
- 圖片載入, chart type, source name, get_by_misleader
- get_stats, synth mode, 缺失 JSON, lazy load, iteration, metadata

### 4. MisleadingChartQADataset 載入器 (12 tests)
- 載入全部, 誤導標記, 類型映射, 圖片載入
- severity/difficulty 映射, explanation, metadata QA 欄位
- misleader filter, source name, chart type, 缺失目錄, stats

### 5. HTPDataset 載入器 (10 tests)
- 載入, 非誤導標記, n_samples 限制, chart type 提取
- source name, fid metadata, 缺失 TSV, normal/misleading samples, stats

### 6. Transfer Test 框架 (5 tests)
- 空報告, generalization gap 計算, 良好/差泛化摘要, to_dict 格式

### 7. 評估整合測試 (3 tests)
- Mock agent 評估, max_samples 限制, 缺失圖片跳過

### 8. 多資料集遷移測試 (1 test)
- Misviz + ChartQA 同時評估

### 9. 真實資料整合測試 (9 tests)
- Misviz: 載入 2604 筆, test split 2077 筆, stats, misleader 覆蓋率
- ChartQA: 載入 305 筆, 圖片可載入, stats
- HTP: 載入 20 筆, stats

## 真實資料驗證結果

### Misviz
- 總計 2,604 樣本（dev: 131, val: 396, test: 2,077）
- 成功映射 ≥6 種 MisleaderType

### MisleadingChartQA
- 總計 305 樣本
- 前 5 張圖片全部可載入

### HTP
- 成功讀取 20 筆 TSV 記錄
- 全部標記為非誤導
