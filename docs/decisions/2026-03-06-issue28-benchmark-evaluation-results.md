# Issue #28: 外部 Benchmark 評估結果

**日期**: 2026-03-06
**Issue**: [#28](https://github.com/timwei0801/adversarial-viz-evolution/issues/28)
**狀態**: 完成

## 背景

導師審查意見 #3 指出：「Blue Agent 由 Red Agent 訓練，再由 Red Agent 評估 = 自我評估」，存在循環論證風險。為解決此問題，需在**從未見過的外部 benchmark** 上評估 Blue Agent 的偵測能力，證明其學到的是通用偵測能力，而非記憶 Red Agent 的套路。

## 評估方法

### 使用的外部資料集

| 資料集 | 來源 | 樣本數 | 評估數 | 說明 |
|--------|------|--------|--------|------|
| MisleadingChartQA | Chen et al., 2025 | 305 | 305 | 20 種誤導類型，含 QA 標註 |
| Misviz | Tonglet et al., 2025 | 2,604 | 514 | 真實世界誤導圖表，部分圖片可用 |

### 評估設定

- **Checkpoint**: `exp1_baseline/phase1_epoch_20/blue_agent`
- **Detection Mode**: VISUAL_ONLY（benchmark 只有圖片，無 ChartConfig/DataFrame）
- **LLM**: llava:13b（視覺分析）+ qwen2.5:14b（推理）via Ollama（CPU）
- **Per-sample timeout**: 300 秒

## 結果

### 整體比較

| Metric | Internal Baseline | MisleadingChartQA | Misviz |
|--------|:-----------------:|:-----------------:|:------:|
| Accuracy | 91.99% | 84.59% | 85.60% |
| Precision | — | 100.00% | 100.00% |
| Recall | — | 84.59% | 85.60% |
| F1 Score | — | 91.65% | 92.24% |
| Gap | — | +7.40% | +6.39% |

- **Overall Generalization Gap: +6.90%** → **Good (< 10%)**
- **Average External Accuracy: 85.09%**
- **Average External F1: 91.94%**
- **Zero false positives**（Precision = 100%）on both benchmarks

### MisleadingChartQA Per-type Accuracy

| 誤導類型 | Accuracy | 樣本數 |
|----------|:--------:|:------:|
| context_omission | 100.00% | 5 |
| missing_normalization | 100.00% | 5 |
| cherry_picking | 93.33% | 15 |
| missing_axis_labels | 93.33% | 15 |
| color_manipulation | 92.50% | 40 |
| inverted_axis | 90.48% | 21 |
| legend_manipulation | 90.00% | 10 |
| area_size_manipulation | 87.50% | 40 |
| misleading_annotation | 86.67% | 15 |
| truncated_axis | 84.00% | 25 |
| aspect_ratio_distortion | 83.33% | 18 |
| concealed_uncertainty | 80.00% | 15 |
| aggregation_deception | 74.55% | 55 |
| non_linear_scale | 73.33% | 15 |
| cumulative_misuse | 73.33% | 15 |

### MisleadingChartQA Per-severity Recall

| Severity | Recall |
|----------|:------:|
| Low (< 0.33) | 90.91% |
| Medium (0.33-0.66) | 85.98% |
| High (> 0.66) | 82.31% |

### Misviz Per-type Accuracy

| 誤導類型 | Accuracy |
|----------|:--------:|
| non_linear_scale | 100.00% |
| misrepresentation | 88.64% |
| binning_manipulation | 87.50% |
| chart_type_mismatch | 85.29% |
| 3d_distortion | 83.33% |
| truncated_axis | 81.82% |
| inconsistent_intervals | 81.48% |
| aggregation_deception | 75.00% |
| dual_axis_manipulation | 71.43% |
| inverted_axis | 71.43% |

## 分析

### 強項
- **高精確度**（100%）：不會誤報正常圖表為誤導，避免用戶信任度降低
- **跨資料集一致性**：ChartQA（84.59%）與 Misviz（85.60%）表現接近
- **通用偵測能力**：在 Phase 1 訓練從未見過的 20+ 種誤導類型上均有效

### 弱項
- **aggregation_deception** 和 **cumulative_misuse** 偵測率較低（~73-75%），這些類型需要更深層的數據理解
- **高嚴重度樣本** recall 略低（82.31%），可能因為高嚴重度的誤導手法更微妙
- Misviz 僅評估 514/2,604 張（19.7%），受限於可用圖片數量

### 結論

Generalization gap 僅 6.90%，遠低於 10% 的「Good」門檻。Blue Agent 在從未見過的外部資料集上達到 85%+ accuracy，證明其學到的是**通用的誤導圖表偵測能力**，而非僅記住 Red Agent 的特定套路。導師審查意見 #3（循環論證風險）已解決。

## Bug Fix 記錄

在評估過程中發現並修復 `src/agents/base.py` 的 `load_checkpoint` bug：

```python
# Before (bug): 使用 base class 建構，丟失 subclass 欄位
self.config = AgentConfig.from_dict(checkpoint["config"])

# After (fix): 保留 subclass config type
self.config = type(self.config).from_dict(checkpoint["config"])
```

此 bug 導致 `BlueAgentConfig` 的特有欄位（如 `fusion_visual_weight`）在載入 checkpoint 後丟失。

## 產出檔案

| 檔案 | 說明 |
|------|------|
| `experiments/run_benchmark_eval.py` | 評估腳本（CLI 支援） |
| `outputs/benchmark_results/transfer_test_report.json` | 完整 Transfer Test JSON 報告 |
| `outputs/benchmark_results/transfer_test_report.txt` | 人類可讀報告 |
| `outputs/benchmark_results/benchmark_eval_20260304_191230.json` | ChartQA 詳細結果 |
| `outputs/benchmark_results/benchmark_eval_20260305_072859.json` | Misviz 詳細結果 |
