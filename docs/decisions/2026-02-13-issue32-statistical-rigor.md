# 技術決策記錄：實驗統計嚴謹度強化

- **Issue**: #32
- **日期**: 2026-02-13
- **狀態**: 已完成

## 背景

口試委員審查意見 3.1 和 3.2 指出：
- 每個實驗配置只跑一次，無法判斷結論的統計可靠性
- 缺乏 error bars、confidence intervals、statistical significance tests

## 決策

### 1. Seed 控制機制
- 新增 `set_global_seed()` 函數，控制 `random`、`numpy`、`torch` 的隨機性
- `TrainerConfig` 新增 `seed: Optional[int]` 欄位
- `AdversarialTrainer.__init__()` 呼叫 `set_global_seed()` (seed 非 None 時)
- 標準 seed list: `[42, 123, 456, 789, 1024]`

**注意**: LLM 推理的隨機性（Ollama temperature > 0）無法透過 seed 控制。這是可接受的變異來源，在論文中說明。

### 2. 多 Seed 實驗執行
- `run_experiment.py` 新增 `--seeds` 參數（逗號分隔 or `default`）
- `run_experiment.py` 新增 `--seed` 參數（單一 seed）
- `ExperimentRunner.run_multi_seed()` 自動循環執行多 seed
- 結果 JSON 包含 seed 資訊，檔名包含 `_seedN` 或 `_multiseed`

### 3. 統計分析模組
新增 `experiments/analysis/statistical_tests.py`：

| 函數 | 用途 | 輸出 |
|------|------|------|
| `report_with_ci()` | 描述統計 + 95% CI | mean ± std [CI_lower, CI_upper] |
| `paired_comparison()` | 配對比較 | t-test / Wilcoxon + Cohen's d |
| `independent_comparison()` | 獨立比較 | t-test / Mann-Whitney U |
| `multi_group_comparison()` | 多組比較 | ANOVA / Kruskal-Wallis + post-hoc |
| `aggregate_multi_seed_results()` | 聚合多 seed 結果 | 各指標的描述統計 |
| `aggregate_training_curves()` | 聚合訓練曲線 | mean ± std shaded area 數據 |
| `generate_statistical_report()` | 生成 Markdown 報告 | 表格 + p-value + effect size |

**自動選擇統計方法**: Shapiro-Wilk 檢定常態性，決定使用參數 vs 非參數方法。

### 4. 結果分析器增強
`analyze_results.py` 新增：
- `load_multi_seed_results()`: 載入多 seed 結果
- `plot_multi_seed_curves()`: mean ± std shaded area 訓練曲線
- `plot_box_comparison()`: box plot 比較各配置
- `generate_multi_seed_report()`: 統計分析報告（含 CI、p-value）

### 5. 配置更新
- 所有 YAML 配置新增 `reproducibility.seeds` 區塊
- `phase1_epochs`: 100 → 200（給 early stopping 更多空間）
- `patience`: 10/15 → 25（配合學習機制需要更多時間）

### 6. 新實驗設計 (Exp 6-11)
| 實驗 | 編號 | 配置數 | × seeds | 統計方法 |
|------|------|--------|---------|---------|
| Exp-A: Baseline (no LM) | 6 | 1 | × 5 | — |
| Exp-B: Learning mechanism | 7 | 2 | × 5 | paired t-test |
| Exp-C: Detection mode | 8 | 3 | × 5 | one-way ANOVA |
| Exp-D: Curriculum | 9 | 2 | × 5 | paired t-test |
| Exp-E: Combo strategy | 10 | 2 | × 5 | paired t-test |
| Exp-F: LLM model | 11 | 2 | × 5 | paired t-test |

## 考量

### 選擇 5 seeds 而非 3 seeds
- 5 seeds 是 ML 社群常見標準
- 最低可接受的 Wilcoxon 檢定所需樣本量
- 平衡統計效力和計算資源

### 為何不增加到 10+ seeds
- LLM-based agent 的單次 run 成本高（每個 epoch 含多次 LLM 推理）
- 60 runs × 1.5h ≈ 90 小時 GPU 時間
- 5 seeds 已足夠檢測 medium-to-large effect size

### pyproject.toml 修改
新增 `pythonpath = ["."]` 至 pytest 配置，確保 `experiments` 模組在測試中可正確匯入。

## 測試結果

- 新增測試: 57 個
- 全部測試: 699 通過, 5 跳過, 0 失敗
- 無回歸問題
