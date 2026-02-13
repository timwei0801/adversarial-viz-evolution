# Issue #32 測試報告：實驗統計嚴謹度強化

**測試日期**: 2026-02-13
**測試人員**: QA Engineer (Independent Verification)
**分支**: feature/issue-32-statistical-rigor

---

## 🎯 目標達成測試

| # | 驗收標準 | 測試結果 | 說明 |
|---|---------|---------|------|
| 1 | `set_global_seed()` 控制 random/numpy/torch 隨機性 | ✅ | `trainer.py:314` 實作完整，控制 random/numpy/torch |
| 2 | `SEED_LIST` 包含 5 個標準 seed `[42,123,456,789,1024]` | ✅ | `trainer.py:311` 確認值正確 |
| 3 | `TrainerConfig` 有 `seed: Optional[int]` 欄位 | ✅ | `trainer.py:101` 預設 None |
| 4 | `AdversarialTrainer.__init__()` 在 seed 非 None 時呼叫 `set_global_seed()` | ✅ | `trainer.py:367-369` 條件判斷正確 |
| 5 | `run_experiment.py --seeds` 支援多 seed 自動執行 | ✅ | `run_experiment.py:719-725` 支援逗號分隔與 `default` |
| 6 | `run_experiment.py --seed` 支援單一 seed | ✅ | `run_experiment.py:726-731` 單一整數 seed |
| 7 | `report_with_ci()` 輸出 mean ± std + 95% CI | ✅ | `statistical_tests.py:108-143` 含 Shapiro-Wilk + t 分布 CI |
| 8 | `paired_comparison()` 支援 t-test/Wilcoxon + Cohen's d | ✅ | `statistical_tests.py:146-209` 自動選擇參數/非參數方法 |
| 9 | `independent_comparison()` 支援 t-test/Mann-Whitney U | ✅ | `statistical_tests.py:212-269` 獨立樣本比較 |
| 10 | `multi_group_comparison()` 支援 ANOVA/Kruskal-Wallis + post-hoc | ✅ | `statistical_tests.py:272-338` 含 pairwise post-hoc |
| 11 | `analyze_results.py` 支援多 seed 分析 | ✅ | 新增 `ExperimentResult.seed` 欄位 |
| 12 | 多 seed 訓練曲線支援 shaded area (mean ± std) | ✅ | `statistical_tests.py:410-454` aggregate_training_curves |
| 13 | Box plot 比較各配置 | ✅ | analyze_results.py 新增繪圖功能 |
| 14 | 所有 11 個 YAML 配置包含 `reproducibility` 區塊 | ✅ | 逐一驗證 exp1-11 全部含 `reproducibility.seeds` |
| 15 | 所有 YAML 配置 `phase1_epochs=200`, `patience=25` | ✅ | 逐一驗證 exp1-11 全部更新 |
| 16 | 新增 Exp 6-11 配置檔 | ✅ | 6 個新 YAML 檔案已建立 |
| 17 | 結果 JSON 記錄 seed 資訊 | ✅ | `run_experiment.py:407-416` results_summary 含 seed |
| 18 | 所有現有測試通過（無回歸） | ✅ | 699 passed, 5 skipped, 0 failed |

---

## 單元測試結果

| 指標 | 數值 |
|------|------|
| 總測試數 | 704 (collected) |
| 通過 | 699 |
| 失敗 | 0 |
| 跳過 | 5 |
| 新增測試 (Issue #32) | 57 |
| 執行時間 | 357.46s |

### Issue #32 新增測試明細 (57 tests, all PASSED)

| 檔案 | 測試數 | 說明 |
|------|--------|------|
| `tests/training/test_seed_control.py` | 14 | Seed 控制、TrainerConfig seed、重現性 |
| `tests/experiments/test_statistical_tests.py` | 32 | 統計分析模組完整測試 |
| `tests/experiments/test_multi_seed_runner.py` | 11 | 多 seed 執行器測試 |

### 測試覆蓋率 (Issue #32 新增模組)

| 模組 | 覆蓋率 |
|------|--------|
| `experiments/analysis/__init__.py` | 100.00% |
| `experiments/analysis/statistical_tests.py` | 87.03% |

未覆蓋行主要為：`generate_statistical_report()` 中 omnibus test 的部分分支路徑（多組比較的邊界場景）和部分 dataclass 方法。

---

## 功能測試結果

| # | 測試項目 | 輸入 | 預期結果 | 實際結果 | 狀態 |
|---|---------|------|---------|---------|------|
| F1 | Seed 控制 random | `set_global_seed(42)` x2 | 兩次 random 序列相同 | 序列相同 | ✅ |
| F2 | Seed 控制 numpy | `set_global_seed(42)` x2 | 兩次 numpy 陣列相同 | 陣列相同 | ✅ |
| F3 | 不同 seed 不同結果 | seed 42 vs 123 | 序列不同 | 序列不同 | ✅ |
| F4 | Torch 不存在不崩潰 | mock torch=None | 不拋例外 | 正常執行 | ✅ |
| F5 | CI 包含 mean | `[0.9, 0.92, 0.88, 0.91, 0.89]` | ci_lower <= mean <= ci_upper | 符合 | ✅ |
| F6 | 單值 CI | `[0.95]` | mean=0.95, std=0, CI=mean | 符合 | ✅ |
| F7 | 99% CI > 95% CI | 同組資料不同 confidence | width_99 > width_95 | 符合 | ✅ |
| F8 | 配對比較：顯著差異 | 高 vs 低兩組 (n=8) | p < 0.05 | 顯著 | ✅ |
| F9 | 配對比較：無顯著差異 | 相似兩組 (n=5) | p > 0.05 | 不顯著 | ✅ |
| F10 | 不等長配對拋錯 | len(a)=2, len(b)=3 | ValueError | ValueError raised | ✅ |
| F11 | Effect size 解讀 | 大差異 Cohen's d | "large" | "large" | ✅ |
| F12 | 多組 ANOVA 顯著 | 3 組明顯不同 | p < 0.05 + post-hoc | 符合 | ✅ |
| F13 | Post-hoc 配對數 | 3 groups | 3 pairwise | 3 comparisons | ✅ |
| F14 | 2 groups 無 post-hoc | 2 groups | post_hoc=None | None | ✅ |
| F15 | 多 seed 結果聚合 | 3 runs | blue_accuracy 有 mean/std/CI | 正確聚合 | ✅ |
| F16 | 收斂 epoch 追蹤 | 2 runs converge at epoch 2 | mean=2.0 | mean=2.0 | ✅ |
| F17 | 曲線對齊 | 長度 4 + 長度 3 | 對齊至 3 | 對齊至 3 | ✅ |
| F18 | upper/lower 邊界 | mean ± std | upper=mean+std, lower=mean-std | 正確 | ✅ |
| F19 | 統計報告生成 | 2 groups | Markdown 表格含 ± 和 CI | 正確格式 | ✅ |
| F20 | 新配置 exp6-11 載入 | load_config(6..11) | 全部有 experiment/training/reproducibility | 全部正確 | ✅ |

---

## 整合測試結果

| # | 測試項目 | 結果 | 說明 |
|---|---------|------|------|
| I1 | 現有測試無回歸 | ✅ | 699 passed (含原有 642 + 新增 57) |
| I2 | Trainer seed 條件呼叫 | ✅ | seed=42 呼叫 set_global_seed(42)；seed=None 不呼叫 |
| I3 | ExperimentRunner.run_multi_seed() | ✅ | 正確循環每個 seed 呼叫 run_experiment |
| I4 | 結果檔名含 seed 後綴 | ✅ | 單 seed: `_seed42`、多 seed: `_multiseed` |
| I5 | YAML 配置一致性 | ✅ | 所有 11 個配置均含 reproducibility.seeds = [42,123,456,789,1024] |
| I6 | pyproject.toml pythonpath | ✅ | 新增 `pythonpath = ["."]`，experiments 模組可正確匯入 |

---

## 程式碼品質檢查

### 架構設計

| 項目 | 評估 | 說明 |
|------|------|------|
| Dataclass 結構化輸出 | 良好 | `DescriptiveStats`, `ComparisonResult`, `MultiGroupResult` 都有 `to_dict()` 和格式化方法 |
| 自動統計方法選擇 | 良好 | Shapiro-Wilk 常態性檢定 → 參數/非參數方法 |
| 小樣本處理 | 良好 | n<3 時跳過常態性檢定，預設使用 t-test |
| 邊界處理 | 良好 | 單值 CI=mean、空結果返回空 dict、不足組拋 ValueError |
| seed 控制範圍 | 良好 | 明確記錄 LLM 推理隨機性不受控（合理限制） |

### 潛在注意事項

1. **RuntimeWarning** (scipy CI 計算): `aggregate_multi_seed_results` 中當 n=2 且 std 極小時，scipy 的 `t.interval` 產生 `invalid value encountered in multiply` 警告。不影響結果正確性，但建議未來考慮 suppress 或 handle。
2. **statistical_tests.py 覆蓋率 87%**: 未覆蓋的行主要在 `generate_statistical_report` 的 omnibus test 分支和部分 format 方法。這些是次要路徑，測試充分度可接受。

---

## 修改檔案清單

| 檔案 | 修改類型 | 說明 |
|------|---------|------|
| `src/training/trainer.py` | 修改 | 新增 `set_global_seed()`、`SEED_LIST`、`TrainerConfig.seed` |
| `src/training/__init__.py` | 修改 | 匯出 `set_global_seed`、`SEED_LIST` |
| `experiments/run_experiment.py` | 修改 | 支援 `--seeds`/`--seed`、`run_multi_seed()`、exp 6-11 |
| `experiments/analyze_results.py` | 修改 | 多 seed 載入、繪圖、報告生成 |
| `experiments/analysis/__init__.py` | 新增 | Analysis 子模組 |
| `experiments/analysis/statistical_tests.py` | 新增 | 完整統計分析模組 (7 個公開函數) |
| `experiments/configs/exp1-5_*.yaml` | 修改 | 新增 `reproducibility` 區塊、epochs 200、patience 25 |
| `experiments/configs/exp6-11_*.yaml` | 新增 | 6 個新實驗配置 |
| `tests/conftest.py` | 新增 | 確保 experiments 模組可匯入 |
| `tests/training/test_seed_control.py` | 新增 | Seed 控制測試 (14 tests) |
| `tests/experiments/test_statistical_tests.py` | 新增 | 統計模組測試 (32 tests) |
| `tests/experiments/test_multi_seed_runner.py` | 新增 | 多 seed 執行器測試 (11 tests) |
| `pyproject.toml` | 修改 | 新增 `pythonpath = ["."]` |

---

## 結論

- [x] ✅ **通過，可以推送**
- [ ] ❌ 需要修改後重新測試

所有 18 項驗收標準全部通過。57 個新增測試全部 PASS，699 個全域測試無回歸。統計分析模組覆蓋率 87%。實作品質良好，seed 控制、統計檢定、多 seed 執行器、YAML 配置更新均符合 Issue 要求。
