# Issue #30 測試報告：Blue Agent 偵測模式 Ablation Study 支援

- **日期**: 2026-02-12
- **Issue**: #30
- **測試人員**: QA (獨立驗證)
- **測試結果**: 功能性通過，有 1 個非阻擋性問題

---

## 🎯 目標達成測試

| 驗收標準 | 測試結果 | 說明 |
|---------|---------|------|
| Trainer 可根據 `blue_detection_mode` 設定控制 Blue Agent 的偵測模式 | ✅ | `TrainerConfig.blue_detection_mode` 欄位已新增，`_get_detection_mode()` + `_call_blue_detect()` helper 正確過濾參數，`_run_phase1_epoch()` 和 `_evaluate_phase1()` 均已使用新 helper |
| 三種 mode 下訓練都能正常完成 | ✅ | `TestAblationIntegration` 3 個整合測試驗證 visual_only/config_aware/comprehensive 均可完成完整 Phase 1 訓練 |
| 實驗配置可正確載入 detection_mode | ⚠️ | YAML 配置正確載入並解析（`TestExperimentConfigParsing` 4 測試通過），但 CLI (`run_experiment.py`) 的 `--exp` 參數 choices 僅允許 1-4，且 `exp_configs` 字典未包含 exp 5，無法透過 CLI 執行 `--exp 5` |
| 既有測試不受影響 | ✅ | 587 passed, 5 skipped, 0 failed（全部測試通過） |

---

## 單元測試結果

- **總測試數**: 592 collected
- **通過**: 587
- **失敗**: 0
- **跳過**: 5
- **執行時間**: ~275s (4:35)

### 新增測試（23 tests, 2.32s）

| 測試類別 | 數量 | 結果 |
|---------|------|------|
| TestTrainerConfigDetectionMode | 4 | ✅ 全通過 |
| TestGetDetectionMode | 4 | ✅ 全通過 |
| TestCallBlueDetect | 3 | ✅ 全通過 |
| TestPhase1DetectionMode | 4 | ✅ 全通過 |
| TestPhase1EvaluationMode | 1 | ✅ 全通過 |
| TestAblationIntegration | 3 | ✅ 全通過 |
| TestExperimentConfigParsing | 4 | ✅ 全通過 |

---

## 功能測試結果

| 測試項目 | 輸入 | 預期結果 | 實際結果 | 狀態 |
|---------|------|---------|---------|------|
| TrainerConfig 預設值 | 無參數 | `blue_detection_mode == "comprehensive"` | comprehensive | ✅ |
| visual_only 模式參數過濾 | mode="visual_only" | detect() 只收到 chart_image, mode | 正確，無 config/data | ✅ |
| config_aware 模式參數過濾 | mode="config_aware" | detect() 收到 chart_image + chart_config, mode | 正確，無 data | ✅ |
| comprehensive 模式參數過濾 | mode="comprehensive" | detect() 收到全部參數 | 正確 | ✅ |
| 未知模式 fallback | mode="unknown_mode" | `_get_detection_mode()` 回傳 None | None，走自動偵測 | ✅ |
| epoch metrics 記錄 | mode="visual_only" | metrics 包含 `blue_detection_mode` 欄位 | 正確記錄 | ✅ |
| evaluate 也使用配置的 mode | mode="config_aware" | 評估呼叫使用 CONFIG_AWARE | 正確 | ✅ |
| YAML variant 合併 | variant="visual_only" | `training.blue_detection_mode` 覆蓋為 visual_only | 正確覆蓋 | ✅ |
| CLI `--exp 5` | `--exp 5` | 能執行 exp 5 | argparse 拒絕，choices 僅 [1,2,3,4] | ❌ |

---

## 發現的問題

### 問題 1：`run_experiment.py` 不支援 `--exp 5`（非阻擋性）

**嚴重度**: Medium（不阻擋核心功能，但影響實驗執行流程）

**描述**:
1. `ExperimentRunner.exp_configs` 字典（run_experiment.py:79-84）只包含 exp 1-4，缺少 `5: "exp5_ablation_mode.yaml"`
2. CLI 的 `argparse choices=[1, 2, 3, 4]`（run_experiment.py:614）不允許 `--exp 5`

**影響**:
- 無法透過 `python run_experiment.py --exp 5 --variant visual_only` 執行 ablation 實驗
- YAML 配置本身正確，`create_trainer_config()` 的 variant 合併邏輯也正確
- 程式化呼叫 `ExperimentRunner` 可繞過 CLI 限制，但不方便

**建議修復**:
```python
# run_experiment.py:79-84
self.exp_configs = {
    1: "exp1_baseline.yaml",
    2: "exp2_curriculum.yaml",
    3: "exp3_llm_comparison.yaml",
    4: "exp4_hyperparam.yaml",
    5: "exp5_ablation_mode.yaml",  # 新增
}

# run_experiment.py:614
choices=[1, 2, 3, 4, 5],  # 新增 5
```

---

## 程式碼品質檢查

| 檢查項目 | 結果 | 說明 |
|---------|------|------|
| Helper 方法抽取 | ✅ | `_get_detection_mode()` + `_call_blue_detect()` 避免重複邏輯 |
| 雙重保險設計 | ✅ | 不傳參數 + 顯式傳 mode，防止走錯分支 |
| 向後相容 | ✅ | 預設 comprehensive，與修改前行為一致 |
| 未知模式 fallback | ✅ | 回傳 None 時走原始自動偵測邏輯 |
| metrics 記錄 | ✅ | `blue_detection_mode` 寫入 epoch metrics |

---

## 結論

- [x] ✅ 核心功能通過，可以推送
- [ ] ❌ ~~需要修改後重新測試~~

**備註**：`run_experiment.py` 的 CLI 不支援 `--exp 5` 是一個非阻擋性問題。核心的 Trainer 偵測模式控制功能完整且正確，三種 mode 下訓練均能正常完成，既有 587 個測試全部通過。建議在推送前順便修復 CLI 支援，但不影響合併判定。
