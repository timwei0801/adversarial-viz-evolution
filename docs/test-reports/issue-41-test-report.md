# Issue #41 Test Report

**日期**: 2026-03-12
**測試環境**: macOS (本機開發)

## 測試結果摘要

| 類別 | 數量 | 結果 |
|------|------|------|
| 新增測試 | 7 | 全部通過 |
| 全部測試 | 903 | 903 passed, 10 skipped, 0 failed |
| Regression | 0 | 無 |

## 新增測試清單

### TestNegativeSamples (7 tests)

| 測試 | 說明 | 結果 |
|------|------|------|
| test_negative_sample_ratio_config | 驗證預設值 0.2 和自定義值 | PASSED |
| test_negative_sample_ratio_zero | ratio=0 關閉負樣本（向後相容） | PASSED |
| test_negative_samples_produce_tn_or_fp | ratio=1.0 時只產生 TN/FP，不產生 TP/FN | PASSED |
| test_negative_samples_blue_always_detects_gets_fp | Blue 永遠偵測 → 全部 FP | PASSED |
| test_negative_samples_blue_never_detects_gets_tn | Blue 從不偵測 → 全部 TN | PASSED |
| test_negative_samples_no_red_agent_update | 負樣本不更新 Red Agent | PASSED |
| test_mixed_positive_negative_samples | 驗證 blue_f1 和 negative_sample_ratio 出現在 metrics | PASSED |

## 修改的既有測試

| 測試 | 修改 | 結果 |
|------|------|------|
| test_default_values (test_trainer.py) | episodes_per_epoch 50→100 | PASSED |
| test_default_values (test_curriculum.py) | advance_patience 3→5 | PASSED |

## 待 Server 驗證

- [ ] 訓練中 TN > 0 和 FP > 0
- [ ] EMA false_positive 路徑被觸發
- [ ] HTP Benchmark 評估 Precision ≠ 1.0
- [ ] accuracy 曲線震盪是否減少
