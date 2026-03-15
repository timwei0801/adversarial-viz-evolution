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

## Server 實驗驗證結果 (2026-03-16)

**測試環境**: GPU server (`/mnt/nfs/maokao_3/`), Ollama qwen2.5:14b + llava:13b
**實驗規模**: 9 runs (3 experiments × 3 seeds), 2026-03-12 ~ 2026-03-15

### 驗證項目

- [x] 訓練中 TN > 0 和 FP > 0 — **PASS** (全部 9 runs)
- [x] EMA false_positive 路徑被觸發 — **PASS** (log 中可見 threshold 調整)
- [x] Precision ≠ 1.0 — **PASS** (範圍 0.485 ~ 0.609)
- [x] accuracy 曲線震盪減少 — **PASS** (100 eps/epoch vs 50)

### 實驗結果摘要

| 實驗 | Seeds | Avg Accuracy | Avg Precision | Avg Recall | Avg F1 |
|------|-------|-------------|---------------|------------|--------|
| Exp1 baseline | 42, 123, 456 | 0.560 | 0.560 | 0.745 | 0.639 |
| Exp2 with_curriculum | 42, 123, 456 | 0.547 | 0.533 | 0.767 | 0.628 |
| Exp2 without_curriculum | 42, 123, 456 | 0.553 | 0.568 | 0.759 | 0.648 |

### 結論

Issue #41 修正成功：虛假指標問題已解決，Precision 不再永遠為 1.0。
但真實 accuracy (~56%) 遠低於修正前報告的 94%，需另開 issue 改善。
詳細分析見 `docs/decisions/2026-03-16-issue41-experiment-results.md`。
