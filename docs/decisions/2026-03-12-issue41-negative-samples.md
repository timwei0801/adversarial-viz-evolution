# Issue #41: Phase 1 訓練修正 — 負樣本與實驗參數調整

**日期**: 2026-03-12
**Issue**: #41
**狀態**: 完成（server 實驗已完成，結果見 2026-03-16-issue41-experiment-results.md）

## 背景

Phase 1 訓練與評估存在結構性問題：Blue Agent 只訓練過偵測誤導圖表（正樣本），從未見過正常圖表（負樣本），導致 Precision 永遠 = 1.0（FP = 0），且 EMA 自適應的 false_positive 路徑從未被觸發。

## 技術決策

### 1. 負樣本注入策略

**方案選擇**：在 `_run_phase1_epoch` 的 episode 迴圈中，以 `negative_sample_ratio` 機率生成正常圖表，而非透過 Red Agent 生成誤導圖表。

**設計決策**：
- 使用 `random.random() < negative_sample_ratio` 決定正負樣本
- 負樣本使用已有的 `_create_baseline_chart()` 生成正常 bar chart
- 負樣本 episode 中 **不更新 Red Agent**（Red Agent 未參與）
- 負樣本 episode 的 `misleader_type` 設為 `"none"`，severity 設為 0.0
- 預設 `negative_sample_ratio = 0.2`（20%）

**不選擇的方案**：
- 使用外部 HTP 數據集作為訓練負樣本 — 引入外部依賴，且 `_create_baseline_chart` 已足夠
- 在 Red Agent 中加入「不修改」模式 — 改動範圍大，且語義不清

### 2. 實驗參數調整

| 參數 | 原值 | 新值 | 原因 |
|------|------|------|------|
| `phase1_episodes_per_epoch` | 50 | 100 | 減少 accuracy 曲線震盪 |
| `advance_patience` | 3 | 5 | 避免 curriculum 升級太快（20 epochs 就到 Level 5） |
| `negative_sample_ratio` | (新增) | 0.2 | 20% 負樣本比例 |

### 3. 外部 Benchmark 負樣本

在 `run_benchmark_eval.py` 新增 HTP dataset 支援：
- 新增 `--datasets htp` 選項和 `--htp-samples` 參數
- HTP 提供 92,522 筆正常圖表，用於評估 Blue Agent 的 FP rate
- 預設加載 500 筆

## 檔案變更

### 修改
| 檔案 | 修改內容 |
|------|----------|
| `src/training/trainer.py` | TrainerConfig 新增 negative_sample_ratio；_run_phase1_epoch 加入負樣本邏輯；metrics 新增 blue_f1 和 negative_sample_ratio |
| `src/training/curriculum.py` | advance_patience 3→5 |
| `experiments/run_benchmark_eval.py` | 新增 HTP dataset 支援 |
| `tests/training/test_trainer.py` | 新增 7 個負樣本測試；更新預設值斷言 |
| `tests/training/test_curriculum.py` | 更新 advance_patience 預設值斷言 |

## 測試結果

- 新增測試：7 個（TestNegativeSamples 類別）
- 全部測試：903 passed, 10 skipped, 0 failed
- 無 regression

## Server 端執行結果

已於 2026-03-12 ~ 2026-03-15 在 GPU server 完成全部實驗：
1. ✅ 重跑 exp1 baseline × 3 seeds + exp2 curriculum × 2 variants × 3 seeds
2. ⬜ 外部 Benchmark 評估（HTP 數據已準備，待執行）
3. ✅ EMA false_positive 路徑正常觸發
4. ✅ 實驗報告已更新（見 2026-03-16-issue41-experiment-results.md）

## 對論文的支撐

- 修正後的 Precision 和 F1 指標才是真實可信的
- 負樣本訓練讓 Blue Agent 具備「不誤報」能力，支撐 RQ2 的完整性
- EMA 兩條路徑均運作，自適應機制的論文敘述才成立
