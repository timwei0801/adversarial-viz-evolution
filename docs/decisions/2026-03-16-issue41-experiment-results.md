# Issue #41: Server 實驗結果與分析

**日期**: 2026-03-16
**Issue**: #41
**狀態**: 實驗完成，結果已記錄

## 背景

Issue #41 修正了 Phase 1 訓練中 Blue Agent 從未接觸正常圖表的問題，導致：
- Precision 永遠 = 1.0（FP = 0）
- EMA false_positive 自適應路徑從未觸發

修正內容：
- 新增 `negative_sample_ratio = 0.2`（20% 正常圖表注入訓練）
- `phase1_episodes_per_epoch` 50→100（減少 accuracy 震盪）
- `advance_patience` 3→5（避免 curriculum 升級太快）

## 實驗設定

- **Server**: GPU server (`/mnt/nfs/maokao_3/`)
- **LLM**: qwen2.5:14b (text) + llava:13b (vision) via Ollama
- **Seeds**: [42, 123, 456]（3-seed 重複）
- **Max epochs**: 100（patience=25 early stopping）
- **Episodes/epoch**: 100
- **Negative sample ratio**: 0.2
- **執行期間**: 2026-03-12 ~ 2026-03-15（約 3 天）

## 完整實驗結果

### Exp1: Baseline Adversarial Training

| Seed | Epochs | 時長 | Accuracy | Precision | Recall | F1 | Acc (max) |
|------|--------|------|----------|-----------|--------|----|-----------|
| 42 | 31 (ES@30) | 4.8h | 0.600 | 0.603 | 0.800 | 0.688 | 0.660 |
| 123 | 36 (ES@35) | 5.3h | 0.470 | 0.485 | 0.627 | 0.547 | 0.610 |
| 456 | 36 (ES@35) | 5.3h | 0.610 | 0.592 | 0.808 | 0.683 | 0.660 |
| **Avg** | **34.3** | **5.1h** | **0.560** | **0.560** | **0.745** | **0.639** | **0.643** |

### Exp2: Curriculum Learning (with_curriculum)

| Seed | Epochs | 時長 | Accuracy | Precision | Recall | F1 | Acc (max) |
|------|--------|------|----------|-----------|--------|----|-----------|
| 42 | 83 | 12.2h | 0.520 | 0.507 | 0.755 | 0.606 | 0.730 |
| 123 | 47 | 6.9h | 0.550 | 0.548 | 0.769 | 0.640 | 0.700 |
| 456 | 30 | 4.4h | 0.570 | 0.543 | 0.776 | 0.639 | 0.600 |
| **Avg** | **53.3** | **7.8h** | **0.547** | **0.533** | **0.767** | **0.628** | **0.677** |

### Exp2: Without Curriculum (without_curriculum)

| Seed | Epochs | 時長 | Accuracy | Precision | Recall | F1 | Acc (max) |
|------|--------|------|----------|-----------|--------|----|-----------|
| 42 | 65 | 9.6h | 0.570 | 0.554 | 0.804 | 0.656 | 0.670 |
| 123 | 36 | 5.2h | 0.550 | 0.541 | 0.784 | 0.640 | 0.630 |
| 456 | 35 | 5.1h | 0.540 | 0.609 | 0.689 | 0.647 | 0.690 |
| **Avg** | **45.3** | **6.6h** | **0.553** | **0.568** | **0.759** | **0.648** | **0.663** |

### 跨實驗比較

| 實驗 | Avg Accuracy | Avg Precision | Avg Recall | Avg F1 |
|------|-------------|---------------|------------|--------|
| Exp1 baseline | 0.560 | 0.560 | 0.745 | 0.639 |
| Exp2 with_curriculum | 0.547 | 0.533 | 0.767 | 0.628 |
| Exp2 without_curriculum | 0.553 | 0.568 | 0.759 | 0.648 |

## Issue #41 FP 驗證結果

**全部 9 個 seed runs 均 PASS：**
- Precision ≠ 1.0（範圍 0.485 ~ 0.609）
- FP > 0 在所有 runs 中出現
- EMA false_positive 路徑被正常觸發
- 負樣本比例正確注入（~20%）

**結論**：Issue #41 的修正成功解決了虛假指標問題，訓練指標現在是真實可信的。

## 修正前後對比

| 指標 | 修正前 (Issue #14) | 修正後 (Issue #41) |
|------|-------------------|-------------------|
| Precision | 1.000（虛假） | 0.560（真實） |
| FP count | 0（從未測試） | >0（正常觸發） |
| Accuracy | 0.94（膨脹） | 0.56（真實） |
| EMA FP 路徑 | 從未觸發 | 正常運作 |

## 發現的問題

### Blue Agent Accuracy ~56%（接近隨機）

三組實驗的 accuracy 均在 0.54-0.56 範圍，接近隨機猜測的 50%。

**觀察**：
1. **Curriculum 效果不明顯** — with/without curriculum 差異 < 1%，且 curriculum 始終卡在 Level 1
2. **Recall 偏高 (~0.76)** — Blue Agent 傾向判定為「有誤導」，導致 FP 高
3. **Early stopping 觸發早** — 大部分 runs 在 30-36 epochs 就 early stop，best accuracy 未能持續改善
4. **Max accuracy 高於 final** — 部分 seed 的 max accuracy 達 0.73，但無法穩定保持

**可能原因分析**：
1. **LLM 推理能力瓶頸** — qwen2.5:14b 對視覺化誤導的理解力可能不足
2. **訓練信號太弱** — LLM-based agent 無法直接梯度更新，只能透過 EMA 調整 threshold
3. **負樣本多樣性不足** — 負樣本只有簡單 bar chart，不夠多樣
4. **Prompt 設計** — 偵測 prompt 可能需要優化

## 結果檔案

| 檔案 | 說明 |
|------|------|
| `experiments/results/exp1_baseline_seed42_20260312_224111.json` | Exp1 seed=42 |
| `experiments/results/exp1_baseline_seed123_20260313_040056.json` | Exp1 seed=123 |
| `experiments/results/exp1_baseline_seed456_20260313_091900.json` | Exp1 seed=456 |
| `experiments/results/exp2_curriculum_with_curriculum_seed42_20260313_213034.json` | Exp2 with seed=42 |
| `experiments/results/exp2_curriculum_with_curriculum_seed123_20260314_042504.json` | Exp2 with seed=123 |
| `experiments/results/exp2_curriculum_with_curriculum_seed456_20260314_084754.json` | Exp2 with seed=456 |
| `experiments/results/exp2_curriculum_without_curriculum_seed42_20260314_182414.json` | Exp2 without seed=42 |
| `experiments/results/exp2_curriculum_without_curriculum_seed123_20260314_233827.json` | Exp2 without seed=123 |
| `experiments/results/exp2_curriculum_without_curriculum_seed456_20260315_044314.json` | Exp2 without seed=456 |

## 下一步建議

1. **開新 issue** 處理 Blue Agent accuracy 問題
2. 考慮更強的 LLM（如 Claude API）或更好的 prompt engineering
3. 增加負樣本多樣性（不同圖表類型）
4. 考慮更直接的學習機制（如 fine-tuning 而非 EMA threshold）
5. HTP Benchmark 外部評估（已準備好，待執行）
