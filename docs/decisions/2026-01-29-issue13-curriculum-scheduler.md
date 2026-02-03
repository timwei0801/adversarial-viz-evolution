# 技術決策記錄：課程學習排程器設計

## 基本資訊
- **Issue**: #13 [M3] 實作課程學習排程器
- **日期**: 2026-01-29
- **狀態**: 已完成

## 背景

對抗訓練中，Blue Agent 需要漸進式學習偵測誤導技術。如果一開始就面對最難的誤導類型（如 cherry picking、context omission），Blue Agent 可能無法學到有效的偵測策略。

課程學習（Curriculum Learning）讓訓練從簡單開始，逐步增加難度，這在深度學習文獻中已被證明能提升訓練效率和最終效能。

## 決策

### 1. 難度等級設計

採用 5 級漸進式難度系統：

| Level | 誤導類型數量 | 目標準確率 | 代表類型 |
|-------|-------------|-----------|---------|
| 1 | 3 | 90% | Missing axis labels, 3D distortion, Truncated axis |
| 2 | 6 | 80% | Inverted axis, Aspect ratio, Non-linear scale |
| 3 | 6 | 70% | Inconsistent intervals, Perspective distortion, Misrepresentation |
| 4 | 6 | 60% | Dual axis manipulation, Area size manipulation, Concealed uncertainty |
| 5 | 7 | 50% | Cherry picking, Outlier hiding, Context omission, Correlation/causation |

**理由**：
- Level 1-2 的誤導類型主要是視覺上明顯的錯誤，Blue Agent 可以從圖像特徵快速學習
- Level 3-4 需要結合配置分析和數據驗證
- Level 5 需要領域知識和上下文理解，是最具挑戰性的

### 2. 升級/降級機制

採用 patience-based 機制：

```
升級條件：
- 連續 N 個 epoch 達到目標準確率（advance_patience = 3）
- 已在當前 level 待滿最少 epoch 數（min_epochs_per_level = 5）

降級條件：
- 連續 M 個 epoch 低於回退閾值（regress_patience = 2）
- 已在當前 level 待滿最少 epoch 數（min_epochs_before_regression = 3）
```

**理由**：
- patience 機制避免因單次波動就升降級
- 降級閾值比升級閾值更寬鬆，避免頻繁震盪
- Level 1 無法再降級（已是最簡單）

### 3. AdaptiveCurriculumScheduler 設計

在基礎 `CurriculumScheduler` 之上，實作 `AdaptiveCurriculumScheduler`：

- 追蹤滑動窗口內的表現統計（mean, std, trend）
- 根據表現穩定性和趨勢調整建議等級
- 穩定且上升趨勢 → 嘗試更難等級
- 不穩定或下降趨勢 → 維持或降低等級

**理由**：
- 適應性調整能更精確地匹配 Blue Agent 的學習狀態
- 考慮表現趨勢而非僅看絕對數值

### 4. 進度追蹤機制

`LevelProgress` dataclass 追蹤每個等級的：
- 總 epoch 數
- 準確率歷史
- 最佳準確率
- 訪問次數（支援重複進入同一 level）
- 進入/離開時間戳

**理由**：
- 詳細記錄有助於分析訓練動態
- 支援生成人類可讀的進度報告
- 為論文提供實驗數據

## 與 Trainer 整合

`AdversarialTrainer` 現在：
1. 每個 epoch 結束後呼叫 `curriculum.update()`
2. 記錄 level transition 到訓練日誌
3. 在 wandb 中追蹤 curriculum level
4. 訓練結束時輸出完整的 curriculum progress report

## 考慮過的替代方案

### 替代方案 1：固定 epoch 進階
每 N 個 epoch 固定升級一次，不考慮表現。

**未採用原因**：
- 無法適應不同 Blue Agent 的學習速度
- 可能過早面對過難的類型

### 替代方案 2：完全自適應（無固定閾值）
完全根據相對表現動態調整。

**未採用原因**：
- 缺乏明確的目標導向
- 難以評估「進步」
- Issue #13 明確要求每個 level 有目標準確率

## 測試結果

- 36 個單元測試全部通過
- 課程模組測試覆蓋率：91.51%
- 與 trainer 整合測試（68 個測試）全部通過

## 影響

### 正面影響
- Blue Agent 訓練更穩定
- 避免過早面對困難誤導類型
- 提供詳細的訓練進度追蹤

### 潛在風險
- 課程設計可能需要根據實際訓練結果調整閾值
- 回退機制可能導致長時間停留在低 level（需要監控）

## 後續工作

- Issue #14：整合課程機制到獎勵計算
- 根據實際訓練結果調整閾值參數
- 考慮加入「困難類型強化訓練」機制
