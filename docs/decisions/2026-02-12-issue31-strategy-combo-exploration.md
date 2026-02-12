# Issue #31: Red Agent 策略組合探索與 H2 假說重新定位

**日期**: 2026-02-12
**狀態**: 已完成
**Issue**: [#31](https://github.com/timwei0801/adversarial-viz-evolution/issues/31)

## 決策摘要

實作 Red Agent 多策略組合探索能力，讓 Red Agent 能一次疊加 2-3 種誤導策略，並透過 Bandit 追蹤組合效能。

## 技術決策

### 1. select() 回傳型別從 MisleadingStrategy 改為 List[MisleadingStrategy]

**原因**: 組合策略需要回傳多個策略物件，每個有自己的 severity 和 parameters。

**影響範圍**: BanditStrategySelector.select() 回傳 List，其他 selector（Rule-based, LLM, RL）維持回傳單一 MisleadingStrategy。RedAgent.generate_misleading_chart() 統一將所有回傳包裝為 list 處理。

### 2. combo_probability 動態調整機制

**方案**: 使用 COMBO_PROBABILITY_SCHEDULE 字典映射 curriculum level -> 機率：
- Level 1-2: 0.1 (10%)
- Level 3-4: 0.3 (30%)
- Level 5: 0.5 (50%)

**原因**: 低 level 應專注學習單一策略效能；高 level 才開始探索組合，這也使得論文可展示「策略複雜度隨訓練自然增長」。

### 3. Manipulator 施加順序

**方案**: 依 MisleaderCategory 排序施加：axis → visual → data → design → cognitive。

**原因**:
- `ChartTypeMismatchManipulator` 會改變 chart_type，破壞後續 axis manipulator
- Axis 修改不影響 visual/design manipulator
- 透過排序確保安全疊加

### 4. SYNERGY_MATRIX 擴充

**變更**: 從原本 5 個 primary type 擴充到 16 個（涵蓋所有 17 個已實作 manipulator，除 CHART_TYPE_MISMATCH）。

**原因**: CHART_TYPE_MISMATCH 改變 chart_type 會破壞大部分其他 manipulator，已加入 CONFLICT_PAIRS 禁止組合。

### 5. CONFLICT_PAIRS 擴充

**變更**: 從 2 組擴充到 9 組，新增：
- CHART_TYPE_MISMATCH 與所有 6 個 axis manipulator 的衝突
- NON_LINEAR_SCALE 與 INCONSISTENT_INTERVALS 的衝突（都修改 scale）

### 6. Combo Key 正規化

**方案**: `_normalize_combo_key()` 函數將 tuple 按 `.value` 字母排序。

**原因**: 確保 (A, B) 和 (B, A) 被視為同一組合，避免重複追蹤。

### 7. MisleadingChart 新增 combo 欄位

**方案**: 新增 `strategy_combo: List[MisleaderType]` 和 `is_combo: bool`，保留原有 `misleader_type` 作為 primary type。

**原因**: 向後相容——所有原有讀取 `misleader_type` 的代碼不受影響。

## 修改的檔案

| 檔案 | 修改內容 |
|------|----------|
| `src/agents/red_agent/bandit_selector.py` | 新增 ComboArmStats、combo_stats、_select_combo()、update_combo()、get_combo_metrics()、checkpoint 支援 |
| `src/agents/red_agent/agent.py` | MisleadingChart 新增 combo 欄位、RedAgentConfig 新增 combo 設定、generate_misleading_chart() 支援多策略、_apply_manipulations() 新方法 |
| `src/agents/red_agent/llm_strategy.py` | SYNERGY_MATRIX 擴充到 16 個類型、CONFLICT_PAIRS 擴充到 9 組 |
| `src/training/trainer.py` | EpisodeResult 新增 combo 欄位、_run_phase1_epoch 傳遞 curriculum_level、wandb 新增 combo 指標 |
| `tests/agents/test_red_agent_combo.py` | 55 個新測試 |
| `tests/agents/test_red_agent_bandit.py` | 適配 select() 回傳 list |
| `tests/training/test_trainer.py` | mock 適配 curriculum_level 參數 |
| `tests/training/test_trainer_ablation.py` | mock 適配 curriculum_level 參數 |

## 測試結果

- **642 passed**, 5 skipped, 0 failed
- 新增 55 個組合策略測試
- 原有 587 個測試全部通過（無回歸）

## 追蹤指標（可在 wandb 中查看）

| 指標 | 說明 |
|------|------|
| `phase1/red_combo_ratio` | 使用組合策略的 episode 比例 |
| `phase1/red_avg_combo_size` | 平均每張圖使用的策略數量 |
| `phase1/red_unique_combos` | 當前 epoch 獨特組合數 |
| `phase1/red_unique_combos_all_time` | 歷史累計獨特組合數 |
| `phase1/red_combo_vs_single_winrate` | 組合 vs 單一策略勝率差 |
| `phase1/red_combo_winrate` | 組合策略勝率 |
| `phase1/red_single_winrate` | 單一策略勝率 |
