# Issue #31 測試報告: Strategy Combo Exploration

**日期**: 2026-02-12
**測試工程師**: QA (Claude Code)
**測試環境**: Python 3.10.19, pytest 9.0.2, macOS Darwin 25.3.0

---

## 🎯 目標達成測試

| # | 驗收標準 | 測試結果 | 說明 |
|---|---------|---------|------|
| 1 | 擴展 BanditStrategySelector 支援組合統計追蹤 | ✅ | ComboArmStats、combo_stats dict、update_combo()、get_combo_metrics() 全部實作，55 個新測試覆蓋 |
| 2 | select() 回傳 List[MisleaderType] 而非單一類型 | ✅ | BanditStrategySelector.select() 回傳 List[MisleadingStrategy]；其他 selector（RuleBased, LLM, RL）維持單一物件回傳，RedAgent 統一包裝為 list |
| 3 | 實作 _select_combo() 利用 StrategyCombinator.SYNERGY_MATRIX | ✅ | _select_combo() 正確查詢 SYNERGY_MATRIX 找增效夥伴，並用 UCB1 選最佳配對。fallback 到 validate_combination() 過濾的隨機候選 |
| 4 | combo_probability 隨 curriculum level 動態調整 | ✅ | COMBO_PROBABILITY_SCHEDULE: L1=0.1, L2=0.1, L3=0.3, L4=0.3, L5=0.5。支援固定值覆蓋和 DEFAULT_COMBO_PROBABILITY=0.2 fallback |
| 5 | RedAgent.generate_misleading_chart() 支援多策略施加 | ✅ | _apply_manipulations() 按 category 排序後依序施加，記錄每個 manipulation 結果。combo 欄位正確填入 MisleadingChart |
| 6 | Manipulator apply() 可安全疊加 | ✅ | 施加順序 axis→visual→data→design→cognitive 透過 _CATEGORY_ORDER 保證。CONFLICT_PAIRS 9 組避免衝突組合 |
| 7 | SYNERGY_MATRIX 擴充至 16 個類型 | ✅ | 涵蓋全部 17 個已實作 manipulator 中的 16 個，排除 CHART_TYPE_MISMATCH（有明確註解說明） |
| 8 | CONFLICT_PAIRS 擴充至 9 組 | ✅ | 新增 CHART_TYPE_MISMATCH × 6 axis + NON_LINEAR_SCALE × INCONSISTENT_INTERVALS 衝突 |
| 9 | Trainer 記錄 combo 策略列表 | ✅ | EpisodeResult 新增 strategy_combo/is_combo 欄位，_run_phase1_epoch 正確填充 |
| 10 | wandb 追蹤 combo 指標 | ✅ | 7 個指標: combo_ratio, avg_combo_size, unique_combos, unique_combos_all_time, combo_vs_single_winrate, combo_winrate, single_winrate |
| 11 | curriculum_level 傳遞完整 | ✅ | Trainer → RedAgent.generate_misleading_chart() → BanditStrategySelector.select() 完整傳遞 |
| 12 | Checkpoint save/load 支援 combo | ✅ | get_state() 包含 combo_stats, enable_combo, max_combo_size；load_state() 正確還原 |
| 13 | 組合 key 正規化 ((A,B)==(B,A)) | ✅ | _normalize_combo_key() 按 .value 字母排序，確保順序無關 |

---

## 單元測試結果

| 項目 | 數值 |
|------|------|
| 總測試數 | 642 |
| 通過 | 642 |
| 失敗 | 0 |
| 跳過 | 5（均為既有測試，與本 Issue 無關） |
| **新增測試** | **55** (tests/agents/test_red_agent_combo.py) |
| 原有測試 | 587 — **全數通過，無回歸** |

### 覆蓋率（修改的檔案）

| 檔案 | 覆蓋率 | 備註 |
|------|--------|------|
| `src/agents/red_agent/bandit_selector.py` | 86.50% | 主要未覆蓋：三策略組合的第三策略選擇路徑（隨機性高） |
| `src/agents/red_agent/agent.py` | 81.80% | 主要未覆蓋：LLM/RL selector 路徑 |
| `src/agents/red_agent/llm_strategy.py` | 81.63% | 主要未覆蓋：LLM 呼叫路徑（需 mock） |
| `src/training/trainer.py` | 60.70% | 主要未覆蓋：Phase 2、wandb 實際連線、完整訓練流程 |

### 跳過的 5 個測試（既有，非本 Issue）

| 測試 | 原因 |
|------|------|
| `test_zoomed_in_axis_exaggerates_small_changes` | Blue Agent 資料分析測試 |
| `test_outliers_affecting_mean` | Blue Agent 資料分析測試 |
| `test_missing_normalization_for_geographic_data` | Blue Agent 資料分析測試 |
| `test_visual_ratio_exaggeration` | Blue Agent 資料分析測試 |
| `test_save_and_load_parquet` | Parquet 套件缺失 |

---

## 功能測試結果

| # | 測試項目 | 輸入 | 預期結果 | 實際結果 | 狀態 |
|---|---------|------|---------|---------|------|
| 1 | combo_probability Level 1 | curriculum_level=1 | 0.1 | 0.1 | ✅ |
| 2 | combo_probability Level 5 | curriculum_level=5 | 0.5 | 0.5 | ✅ |
| 3 | combo_probability None | curriculum_level=None | 0.2 (default) | 0.2 | ✅ |
| 4 | combo_probability 無效 level | curriculum_level=99 | 0.2 (default) | 0.2 | ✅ |
| 5 | 固定機率覆蓋排程 | combo_probability=0.42 | 所有 level 回傳 0.42 | 0.42 | ✅ |
| 6 | SYNERGY_MATRIX 數量 | 讀取 SYNERGY_MATRIX | 16 個 key | 16 | ✅ |
| 7 | CHART_TYPE_MISMATCH 排除 | 讀取 SYNERGY_MATRIX | 不含 CHART_TYPE_MISMATCH | 不含 | ✅ |
| 8 | CONFLICT_PAIRS 數量 | 讀取 CONFLICT_PAIRS | 9 組 | 9 | ✅ |
| 9 | Synergy-Conflict 不重疊 | 遍歷所有 synergy pair | 全部通過 validate_combination | 通過 | ✅ |
| 10 | Combo key 正規化 | (A,B) vs (B,A) | 相等 | 相等 | ✅ |
| 11 | update_combo 累計 | 3 次更新 (2 成功) | total=3, success=2, rate=2/3 | 正確 | ✅ |
| 12 | Checkpoint roundtrip | save → load | combo_stats 完整還原 | 還原正確 | ✅ |
| 13 | RedAgent combo 生成 | 30 次 combo_probability=1.0 | 至少產出 1 個 combo | 30/30 combo | ✅ |
| 14 | Rule-based 不受影響 | strategy_mode=rule_based | is_combo=False, len=1 | 正確 | ✅ |
| 15 | max_combo_size=2 限制 | 20 次生成 | len(combo) ≤ 2 | 全部 ≤ 2 | ✅ |
| 16 | MisleadingChart.to_dict() | 序列化 combo | 含 strategy_combo, is_combo | 正確 | ✅ |
| 17 | EpisodeResult 向後相容 | 不傳 combo 欄位 | defaults: [], False | 正確 | ✅ |
| 18 | 施加順序 axis < design | [COLOR, TRUNCATED] | truncated 先於 color | 正確 | ✅ |

---

## 整合測試結果

| 測試項目 | 結果 | 說明 |
|---------|------|------|
| Red Agent Bandit 原有測試 | ✅ | 12 個原有 bandit 測試全數通過，select() 回傳 list 適配完成 |
| Trainer 整合測試 | ✅ | mock_generate 接受 curriculum_level 參數，所有 trainer 測試通過 |
| Ablation Study 測試 | ✅ | mock 適配完成，15 個 ablation 測試全數通過 |
| Blue Agent 測試 | ✅ | 167 個測試全數通過，不受 combo 修改影響 |
| Learning Mechanism 測試 | ✅ | 10 個學習機制測試通過，bandit + EMA 組合正常 |
| Generator/Evaluation 測試 | ✅ | 無修改，全數通過 |

---

## 新增測試清單 (tests/agents/test_red_agent_combo.py — 55 tests)

### ComboArmStats (3)
- `test_default_values` — 預設值驗證
- `test_success_rate_zero_total` — 零除保護
- `test_success_rate_calculation` — 成功率計算

### NormalizeComboKey (3)
- `test_two_types_sorted` — 兩元素排序正規化
- `test_three_types_sorted` — 三元素排序正規化
- `test_same_type_preserved` — 單元素保持不變

### ComboProbability (7)
- `test_schedule_level_1/3/5` — 各 level 機率正確
- `test_no_curriculum_level_uses_default` — None → DEFAULT
- `test_unknown_level_uses_default` — 99 → DEFAULT
- `test_fixed_probability_overrides_schedule` — 固定值覆蓋
- `test_probability_increases_with_level` — 遞增驗證

### ComboSelection (6)
- `test_select_returns_list` — 回傳型別
- `test_combo_disabled_returns_single` — 停用 combo
- `test_combo_selected_when_probability_met` — 觸發 combo
- `test_combo_not_selected_with_single_applicable` — 不足 2 型別
- `test_combo_has_is_combo_flag` — is_combo 旗標
- `test_combo_max_size_respected` — 大小限制

### ConflictPairValidation (6)
- `test_truncated_inverted_conflict` — 軸衝突
- `test_3d_aspect_conflict` — 視覺衝突
- `test_chart_type_mismatch_conflicts_with_axis` — 圖表類型×6 axis
- `test_valid_combination_passes` — 合法組合
- `test_empty_combination_valid` — 空組合
- `test_single_strategy_valid` — 單策略

### SynergyMatrixCoverage (4)
- `test_axis/visual/design_manipulators_in_matrix` — 類型覆蓋
- `test_synergy_pairs_are_not_conflict_pairs` — 無重疊

### ComboUpdate (5)
- `test_update_combo_creates_stats` — 建立統計
- `test_update_combo_also_updates_individuals` — 同時更新個別
- `test_update_combo_failure` — 失敗追蹤
- `test_update_combo_multiple_times` — 累計
- `test_update_combo_order_independent` — 順序無關

### EpochMetrics (4)
- `test_initial_metrics` — 初始值
- `test_metrics_after_selections` — 選擇後指標
- `test_reset_epoch_metrics` — 重設
- `test_combo_vs_single_winrate` — 勝率差

### ComboCheckpoint (3)
- `test_save/load/roundtrip` — 存取循環

### ComboDistribution (2)
- `test_empty/after_updates` — 分布報告

### RedAgentComboIntegration (6)
- `test_misleading_chart_has_combo_fields` — 欄位存在
- `test_combo_disabled_produces_single` — 停用相容
- `test_update_combo_feeds_bandit` — 回饋正確
- `test_to_dict_includes_combo` — 序列化
- `test_curriculum_level_passed_through` — 參數傳遞
- `test_rule_based_mode_returns_single_strategy` — 模式相容

### MultiStrategyApplication (3)
- `test_single_strategy_applied` — 單策略施加
- `test_combo_application_details` — 組合施加詳細
- `test_manipulation_order_axis_before_visual` — 施加順序

### EpisodeResultCombo (3)
- `test_default_values` — 向後相容
- `test_combo_values` — combo 值
- `test_to_dict_includes_combo` — 序列化

---

## 已修改測試（向後相容修復）

| 測試檔案 | 修改內容 |
|----------|----------|
| `tests/agents/test_red_agent_bandit.py` | `test_untried_strategy_selected_first` 適配 select() 回傳 list |
| `tests/training/test_trainer.py` | mock_generate 接受 curriculum_level 參數 |
| `tests/training/test_trainer_ablation.py` | mock_generate 接受 curriculum_level 參數 |

---

## 發現的問題

**無阻擋性問題。** 以下為觀察事項（不影響驗收）：

1. **三策略組合覆蓋率較低**：`_select_combo()` 中 `max_combo_size >= 3 and random.random() < 0.3` 的第三策略選擇路徑因高度隨機性較難被測試覆蓋（bandit_selector.py:257-275）。此路徑邏輯簡單，風險低。

2. **combo_probability 上限**：Issue 中建議上限 0.5，程式碼未硬性限制，但 COMBO_PROBABILITY_SCHEDULE 最高值為 0.5，且 `_fixed_combo_probability` 允許任意值。如需強制限制可加 `min(value, 0.5)` 保護。

---

## 結論

- [x] ✅ **通過，可以推送**

### 摘要

- **642 tests passed**, 5 skipped (既有), 0 failed
- **55 個新增測試** 涵蓋 combo 選擇、衝突驗證、指標追蹤、Checkpoint、整合等
- **13 項驗收標準全數達成**
- **18 項功能測試全數通過**（含邊界條件、錯誤處理、向後相容）
- **原有 587 個測試無回歸**
- 修改的 4 個核心檔案覆蓋率均在 60-87% 之間，關鍵邏輯路徑充分覆蓋
