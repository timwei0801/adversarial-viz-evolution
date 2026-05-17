# 後端開發日誌: v10 改動 A — Action Vocabulary Expansion

## 基本資訊

- **開發日期**: 2026-05-12
- **關聯分支**: feature/backend
- **對應設計**: docs/decisions/2026-05-12-issue-v10-action-vocab-expansion.html (§3 改動 A + §3 改動 C prompt)
- **依賴分支**: feature/vl7b-adversarial (建立 base)

---

## 實作摘要

### 完成的功能

- 在 `ALLOWED_FIELDS` 開放 4 個新欄位（改動 A）
- 加入 `VALID_CHART_TYPES` 集合做 chart_type 值的白名單驗證
- 新增 `CONFIG_MANIPULATOR_FIELD_NAMES` 集合（區分 data-mutation 路徑和 config-mutation 路徑）
- 更新 `DATA_FIELD_RANGES` 加入 3 個新欄位的範圍
- 新增 `_apply_chart_type_field` classmethod
- 新增 `_apply_config_manipulator_field` classmethod
- 更新 `apply_modifications` 加入 chart_type 和 config-manipulator routing
- 更新 `FREEFORM_MANIPULATION_PROMPT` 的「Available Fields」段
- 更新 observability counter 計入新欄位
- 撰寫 `tests/test_v10_action_vocab.py` (50 個測試，全部通過)
- 更新 `tests/agents/test_freeform_manipulator.py` 3 處（反映 chart_type 現在合法）

### 改動的檔案

```
src/agents/red_agent/freeform_manipulator.py        (主要改動)
tests/test_v10_action_vocab.py                      (新增)
tests/agents/test_freeform_manipulator.py           (3 處 existing test 更新)
docs/dev-logs/2026-05-12-v10-changeset-A.md         (本日誌)
```

---

## 新增欄位明細

### 1. `chart_type` (str)

**型別**: `(str,)`
**合法值**: VALID_CHART_TYPES 集合（bar/grouped_bar/stacked_bar/line/area/scatter/bubble/pie/donut/histogram）
**routing**: 特殊路徑 `_apply_chart_type_field`（不走 `_apply_field_set`）
**設計理由**:
- `ChartTypeMismatchManipulator.validate()` 只接受 INAPPROPRIATE_MAPPINGS 裡的來源 type，如果走 manipulator 選目標 type，會因 validate() 失敗而 skip LLM 提議的 type。
- LLM 直接選目標 type（action vocab 擴展的核心），我們只借用 pie/donut 的 axis 清除 side effect。
- 改成 pie/donut 時清除 x_axis/y_axis（照 ChartTypeMismatchManipulator 行為）。

**Severity**: 不適用（離散選擇，無 severity 映射）。

### 2. `data.dual_axis_scale_ratio` (int, float)

**範圍**: [1.0, 11.0]
**routing**: `_apply_config_manipulator_field` → `DualAxisManipulator`
**Severity mapping 方向**: 直接 (proportional)
- scale_ratio=1.0 → proportional=0.0 → severity=low → scale_factor~1x (mild)
- scale_ratio=11.0 → proportional=1.0 → severity=high → scale_factor~11x (most exaggerated)
- 理由：高值 = 更誇張的雙軸縮放 = 高 severity，與 `baseline_shift_ratio` 方向相同

**validate 條件**: 需要 chart_type 在 ["line","bar","area"] 且 data 有 ≥2 個 numeric column；不滿足則 skip（靜默 log）。

### 3. `data.area_scale_exponent` (int, float)

**範圍**: [1.0, 3.0]
**routing**: `_apply_config_manipulator_field` → `AreaSizeManipulator`
**Severity mapping 方向**: 直接 (proportional)
- exponent=1.0 → severity~0.0 → "linear_radius" (slight distortion)
- exponent=3.0 → severity~1.0 → "radius" (quadratic exaggeration)
- 理由：高值 = 更誇張的面積縮放 = 高 severity

**validate 條件**: 需要 chart_type 在 ["bubble","scatter","pie","treemap"]；bubble/scatter 還需要 config.size_field。

### 4. `data.bubble_scale_exponent` (int, float)

**範圍**: [1.0, 3.0]
**routing**: `_apply_config_manipulator_field` → `BubbleSizeScalingManipulator`
**Severity mapping 方向**: 直接 (proportional)
- exponent=1.0 → severity~0.0 → size_multiplier~1x (mild)
- exponent=3.0 → severity~1.0 → size_multiplier~3x (aggressive)
- 理由：高值 = 更誇張的泡泡縮放 = 高 severity

**validate 條件**: 需要 chart_type 在 ["bubble","scatter"] 且 config.size_field 存在。

---

## 關鍵設計決策

### DATA_FIELD_NAMES vs CONFIG_MANIPULATOR_FIELD_NAMES 分開的理由

原本考慮把 3 個新 data.* 欄位也放進 `DATA_FIELD_NAMES`，讓它們走 `_apply_data_field` routing。但問題是：

- `_apply_data_field` 的語意是「回傳可能被修改的 DataFrame」
- `DualAxisManipulator` / `AreaSizeManipulator` / `BubbleSizeScalingManipulator` 改的是 `ChartConfig`（config.y_axis_secondary / config.options），不是 DataFrame
- 如果走 data field path，`apply_with_data()` 回傳的 `new_data is data`（因為這些 manipulator 不 override `apply_with_data`），`data_was_modified` 永遠 False，config 的改動也因為 `apply_with_data` 回傳新 config 而未被 propagate 回 `modified`

解法：新建 `CONFIG_MANIPULATOR_FIELD_NAMES` 和 `_apply_config_manipulator_field`，後者直接 mutate 傳入的 `config` object（把 modified_config 的 changes 用 `.update()` 寫回）。

### chart_type routing 的選擇

不走 manipulator 選目標 type，因為：
- `ChartTypeMismatchManipulator` 根據 severity index 選 `INAPPROPRIATE_MAPPINGS[original_type][idx]`
- LLM 已經決定好目標 type，我們不需要 manipulator 再選一次
- 只需要 pie/donut 的 side effect（清除 x/y_axis）

這保留了 LLM 的決策主控權（擴展 action vocab 的核心目的）。

---

## 程式碼事實確認

設計文件說明的程式碼事實與實際程式碼**完全符合**，以下是確認結果：

| 事實 | 確認結果 |
|------|---------|
| ALLOWED_FIELDS 在 freeform_manipulator.py:90-149 | 確認（實際在 90-149，改後到 ~173） |
| DATA_FIELD_NAMES 和 DATA_FIELD_RANGES 需同步 | 已同步 |
| ChartTypeMismatchManipulator 改 pie 時清 x/y_axis | 確認（design.py:253-255） |
| DualAxisManipulator applicable_chart_types = ["line","bar","area"] | 確認 |
| DualAxisManipulator.validate() 需 ≥2 numeric column | 確認 |
| AreaSizeManipulator applicable_chart_types = ["bubble","scatter","pie","treemap"] | 確認 |
| BubbleSizeScalingManipulator 需 size_field | 確認 |
| apply_with_data 預設委派給 apply()（不改 data） | 確認（base.py:125-126） |

---

## 測試結果

### 新增測試 (tests/test_v10_action_vocab.py)

```
50 passed in 1.02s
```

測試涵蓋：
- 白名單存在性（4 個新欄位）
- CONFIG_MANIPULATOR_FIELD_NAMES / DATA_FIELD_NAMES 分開
- DATA_FIELD_RANGES 同步
- chart_type 值驗證（合法/不合法字串、非字串型別）
- 數值欄位範圍驗證（in-range, out-of-range, bool 排除, int 接受）
- chart_type 改動實際生效
- pie/donut 改動清除 x_axis/y_axis
- 非 pie/donut 不清除 axis
- dual_axis 高值 severity 方向（secondary axis max_value 更大）
- dual_axis 單 numeric column 時 skip
- area_scale 高值給更誇張的 size_scale
- area_scale 不適用 chart_type 時 skip
- bubble_scale 高值給更大的 size_multiplier
- bubble_scale 無 size_field 時 skip
- data=None 時不 crash（config-manipulator fields）
- 原始 config 不被 mutate
- 混合修改（chart_type + y_axis + data.* 同時）

### 已有測試回歸 (tests/test_freeform_data_fields.py + tests/agents/test_freeform_manipulator.py + tests/agents/test_red_agent_manipulators.py)

```
88 passed in 0.43s
```

更新了 3 處 existing tests（chart_type 現在是合法欄位）：
1. `test_disallowed_fields_rejected`: 移除 `chart_type` 的 `assert not is_allowed` 斷言
2. `test_reject_disallowed_field`: 改用 `x_field`（仍然 disallowed）作為測試 case
3. `test_mixed_valid_invalid_modifications`: 更新 applied/rejected 計數和斷言

### 全測試套件

```
1195 passed, 1 failed (pre-existing), 21 skipped in ~14s
```

唯一失敗的是 `tests/training/test_seed_control.py::TestTrainerConfigSeed::test_trainer_calls_set_seed`，這是 `trainer.py` 裡的 pre-existing bug（`defaultdict` 的 `UnboundLocalError`），在 v10 改動前就存在，與本次改動無關。

---

## Flake8 結果

```
src/agents/red_agent/freeform_manipulator.py
```

- D400/D102: pre-existing（module docstring / missing method docstrings），改動前就有
- E501 新增 4 條（prompt template string 裡的長行），在 multi-line string 常數中強行折行會破壞 LLM 看到的 prompt 格式，屬於 acceptable trade-off

---

## 未做的事（不在改動 A 範圍）

- 改動 B：BinningManipulator / AggregationDeceptionManipulator（需新建 class）
- Blue agent 改動（改動 A 範圍明確排除）
- Reward / Trainer 邏輯改動

---

## 待確認事項（供後續改動 B/C 參考）

1. **Red LoRA SFT schema 相容性**: 新欄位（chart_type / data.dual_axis_scale_ratio 等）進入 SFT data 後，`FreeFormManipulationRecord.to_dict()` 只序列化 `modifications` 的 field/value/action/reason，不含 `CONFIG_MANIPULATOR_FIELD_NAMES`。需確認 `red_episode_collector.py` / SFT reconstruction pipeline 是否需要額外處理。

2. **Blue agent 偵測**: `_check_dual_axis` 和 `_check_chart_type_fit` 在 `RuleBasedChecker` 已存在（設計文件 §2.4 確認），area/bubble 的視覺層偵測需在 5-epoch pilot 後評估是否有 reward 失衡。

3. **5-epoch pilot 觀察重點**（改動 A 實作完後的下一步）:
   - Red 有沒有出現新 action（chart_type / dual_axis / area / bubble）的 modification？
   - 新 action 的 blue_fooled rate 是否 > 50%（表示 blue 偵測有大破洞）？
   - red_reward_avg 是否異常爆高？

4. **`InconsistentIntervalsManipulator` 仍摸不到**: 它在設計文件 §2.2 標為 "否"，改動 A 範圍不含它，但若 pilot 顯示 action space 仍受限，可考慮加到改動 B。

5. **chart_type 的反向兼容**: 舊的 SFT 訓練資料裡的 red agent 從未用過 `chart_type` 欄位。LoRA 會不會因此需要更多 epochs 才開始用新 action？這是 pilot 需要觀察的核心問題（Finding 18 / Step 3b 的場景）。

---

## Git 提交資訊

**分支**: feature/backend
**狀態**: 待 commit（依指示不 push，不 merge）

---

**產出時間**: 2026-05-12
**狀態**: 開發完成，等待主 Agent 指令
