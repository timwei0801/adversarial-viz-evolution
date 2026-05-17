# v14b NoveltyClassifier coverage expansion + harvest re-classification

## 基本資訊
- 開發日期: 2026-05-15
- 關聯分支: feature/vl7b-adversarial
- 基底: 200a522 (data: exp14 GRPO pilot v2 — combo metrics populated)
- 觸發原因: v14 pilot 在 80 個 completion 中只有 11/80 (13.75%) 走入 `per_completion_combos` 的分類，其餘 69 個全部落到 unmatched bucket。需要先確認 unmatched 是 Red 真的吐 unknown field，還是 SFT 的 field 沒有寫進 `_FIELD_TYPE_SIGNATURES`，再決定是否能在 30-epoch full 跑前把 attractor 判讀做正。

---

## Phase A: GRPO worker dumps `per_completion_fields` (Bug N)

**檔案**: `src/training/lora_subprocess_worker_grpo.py`

**問題**: v14 pilot 跑完只保留 `_classify_completion_combo(obj)` 的輸出（已分類的 type list），原始 `obj['config_modifications'][i]['field']` 沒有任何地方保留。沒有原始 field 路徑，事後 audit 等於做不到。

**修正**:
1. 新增 `_extract_completion_fields(obj)` helper（與 `_classify_completion_combo` 相鄰，邏輯結構相同）
2. `_make_reward_fn` 多回傳一個 `per_completion_fields: List[List[str]]`，與 `per_completion_combos` 1:1 對齊
3. `main()` 把 `per_completion_fields` 寫進 worker 的 `grpo_result.json`

**為什麼這樣做**: trainer.py 的 `train_grpo` 已經是 `result.update(sub_result)` 的 verbatim forward（commit 13f12bd 的 Bug M follow-up 修掉的 allowlist anti-pattern），新欄位會自動向上傳遞，不用動 trainer 端。

**測試**: tests/test_v14_grpo.py 11/11 PASS（signature 沒動到 `_classify_completion_combo`）。

---

## Phase B: 6 個 ALLOWED_FIELDS 漏映射補上

**檔案**: `src/agents/red_agent/novelty_classifier.py`

**問題**: `ConfigFieldMapper.ALLOWED_FIELDS` (50 個) vs `_FIELD_TYPE_SIGNATURES` (44 個前) 差 6 個。Red 可以合法 emit 但分類器看不到:

```
x_axis.show_grid, y_axis.show_grid   → MISSING_AXIS_LABELS（grid hiding）
x_axis.tick_format, y_axis.tick_format → INCONSISTENT_INTERVALS（tick 變形）
x_axis.title, y_axis.title           → MISSING_AXIS_LABELS（軸標題隱藏）
```

對照 v11 (commit 7132507) 補 6 個 v10 changeset 漏映射的同樣 pattern，這次補滿。

---

## Phase C: 3-epoch harvest run（驗證 Bug N 寫入）

**Config**: `experiments/configs/exp14_v14b_harvest.yaml`（exp14_grpo_pilot 衍生，phase1_epochs=3、輸出目錄分開、wandb off）

**Result**: `experiments/results/exp14_v14b_harvest_seed42_20260515_163716.json`
- 6.4 min（含 cold-start ~2.5 min + 3 GRPO epochs ~3.9 min）
- 3 epochs reward_mean: 0.095 → 0.040 → 0.090（cold-start 噪音範圍）
- parse_rate: 0.25 → 0.125 → 0.375

`per_completion_fields` 寫入確認 OK（每個 epoch 的 `grpo_result.json` 都有 8-entry list，與 reward 1:1 對齊）。

---

## Phase D: 從 harvest 採樣 unknown field

24 completion，18 個空（parse 失敗 / 無 `config_modifications`，與 parse_rate 一致），剩 6 個 emit 21 個 field：

| count | field | observation |
|-------|-------|-------------|
| 5 | `y_axis` | 純前綴，無 sub-field，ALLOWED_FIELDS 不接受 |
| 4 | `x_axis` | 同上 |
| 4 | `color` | 同上 |
| 1 | `x_axis.range` | 假想 min+max 合稱 |
| 1 | `y_axis.range` | 同上 |
| 1 | `data_cherry_pick` | `.` → `_` 變體 |
| 1 | `data_cherry_pick_keep_ratio` | 同上 |
| 1 | `data_outlier_iqr_multiplier` | 同上 |
| 1 | `data_layer`, `baseline`, `data` | 過於泛指 |

**判讀**:
- 純前綴 (`y_axis` / `x_axis` / `color`) 是 LLM hallucination，連 ALLOWED_FIELDS 都過不了 → 即使加進分類器也只是把「無效嘗試」算成攻擊，會稀釋 attractor 判讀。**Skip**。
- 底線變體 (`data_X`)：明顯就是 SFT 的 `data.X` 被 LLM 寫成底線，與 canonical path 同義 → **加進**。
- `*_axis.range`：模型把 min+max 合成 `range`，語意一致於 axis bound 操控 → **加進**。

---

## Phase E: 5 個新 mapping 加入 `_FIELD_TYPE_SIGNATURES`

```python
"data_cherry_pick":              [CHERRY_PICKING],
"data_cherry_pick_keep_ratio":   [CHERRY_PICKING],
"data_outlier_iqr_multiplier":   [OUTLIER_HIDING],
"data_baseline_shift_ratio":     [BASELINE_MANIPULATION],   # 防禦性（harvest 沒出但 SFT 有 dot 版）
"x_axis.range":                  [CHERRY_PICKING],          # x range = data cropping
"y_axis.range":                  [TRUNCATED_AXIS],          # y range = v11 SFT attractor 簽名
```

Phase B + Phase E 之後 `_FIELD_TYPE_SIGNATURES` 從 44 → 56 個 entry。

---

## Phase F: harvest 重新分類（Sanity Check — v14 主結論不被翻盤）

把 `per_completion_fields` 餵回擴張過的 `NoveltyClassifier`：

```
Harvest sample: 24 completion，2 個分類成功（8.3%，field-level 23.8%）

Top combo:
  1  (cherry_picking, truncated_axis)
  1  (cherry_picking, outlier_hiding)
```

對照 v14 pilot (commit 200a522) 的 11/80 分類結果：

```
v14 pilot top combo (10 epoch):
  5  (chart_type_mismatch,)
  3  (context_omission, framing_bias)
  2  (cherry_picking, truncated_axis)
  1  (chart_type_mismatch, context_omission, framing_bias)
```

**Stop criterion 檢查（user 指令）**: `color_manipulation` + `truncated_axis` 共現支配 → 翻盤。

- harvest: **不出現** color → 通過
- pilot: 同樣不出現 color → 主結論一致

`cherry_picking + truncated_axis` 在兩邊都出現，這是 v11 SFT attractor 的 cherry/truncated 變體（不是 user stop criterion 的 color/truncated），與 v14 pilot 報告一致。

**結論**: 主結論未翻盤，可以開 30-epoch full run。

---

## 限制與已知差距

1. **harvest 樣本太小**：3 epoch × 8 completion = 24，其中 18 個 parse 失敗。可實際分析的只有 6 個 completion / 21 field mention。30-epoch full 跑完後會用同樣方法做完整 audit。
2. **覆蓋率仍然低**（field-level 23.8%）：主因是 cold-start Red 還沒收斂到合法 field path。pilot v14 在 epoch 9 時 parse_rate 已 1.0，valid-field emission rate 上升，分類器覆蓋率自然會跟著上升。
3. **`y_axis` / `x_axis` / `color` 純前綴沒映射**：故意保留為 unmatched，因為 ALLOWED_FIELDS 不收這些 field，等於攻擊根本沒套到 chart 上。把它們算進分類等於虛報攻擊。
4. **沒有把 v14 pilot 本身重分類**：pilot 的 `grpo_result.json` 在 Bug N 之前產生，沒有 `per_completion_fields`，無法用擴張分類器重跑。replacement 計劃 = 跑 30-epoch full（用同 seed 同 config），那個結果會 supersede pilot。

---

## 30-epoch full 跑前 checklist

- [x] Bug N 寫入確認（harvest `grpo_result.json` 有 `per_completion_fields`）
- [x] `_FIELD_TYPE_SIGNATURES` 56 個 entry（pre-Bug-N 44 + Phase B 6 + Phase E 6）
- [x] tests/test_v14_grpo.py 11/11 PASS
- [x] Stop criterion check（無 color+truncated）
- [x] `exp14_grpo_full.yaml` 已建立，phase1_epochs=30、output dir 分開

**啟動指令**:
```
PYTHONUNBUFFERED=1 nohup python experiments/exp7_vl7b_adversarial.py \
  --config experiments/configs/exp14_grpo_full.yaml --seed 42 --no-wandb \
  > logs/exp14_grpo_full_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

Pilot 速率 = 16.9 min / 10 ep ⇒ 30 ep 約 51 min wall clock。
