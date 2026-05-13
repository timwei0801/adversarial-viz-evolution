# 後端開發日誌: v11 Taxonomy Fix + Raw Modification Dump + Curriculum Gate

## 基本資訊
- 開發人員: Backend Engineer
- 開發日期: 2026-05-13
- 關聯分支: feature/backend
- 基底: feature/vl7b-adversarial HEAD (a52aca3 — exp10 PASS verdict)
- 觸發原因: exp10 post-run measurement bug — 6 個 v10 新 action 未在 _FIELD_TYPE_SIGNATURES 中，導致 429/1407 eps (≈30%) 在 strategy_combo / combo_top1_share 裡是隱形的

---

## 改動摘要

### 改動 1: Taxonomy Gap 修正

**檔案**: `src/agents/red_agent/novelty_classifier.py`

**問題**: v10 changeset A+B 在 `ConfigFieldMapper.ALLOWED_FIELDS` 新增了 6 個欄位，但這 6 個欄位從未加入 `_FIELD_TYPE_SIGNATURES`（line 61 起的 `Dict[str, List[MisleaderType]]`）。結果是這些欄位的 `ConfigModification` 在 `_classify_single()` 中 `_FIELD_TYPE_SIGNATURES.get(mod.field, [])` 返回空 list，走進 `unmatched` 分支，讓 `strategy_combo` 和 `combo_top1_share` metric 對這些 actions 完全盲目。

**修正**: 在 `_FIELD_TYPE_SIGNATURES` 加入 6 個 mapping，仿照 exp6sysopt-followup 的 comment 風格，說明 gap 成因：

```python
"chart_type": [MisleaderType.CHART_TYPE_MISMATCH],
"data.dual_axis_scale_ratio": [MisleaderType.DUAL_AXIS_MANIPULATION],
"data.area_scale_exponent": [MisleaderType.AREA_SIZE_MANIPULATION],
"data.bubble_scale_exponent": [MisleaderType.BUBBLE_SIZE_SCALING],
"data.binning_bin_count": [MisleaderType.BINNING_MANIPULATION],
"data.aggregation_method": [MisleaderType.AGGREGATION_DECEPTION],
```

**注意事項**（與指令說明的事實一致）:
- line 113-115 的舊 3 個 data 欄位 mapping 完全未動
- `_value_confirms_type()` 對這 6 個新欄位沒有專屬 checker，因此走 "No specific checker — accept field match" 路徑，直接接受 field-level mapping，行為正確

**影響**:
- `strategy_combo` metric 現在能看到 chart_type / dual_axis / area / bubble / binning / aggregation 的攻擊
- `combo_top1_share` 分布會重算；v10 的事後分析可重跑 novelty_classifier 得到修正結果
- 訓練動態不受影響（reward 未改動）

---

### 改動 2: Raw Modification Dump

**方案選擇: 方案 A（擴充 EpisodeResult）**

理由: `episode_logs` 機制已存在且每個 epoch 輸出到 `logs/exp_name/episodes/episodes_epoch_NNNN.json`。直接在 `EpisodeResult` 加欄位，讓現有的 `log_episode()` → `to_dict()` → JSON 路徑自動帶出 raw modifications。最小改動，不新增額外輸出檔案或 append 路徑，也不重構現有機制。

**修改的檔案**: `src/training/trainer.py`

**改動 1/2: `EpisodeResult` dataclass 加欄位**

```python
# v11 raw modification dump
config_modifications: List[Dict[str, Any]] = field(default_factory=list)
```

加在 `input_baseline_seed` 欄位之後，`to_dict()` 裡同步加入 `"config_modifications": self.config_modifications`。

**改動 2/2: 在 `_run_phase1_epoch()` 建構 `EpisodeResult` 前擷取 modifications**

在 line 1618 附近（`# Create episode result`之前）加入：

```python
# v11 raw dump: capture freeform modifications so post-hoc
# combo/attractor analysis can recover exact actions without
# re-running training (closes taxonomy observability gap).
_raw_mods: List[Dict[str, Any]] = []
if (
    self.red_agent.config.strategy_mode == "freeform"
    and hasattr(self.red_agent, "_last_freeform_record")
    and self.red_agent._last_freeform_record is not None
):
    _raw_mods = [
        m.to_dict()
        for m in self.red_agent._last_freeform_record.modifications
    ]
```

然後在 `EpisodeResult(...)` 建構時傳入 `config_modifications=_raw_mods`。

**輸出檔案路徑**: `logs/{experiment_name}/episodes/episodes_epoch_NNNN.json`

**Schema**（每筆 episode record 新增欄位）:
```json
{
  "epoch": 0,
  "timestamp": "...",
  "episode_id": 5,
  "strategy_combo": ["chart_type_mismatch", "truncated_axis"],
  "detected": false,
  "input_chart_type": "bar",
  "config_modifications": [
    {"field": "chart_type", "value": "pie", "action": "set", "reason": "..."},
    {"field": "y_axis.min_value", "value": 10, "action": "set", "reason": "..."}
  ]
}
```

非 freeform episode（strategy_mode != "freeform"）的 `config_modifications` 為 `[]`。

**注意事項**:
- 指令提到 line 1622 附近有 EpisodeResult 建構點，實際確認後確實在該位置
- `_last_freeform_record` 的存取 guard 與現有 line 1541-1542、1687-1688 的 guard 完全相同，一致性維持
- `freeform_rec.modifications` 包含所有 LLM proposed modifications（含 applied + rejected），因此 raw dump 反映 LLM 的真實意圖而非僅 applied 結果。若需要只看 applied，可在事後分析時對比 `applied_count`

---

### 改動 3: Curriculum Gate 降低

**檔案**: `experiments/configs/exp11_taxonomy_fix_full.yaml`

**修改**: `dynamic_advance_min_red_wr: 0.07` → `0.05`（只動這一個數字）

**背景**: v10 Red WR ep3-29 mean 約 0.072，剛好踩線，但 rolling 10-epoch avg 過不了，ep18 才首度升 L2，之後卡 L2 整整 11 個 epoch，沒有 L3 暴露。降 0.02 給 L2→L3 機會，不動 advance_patience / min_epochs_per_level / regression_thresholds 等其他參數。

---

## 新增/修改的程式碼檔案

```
src/agents/red_agent/
└── novelty_classifier.py              (修改: +9 行，加 6 個 mapping + comment)

src/training/
└── trainer.py                         (修改: +18 行，EpisodeResult + 擷取邏輯)

experiments/configs/
└── exp11_taxonomy_fix_full.yaml       (新增)

tests/
├── test_v11_taxonomy_gap.py           (新增: 18 個測試)
├── training/
│   └── test_episode_schema.py         (修改: key count 16 → 17)
```

---

## 測試結果

### 新測試 (tests/test_v11_taxonomy_gap.py)

```
18 passed, 0 failed
```

涵蓋範圍:
- 6 個新欄位 mapping 正確性（parametrize）
- 舊 3 個 data 欄位不受影響
- 端到端 classify() 路徑（每個新欄位 × 預期 MisleaderType）
- 多欄位組合的 matched_types + novelty_score
- 未知欄位不 crash
- EpisodeResult.config_modifications 欄位存在 + 預設值
- EpisodeResult.to_dict() 輸出 config_modifications
- 非 freeform episode 的空 list

### 既有測試

```
Before: 40 failed, 1373 passed, 22 skipped, 6 errors
After:  40 failed, 1391 passed, 22 skipped, 6 errors
```

passed 增加 18（等於新測試數）。failed / errors 數量持平。

唯一需要更新的既有測試: `tests/training/test_episode_schema.py::test_total_key_count_matches_expectation` — 原本硬編碼 16，更新為 17（+1 for `config_modifications`），符合預期。

### v11 config 驗證

```bash
$ python -c "... create_trainer_config(cfg, seed=42) ..."
OK: v11 config wired
```

`tc.phase1_epochs == 30` ✓
`cfg['curriculum']['dynamic_advance_min_red_wr'] == 0.05` ✓

### 6 個新 mapping 可達性驗證

```bash
$ python -c "from src.agents.red_agent.novelty_classifier import _FIELD_TYPE_SIGNATURES ..."
OK: 6 v10 actions mapped to MisleaderTypes
```

---

## 待確認事項

1. v11 full run 後，taxonomy gap 修正是否讓 combo_top1 的 identity 改變（是否從原本的 baseline+color+truncated 移向含 chart_type/dual_axis 的 combo）？這是主要研究問題。
2. curriculum gate 降至 0.05 後，rolling window 是否能在 ep10-15 附近觸發 L2 unlock（比 v10 的 ep18 提早）？
3. `config_modifications` 含所有 proposed modifications（包括 rejected 的）。若未來需要只看 applied，需在事後分析腳本中用 `applied_count` 推斷（前 N 筆是 applied），或可考慮在 FreeFormManipulationRecord 層級加 applied 標記。目前不動 freeform_manipulator 留為 Future Work。

---

## Git 提交

分支: feature/backend
狀態: 開發完成，等待整合指令。未 push，未 merge。

產出時間: 2026-05-13
開發人員: Backend Engineer
狀態: 開發完成，等待審查
