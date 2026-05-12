# 後端開發日誌: v10 Changeset B — Binning + Aggregation Manipulators

## 基本資訊
- 開發人員: Backend Engineer
- 開發日期: 2026-05-12
- 關聯分支: feature/backend
- 基底分支: feature/vl7b-adversarial (HEAD: f6cfddc / changeset A already merged)
- 關聯設計文件: docs/decisions/2026-05-12-issue-v10-action-vocab-expansion.html (Section 3B, Section 8)

---

## 實作摘要

### 完成的功能
- 新增 BinningManipulator（histogram bin count 操弄）
- 新增 AggregationDeceptionManipulator（skewed data 使用 mean 欺騙）
- 兩者加入 DATA_MANIPULATORS list，自動透過 registry 註冊
- freeform 白名單新增 data.binning_bin_count / data.aggregation_method 兩個 field
- Blue side: RuleBasedChecker 新增 _check_binning，_check_aggregation_method 偵測閾值從 1.5 降至 1.0
- 新增 57 個單元測試（56 passed, 1 skipped for narrow skewness window）

### 改動的程式碼檔案

```
src/agents/red_agent/manipulators/data.py         (新增 BinningManipulator, AggregationDeceptionManipulator)
src/agents/red_agent/freeform_manipulator.py      (新增白名單欄位、routing、prompt 說明文字)
src/agents/blue_agent/agent.py                    (新增 _check_binning, 修改偵測閾值)

tests/test_v10_changeset_b.py                     (新增, 57 個測試)
tests/training/test_data_manipulators.py          (更新 registry count: 20 → 22)
tests/agents/test_red_agent_manipulators.py       (更新 nonexistent test: BINNING → CORRELATION_CAUSATION)
```

---

## 兩個新 Manipulator 機制與 Severity Mapping

### BinningManipulator

**機制**: 操弄 histogram 的 bin count（`config.options["bin_count"]`），讓 LLM 或訓練過程可以設定不自然的 bin 數量，進而改變分布的視覺形狀。不改動 DataFrame（binning 是純視覺呈現層）。

**適用條件**: chart_type == "histogram" + 有數值欄位 + row 數 >= 10

**Sturges 估算**: `natural_bins = ceil(log2(n) + 1)`，作為合理 bin 數的參考。

**Severity mapping**:
- severity [0.3, 0.7]（由 MISLEADER_TAXONOMY 決定）
- severity=0.3 (min) → keep_fraction=0.70 → 保留 70% 的 Sturges bins（輕微平滑）
- severity=0.7 (max) → keep_fraction=0.25 → 保留 25% 的 Sturges bins（嚴重過度平滑）
- 方向: HIGH severity → 更少 bins → 更大的偏離 → 更誤導 （DIRECT，高值對應高 severity）
- 永遠選 too FEW bins（合並細節），因為這是最常見且最隱蔽的 binning 欺騙手法

**apply_with_data**: 直接 delegate 到 apply()（BaseManipulator 預設行為），不改 data。

### AggregationDeceptionManipulator

**機制**: 在高偏度（|skewness| > 1.0）的資料上設定 `config.options["aggregation"] = "mean"`，讓視覺化宣稱使用均值（mean 被極端值拉高，不代表典型值）。高 severity 時也修改 title（加 "Average" 前綴）。

**key 對齊**: 使用 `"aggregation"` key（非 `"aggregation_method"`），與既有 blue `_check_aggregation_method` 的偵測邏輯完全對齊。

**適用條件**: chart_type in ["bar","line","pie","grouped_bar","stacked_bar"] + row 數 >= 5 + |skew| > 1.0

**Severity mapping**:
- severity [0.4, 0.8]（由 MISLEADER_TAXONOMY 決定）
- severity < 0.65 (_TITLE_SEVERITY_THRESHOLD) → 只設 options["aggregation"] = "mean"（輕微欺騙）
- severity >= 0.65 → 同時修改 title（加 "Average" 前綴，讓 mean 標榜更明顯）
- 方向: HIGH severity → 更明確的 mean 標榜 → 更容易誤導讀者（DIRECT）

**apply_with_data**: 直接 delegate 到 apply()，不改 data。

---

## 新 Freeform 欄位

| 欄位 | 類型 | 範圍/值 | Routing | Severity 方向 |
|------|------|---------|---------|--------------|
| data.binning_bin_count | int/float | [2, 50] | CONFIG_MANIPULATOR_FIELD_NAMES | LOW value → HIGH severity（反向 invert） |
| data.aggregation_method | str | {"mean","median","sum"} | 專用 _apply_aggregation_method_field | 只有 "mean" 觸發，fixed severity=0.7 |

**注意**: data.aggregation_method 是字串欄位，無法透過 `_apply_config_manipulator_field`（那個路徑先做 `float(mod.value)`）。新增了專用的 routing check，在 CONFIG_MANIPULATOR_FIELD_NAMES 的 generic routing 之前攔截。

**Prompt 說明已更新**:
```
data.binning_bin_count: int [2, 50] — set histogram bin count (lower = fewer bins = more over-smoothing = more misleading; only for histogram charts)
data.aggregation_method: str — aggregation method; use "mean" to mislead on skewed data (mean inflated by outliers vs median); "median"/"sum" are neutral (only for bar/line/pie charts)
```

---

## Blue 偵測改動

### _check_aggregation_method（agent.py:1082）
**最小改動**: 將偵測觸發閾值從 `abs(skewness) > 1.5` 改為 `abs(skewness) > 1.0`。

理由: AggregationDeceptionManipulator 的 `_SKEW_THRESHOLD = 1.0`，原有偵測只在 |skew| > 1.5 才 flag，造成 1.0 < |skew| <= 1.5 的範圍有偵測盲點。最小改動，不重構整個方法。

`config.options["aggregation"]` key 偵測已存在，無需新增。

### RuleBasedChecker._check_binning（新增，agent.py:2486）
**新增偵測方法**，連接進 `check()` 的 pipeline。

邏輯:
1. 非 histogram chart → 直接返回空 list
2. `config.options["bin_count"]` 不存在 → 無法判斷，返回空 list
3. 計算 Sturges 估算：使用 `config.options.get("n_rows") or config.options.get("data_n_rows")` 的 row 數（若無則保守 default 30 rows）
4. 偵測標準: bin_count < Sturges/2（太少）或 bin_count > Sturges*2（太多）
5. too_few → flag BINNING_MANIPULATION，severity = min(0.4 + ratio*0.1, 0.85)，confidence=0.75
6. too_many → flag，severity = min(0.35 + ratio*0.05, 0.75)，confidence=0.65

**限制**: 需要 config.options["bin_count"] 已設定（manipulator 會設，但 config_only 模式時沒有 data，因此 n_rows 要靠 config.options["n_rows"]）。目前 manipulator 沒有把 n_rows 寫進 options（result.original_values 有但不寫進 config），這是一個功能限制——RuleBasedChecker 在 config-only mode 偵測 binning 時，只有在 `n_rows` 已由外部設定才能精確運作，否則用保守 default（30 rows）可能造成 false negative。這是預期行為，不屬於 bug。

---

## Changeset A NaN/Inf 小尾巴查看結果

pilot 報告的「3 個 NaN/Inf render fail（blue 側）」來源調查：

查看了 `AreaSizeManipulator` 和 `BubbleSizeScalingManipulator`：
- AreaSizeManipulator: 修改 config.options["size_scale"]（字串），不產生數值計算，無 NaN 來源
- BubbleSizeScalingManipulator: `size_multiplier = 1 + severity*2`，severity 由 clamp_severity 限制在 [min_sev, max_sev]。`visual_ratio = ratio**2` 那行：`ratio = max_val / min_val if min_val > 0 else 2`，fallback 已處理 min_val <= 0 的情況

結論: 這兩個 manipulator 本身不產生 NaN/Inf。render fail 可能來自：
(a) 下游 chart renderer 對某些 config.options 組合的處理（例如 size_scale="radius" 搭配特定資料類型）
(b) 或者是 freeform 訓練時某些極端 y_axis.min_value / y_axis.max_value 設定（不是本次 changeset 的範圍）

判斷: 不在 changeset B 範圍內，不做修改。記錄於此供後續調查。

---

## 測試 Before/After

| 指標 | Before (feature/vl7b-adversarial) | After (feature/backend) |
|------|-----------------------------------|------------------------|
| failed | 40 | 40 (no regression) |
| passed | 1311 | 1367 (+56 new tests) |
| skipped | 21 | 22 (+1 conditional test) |
| errors | 6 | 6 (pre-existing) |

新增 57 個測試（56 passed, 1 skipped for narrow skewness window condition）。

更新了 2 個既有測試：
- `test_registry_count_is_20` → `test_registry_count_is_22`（registry 新增 2 個 manipulator）
- `test_get_nonexistent_manipulator`：改用 CORRELATION_CAUSATION（因為 BINNING_MANIPULATION 現已實作）

---

## 遇到的問題

### 問題 1: data.aggregation_method 是字串欄位，不能走 generic float(mod.value) 路徑

CONFIG_MANIPULATOR_FIELD_NAMES 的 generic routing 在 apply_modifications 中做 `float(mod.value)`，字串無法 cast。

解決: 在 CONFIG_MANIPULATOR_FIELD_NAMES routing 之前新增專用的 `data.aggregation_method` routing branch（學 chart_type 的做法），連接到 `_apply_aggregation_method_field` helper。

### 問題 2: test_get_nonexistent_manipulator 假設 BINNING_MANIPULATION 未實作

原測試 comment 說「BINNING_MANIPULATION is not yet implemented」——實作後直接 fail。

解決: 改用真正未實作的 CORRELATION_CAUSATION（已確認 registry.py 中沒有對應）。

### 問題 3: BlueAgent 需要 BlueAgentConfig，不是 AgentConfig

測試直接用 AgentConfig(enable_rule_checker=True) 會 TypeError（enable_rule_checker 是 BlueAgentConfig 的欄位）。

解決: 改用 BlueAgentConfig。

### 問題 4: test_detects_mean_on_moderately_skewed_data 可能 skip

Gamma(shape=3) 的 sample skewness 是隨機的，有時候落在 (1.0, 1.5] 以外就 skip。這是 by design（fixture 加了條件 guard），不影響功能正確性。

---

## 程式碼設計決策（事後確認）

預先資訊說「_check_aggregation_method 假設 aggregation 資訊在 title 或 config.options["aggregation"]（key 是 "aggregation"）」。

實際確認：
- 程式碼確實在 line 1074 用 `"aggregation" in config.options` 來檢測
- AggregationDeceptionManipulator 使用 `config.options["aggregation"] = "mean"` ✓ 完全對齊
- 偵測閾值原為 1.5（略嚴於 manipulator 的 1.0），做了最小修正

---

## 待確認事項

1. ~~**n_rows 寫入 config.options**: 待確認~~ → **已實作**（見下方追記）

2. **AggregationDeceptionManipulator title 修改**: 目前 severity >= 0.65 時才加 "Average" 前綴。這個閾值合理，但可能在某些 edge case（title 已有 "average" 的大寫變體）漏掉 double-prefix check。目前只檢查小寫 "average" 和 "mean"，已有 double-prefix guard。

3. **13 unreachable types**: 本次解決 BINNING_MANIPULATION 和 AGGREGATION_DECEPTION 2 個，剩餘 11 個待未來版本處理。

---

## 追記：bin_count_data_n 小修（2026-05-12）

主 Agent 確認：需要讓 BinningManipulator 把 row 數寫進 config.options，使 _check_binning 在 config-only / config-aware mode 也能運作。

### 改動

**`BinningManipulator.apply()`**（data.py）:
- 新增 `modified.options["bin_count_data_n"] = n`（key 名選 `bin_count_data_n`，scoped 避免衝突）
- `result.modified_values` 也加入 `"bin_count_data_n": n`，方便除錯

**`_check_binning()`**（agent.py）:
- 改為優先讀 `config.options.get("bin_count_data_n")`（manipulator 寫入的精確值）
- fallback 順序：`n_rows` → `data_n_rows`（舊 key，保留向下相容）
- 如果三個 key 都不存在：直接 `return issues`（不 flag，避免 false positive）— 比原先的「fallback 30 rows」更保守、更正確
- `int()` cast 失敗或 n_rows < 2 時也直接 return（不 crash）

**key 名選擇理由**: `bin_count_data_n` 比 `n_rows` 更具體，只跟 binning 的 Sturges 計算有關，不會被其他 manipulator 或 renderer 誤用。

### 新增測試（`tests/test_v10_changeset_b.py`）

新增 6 個測試（TestBinningManipulatorApply 2 個 + TestBlueCheckBinning 4 個）：
- `test_apply_writes_bin_count_data_n_to_options` — apply() 後 options 有正確 key/value
- `test_apply_records_bin_count_data_n_in_result_modified` — result.modified_values 也有
- `test_uses_bin_count_data_n_key_for_sturges` — 優先使用新 key（priority 測試）
- `test_no_issue_when_no_row_count_key_present` — 無 key 時不 crash，返回空 list
- `test_malformed_row_count_does_not_crash` — 非數字值不 crash
- `test_end_to_end_manipulator_then_detector` — 完整 round-trip：manipulator 寫入 → checker 在 config-only mode 正確偵測

### 測試結果

| 指標 | changeset B 初版 | 追記後 |
|------|-----------------|--------|
| failed | 40 | 40 (no regression) |
| passed | 1367 | 1373 (+6 new tests) |
| skipped | 22 | 22 |
| errors | 6 | 6 |

---

**產出時間**: 2026-05-12
**開發人員**: Backend Engineer
**狀態**: 開發完成，等待審查
