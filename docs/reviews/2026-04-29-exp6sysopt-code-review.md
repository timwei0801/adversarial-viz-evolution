# QA & Code Review Report: exp6sysopt (修1-11)

**Date**: 2026-04-29
**Reviewer**: QA & Code Reviewer (independent)
**Branch**: feature/vl7b-adversarial @ d5f4ae8
**Scope**: 11 fixes committed in bf2710e..d5f4ae8
**Config under review**: `experiments/configs/exp6sysopt_vl7b_adversarial.yaml`

---

## 1. Executive Summary

Decision: **Require changes before training run.**

Two Medium-severity semantic bugs were found, both in `_apply_data_field()` in `freeform_manipulator.py`. They cause `data.cherry_pick_keep_ratio` and `data.outlier_iqr_multiplier` to behave opposite to their documented semantics when used in freeform mode — the LLM sends low values meaning "aggressive" but the code produces mild manipulation, and vice versa. The bugs are confirmed with live code. They do not crash training, but they will prevent the freeform data manipulators from having their intended effect, undermining the primary goal of exp6sysopt.

One additional High-severity structural problem was found: 7 new tests in `tests/llm/test_vllm_client_shared_state.py` test a class-level shared registry (`VLLMClient._shared_adapters`) and two class methods (`_prune_old_adapters`, `_prune_missing_paths`) that were never implemented. All 7 tests error at setup. These are not pre-existing failures — they are newly introduced tests for a feature the implementation agent did not deliver.

All other 9 fixes are correctly implemented and their 87 new tests pass. The 2 pre-existing failures (`test_create_trainer_config_updated_epochs`, `test_create_baseline_chart`) are unrelated to the 11 fixes.

| Severity | Count | Issues |
|----------|-------|--------|
| Critical | 0 | — |
| High | 1 | Unimplemented shared-registry feature; 7 tests error |
| Medium | 2 | `cherry_pick_keep_ratio` inverted; `outlier_iqr_multiplier` inverted |
| Low | 3 | No v2 formula unit test; learnability v2 comment minor; adapter prefix edge case |

---

## 2. Per-Fix Review

### 修1 — NoveltyClassifier y_axis.min_value signature fix

**File**: `src/agents/red_agent/novelty_classifier.py:63-66`

**Status: CORRECT**

`_FIELD_TYPE_SIGNATURES["y_axis.min_value"]` now contains only `[MisleaderType.TRUNCATED_AXIS]`. `BASELINE_MANIPULATION` was removed. The classifier no longer double-counts `y_axis.min_value` modifications as two distinct misleader types. Existing tests all pass. No regression risk — this was a pure data fix with no logic change.

**Test coverage**: Adequate via existing unit tests in `tests/agents/test_novelty_classifier.py`.

---

### 修2 — Severity mapping per-seed reset

**File**: `experiments/exp5_vl7b_adversarial.py:538-555`

**Status: CORRECT**

`reset_severity_mapping()` followed by conditional `set_severity_mapping(severity_values)` is called inside the `for seed in seeds` loop, before `run_single_seed()`. The yaml's `severity_values` key (absent in exp6sysopt) is checked correctly. Default mapping is restored when the key is absent, which preserves exp5/5b/5c/5d/5d2/5e behaviour as required. Log messages confirm both the reset and re-apply per seed.

**Test coverage**: `tests/training/test_seed_control.py` covers multi-seed isolation. Adequate.

---

### 修3 — VLLMClient adapter cleanup on register

**File**: `src/llm/vllm_client.py:88-102`

**Status: PARTIALLY CORRECT — HIGH severity issue**

The in-memory cleanup logic in `register_adapter` is correct: when a new `-vN` adapter is registered, older versions of the same prefix are removed from `self._adapters` before appending the new one. The prefix computation (`rsplit('-v', 1)[0] + '-v"`) is correct for the expected adapter naming pattern (`blue-agent-evolved-v1`, `red-agent-evolved-v2`, etc.).

**However, the implementation agent wrote 7 new tests** (`tests/llm/test_vllm_client_shared_state.py`) that test a class-level shared registry feature (`VLLMClient._shared_adapters`, `VLLMClient._prune_old_adapters()`, `VLLMClient._prune_missing_paths()`) that was **never implemented**. The current code uses only instance-level `self._adapters`. All 7 tests error at setup:

```
AttributeError: type object 'VLLMClient' has no attribute '_shared_adapters'
```

These tests were presumably written speculatively for a future refactor that did not land. The handoff spec only required preventing accumulation of stale adapters within a single session — the instance-level fix does that. But multi-instance shared-registry isolation (Red and Blue clients seeing the same adapter list) is unimplemented and the new tests prove it is untested.

**Impact on exp6sysopt**: The current training run uses a single process with separate VLLMClient instances for Red and Blue agents. If they restart vLLM for LoRA loading independently, each maintains its own `self._adapters` dict and the restarting client will only include its own adapter — potentially dropping the other agent's adapter from the vLLM `--lora-modules` flags. This was the original problem. The fix resolves within-instance accumulation but not cross-instance interference.

**Minor edge case**: The prefix logic uses `"-v" in name` as a guard, but `-v` is a substring of many strings (e.g., `"curve"` contains `"v"` but not `"-v"` — actually this is fine). A name like `"red-version-v1"` would rsplit on the first `-v` → prefix `"red-"` which could cause incorrect pruning. In practice, adapter names follow a strict convention so this is Low risk, but the fragility is worth noting.

---

### 修4 — Blue detection_threshold 0.4

**Files**: `src/agents/blue_agent/agent.py:116`, `experiments/exp5_vl7b_adversarial.py:321-323`

**Status: CORRECT**

`BlueAgentConfig.confidence_threshold` still defaults to `0.5` (preserving backward compat for exp5/5b/5c/5d/5d2/5e). `create_agents()` reads `agents.blue_agent.detection_threshold` from yaml and applies it to `blue_agent_config.confidence_threshold` when present. The fusion engine picks it up via `_init_fusion_engine()` at line 229: `misleading_threshold=self.config.confidence_threshold`. The exp6sysopt yaml sets `detection_threshold: 0.4`. The full chain from yaml → config → fusion engine is wired correctly.

The yaml also sets `red_learnability_detection_threshold: 0.4` (修5) to match. Both thresholds are numerically consistent.

**Test coverage**: No new test specifically for the threshold-wiring chain. Existing agent tests do not check this. Low-risk omission since the wiring is simple, but a dedicated integration test would be ideal.

---

### 修5 — Learnability v2 formula

**File**: `src/training/trainer.py:2317-2338`

**Status: CORRECT (formula), missing dedicated unit test**

The v2 formula is:
- `blue_confidence < detection_threshold` → `r_learnability = 1.0`
- `blue_confidence >= detection_threshold` → `r_learnability = max(0.0, 1.0 - (blue_confidence - detection_threshold) / span)` where `span = max(1e-6, 1.0 - detection_threshold)`

Boundary verification:
- `conf = detection_threshold`: `r = 1 - 0/span = 1.0` (just-detected attack gets max learnability — correct for boundary training)
- `conf = 1.0`: `r = 1 - (1-th)/(1-th) = 0.0` (fully detected)
- `conf = 0.0` (undetected): `r = 1.0`

The `max(1e-6, ...)` guard on span prevents division by zero when `detection_threshold = 1.0`. The flag `red_learnability_v2` defaults to `False` which is correct for backward compat.

The handoff spec required `tests/training/test_learnability_reward.py` as a new file. **This file was not created.** The existing `test_red_reward_v2.py` only tests the v1 formula (`test_learnability_peaks_at_half_confidence` hardcodes v1 behaviour). There is no test that:
1. Enables `red_learnability_v2=True`
2. Verifies that a low-confidence (undetected) attack gets `r_learnability = 1.0`
3. Verifies that a high-confidence detected attack gets `r_learnability < 0.5`

This is a **Low-severity test gap** for a non-trivial formula change.

---

### 修6 — Data layer manipulators

**File**: `src/agents/red_agent/manipulators/data.py`

**Status: MOSTLY CORRECT — Medium severity semantic bugs in freeform routing**

The three manipulator classes (`CherryPickingManipulator`, `OutlierHidingManipulator`, `BaselineManipulator`) are well-structured:
- Correct `misleader_type` class attributes
- Clean dual API: `apply()` (backward compat, config-only) and `apply_with_data()` (data mutation)
- `_get_value_column()` helper correctly falls back through `config.y_field` → `config.y_axis.field` → first numeric column
- Guard against empty results (`if len(modified) == 0: modified = data.copy()`)
- Correct `_iqr_multiplier` and `_shift_ratio` static methods (internally consistent)

The `_verify_data_integrity` skip is handled correctly in `agent.py:321-322`: `if modified_data is None: self._verify_data_integrity(data, misleading_config)`. Note that `_verify_data_integrity` is currently a no-op (`pass`), so even if it ran, it would not raise. The skip logic is still correct and future-safe.

The `MisleadingChart.data` field correctly forward the modified DataFrame, and `trainer.py:1151-1185` reads `misleading_chart.data` to use the modified data for both rendering and Blue Agent detection.

**However, see 修7 below for the critical semantic inversion bugs that affect these manipulators when called from freeform mode.**

**BaselineManipulator `_shift_ratio` formula note**: The docstring says "severity=0.8 (max) → shift 50% of mean". The formula `ratio = 0.1 + (severity - 0.4) * (0.4 / 0.4) = 0.1 + severity - 0.4 = severity - 0.3`. At severity=0.8: ratio = 0.5. Correct. At severity=0.4: ratio=0.1. Correct. The simplification `(0.4/0.4) = 1.0` is mathematically equivalent; the comment is accurate.

**Test coverage**: `tests/training/test_data_manipulators.py` covers apply/apply_with_data for all three types, edge cases (too few rows, no value column, zero IQR), and severity clamping. Coverage is good.

---

### 修7 — Freeform ALLOWED_FIELDS + apply_modifications routing

**File**: `src/agents/red_agent/freeform_manipulator.py`

**Status: MEDIUM severity bug — semantic inversion in _apply_data_field**

The three new data fields are correctly whitelisted, validated (type + range), and the LLM prompt explicitly describes them with ranges. The `apply_modifications` method correctly detects `data.*` paths, routes them to `_apply_data_field`, and handles the `data=None` gracefully.

**Bug — `data.cherry_pick_keep_ratio` semantics are inverted:**

The field name `cherry_pick_keep_ratio` implies "keep this fraction of rows." A value of `0.1` means "keep only 10% = very aggressive cherry picking." However:

```python
lo, hi = (0.1, 0.9)                  # DATA_FIELD_RANGES
severity = (value - lo) / (hi - lo)  # linear map
```

At `value=0.1`: `severity = 0.0` → clamped to `CHERRY_PICKING` minimum `0.5` → `keep_quantile = max(0, (0.5-0.5)*2*0.7) = 0.0` → keeps almost ALL rows. No cherry picking.
At `value=0.9`: `severity = 1.0` → `keep_quantile = 0.7` → drops 70% of rows. Heavy cherry picking.

The LLM is told `data.cherry_pick_keep_ratio: [0.1, 0.9] — keep only a fraction of high-value rows`. When the LLM sets 0.1 (aggressive) it gets no effect; when it sets 0.9 (mild) it gets heavy filtering. **Inverted.**

**Bug — `data.outlier_iqr_multiplier` semantics are inverted:**

A small IQR multiplier means tight bounds = removes more outliers (aggressive). Large multiplier = keeps more data (mild). However:

At `value=0.5` (aggressive per semantics): `severity = 0.0` → clamped to `OUTLIER_HIDING` minimum `0.4` → `_iqr_multiplier(0.4) = 1.5` (mild standard IQR). Removes few outliers.
At `value=2.0` (mild per semantics): `severity = 1.0` → clamped to max `0.9` → `_iqr_multiplier(0.9) = 0.5` (tight bounds). Removes more outliers.

Confirmed with live code: `value=0.5` removed 0 outliers; `value=2.0` removed 1 outlier from the same data.

**`data.baseline_shift_ratio` is correctly mapped** (higher ratio = more shift = higher severity = more shift applied). No inversion.

**Effect on exp6sysopt**: In freeform mode, when the LLM tries to cherry-pick aggressively (value 0.1-0.3), the code performs no cherry picking. The "new manipulators in freeform" goal is undermined for two of the three data types. The training will not crash, but the new diversity targets (cherry_picking > 2%, outlier_hiding > 2%) will be harder to hit.

**Test gap**: The test suite does not check the end-to-end semantic: "LLM sends low keep_ratio → data should have fewer rows." The existing test `test_data_field_modifies_data` uses `value=0.9` (the inverted aggressive end) and asserts `len < original`, which passes because 0.9 triggers the inverted behavior correctly. The bug is masked.

**Callers of `apply_modifications`**: All callers in `src/` (freeform_manipulator.py lines 615 and 649) and tests unpack a 5-tuple `(config, data, applied, rejected, reasons)`. This API is consistent; no caller was missed.

---

### 修9 — Severity clamping

**Files**: `src/agents/red_agent/agent.py:1074-1095`, `src/agents/red_agent/bandit_selector.py:224,336`

**Status: CORRECT**

`_clamp_severity_for_type` is implemented as a `@staticmethod` on both `RuleBasedSelector` (and its subclass `BanditStrategySelector`) and `RedAgent`. All `MisleadingStrategy` creation sites that need clamping call it:
- `RuleBasedSelector.select()` → line 1263
- `BanditStrategySelector.select()` → line 224 (single arm) and line 336 (combo)
- `LLMEnhancedSelector.select()` (line 1551) does NOT call `_clamp_severity_for_type` — but this selector is not used in exp6sysopt (`strategy_mode: freeform`) and was pre-existing.
- The freeform path in `RedAgent._generate_freeform_chart()` uses `_apply_data_field`'s internal `manipulator.clamp_severity()` which reads from `BaseManipulator.clamp_severity()` via the metadata. This is independent and correct.

The default for `_clamp_severity_for_type` when `MISLEADER_TAXONOMY` has no entry is to return the input unchanged, which is safe.

**Test coverage**: `tests/training/test_severity_clamping.py` covers INVERTED_AXIS (min=0.5) and MISSING_AXIS_LABELS (max=0.5) clamping for both `RedAgent` and `BanditStrategySelector`. Adequate.

---

### 修8 — lower_level_ratio 0.15

**File**: `experiments/configs/exp6sysopt_vl7b_adversarial.yaml:181`

**Status: CORRECT**

`curriculum.lower_level_ratio: 0.15` is set. The yaml is loaded correctly (verified in integration test). The default `CurriculumConfig` in the trainer retains `lower_level_ratio=0.3` for backward compat. The yaml-driven override replaces it for exp6sysopt. No code change was needed; this is a pure config change.

**Test coverage**: No new test for the ratio value itself. The yaml loading test (integration test 3 below) confirms the value is readable. Adequate for a config-only change.

---

### 修10 — UCB1 pseudocount smoothing

**File**: `src/agents/red_agent/bandit_selector.py:589-628`

**Status: CORRECT**

The `_ucb_score` method branches on `self.bandit_config.ucb_use_pseudocount`:
- `False` (default): original `n=0 → inf` logic. Backward compat preserved.
- `True`: `n = raw_n + 2`, `success = raw_success + 1`, scores are always finite.

The pseudocount formula `(1+1)/(0+2) = 0.5` for an untried arm gives it a finite prior that is competitive but beatable. The exploration term uses `log(max(total_n+1, 1))` to handle `total_n=0` without `log(0)`.

`BanditSelectorConfig.ucb_use_pseudocount` defaults to `False`. The exp6sysopt yaml comment notes that bandit flags are inert because `strategy_mode: freeform` bypasses UCB. This is correctly documented.

**Test coverage**: `tests/training/test_bandit_pseudocount.py` — 10 tests covering: default=False, untried gets inf by default, untried gets finite with pseudocount, first-success does not lock in, two selectors are independent. All 10 pass. Thorough.

---

### 修11 — Combo global search

**File**: `src/agents/red_agent/bandit_selector.py:432-523`

**Status: CORRECT**

`_ucb_select_full_combo` correctly uses `itertools.combinations` over all applicable types, validates via `StrategyCombinator.validate_combination`, normalizes via `_normalize_combo_key`, and gates the aggressive untried-priority logic behind `total_n < num_arms * 2` (only when pseudocount is also on). The fallback path (non-pseudocount) still uses untried-first for backward compat.

The routing in `_select_combo` at line 265 gates on `self.bandit_config.combo_global_search` and calls `_ucb_select_full_combo`. When `False`, the original `primary → partner` path runs. `BanditSelectorConfig.combo_global_search` defaults to `False`. Correct.

**Test coverage**: `tests/training/test_combo_global_search.py` — 9 tests covering: default=False, routing between paths, cross-primary combos reachable. All pass.

---

## 3. Critical / High Severity Bugs

### HIGH: 7 new tests reference non-existent VLLMClient class attributes

**File**: `tests/llm/test_vllm_client_shared_state.py`  
**Related fix**: 修3  
**Severity**: High

The test file tests `VLLMClient._shared_adapters` (class-level dict), `VLLMClient._prune_old_adapters()`, and `VLLMClient._prune_missing_paths()`. None of these exist in `src/llm/vllm_client.py`. The implementation uses only instance-level `self._adapters`. All 7 tests error at setup with `AttributeError`.

**Impact**: These tests signal that the cross-instance adapter sharing (Red + Blue both using the same vLLM server without clobbering each other's adapter during restart) was an intended design goal that is NOT implemented. In multi-agent training, this creates a real risk: if Red agent calls `register_adapter` and restarts vLLM, it rebuilds `--lora-modules` from its own `self._adapters` which does not include Blue's adapter. Blue's LoRA will silently disappear from the server.

**Recommended fix**: Either implement the class-level shared registry as the tests expect, or remove the test file and document the multi-instance limitation as a known issue. Do not start training with 7 erroring tests without resolving which path to take.

**Reproduction**:
```bash
/Users/weiqihong/miniconda3/envs/adviz/bin/python -m pytest \
  tests/llm/test_vllm_client_shared_state.py -v 2>&1 | head -20
# → 7 ERRORs: AttributeError: type object 'VLLMClient' has no attribute '_shared_adapters'
```

---

## 4. Medium / Low Observations

### MEDIUM: `data.cherry_pick_keep_ratio` semantics inverted in freeform routing

**File**: `src/agents/red_agent/freeform_manipulator.py:354-380` (`_apply_data_field`)  
**Related fixes**: 修6, 修7

The linear mapping `severity = (value - lo) / (hi - lo)` maps `cherry_pick_keep_ratio` range `[0.1, 0.9]` to severity `[0, 1]`. But the `CherryPickingManipulator` is designed so that higher severity = more aggressive dropping. A `keep_ratio` of `0.1` means "keep only 10% = most aggressive" but maps to severity `≈0` → clamped to `0.5` → `keep_quantile=0.0` → keeps almost all rows. Inverted.

The field semantics imply that the mapping should be inverted: `severity = 1.0 - (value - lo) / (hi - lo)` for this field (lower keep_ratio = higher severity = more aggressive).

**Recommended fix**: In `_apply_data_field`, for `data.cherry_pick_keep_ratio`:
```python
if field_path == "data.cherry_pick_keep_ratio":
    # Invert: low keep ratio = aggressive = high severity
    severity = 1.0 - (value - lo) / (hi - lo) if hi > lo else 0.5
    manipulator = CherryPickingManipulator()
```

### MEDIUM: `data.outlier_iqr_multiplier` semantics inverted in freeform routing

**File**: `src/agents/red_agent/freeform_manipulator.py:354-380`  
**Related fixes**: 修6, 修7

Same root cause. `outlier_iqr_multiplier=0.5` means tight bounds = aggressive removal but maps to severity `0.0` → `_iqr_multiplier(0.4)=1.5` (mild). Confirmed with live execution: `value=0.5` removed 0 outliers, `value=2.0` removed 1 outlier.

**Recommended fix**: Invert the severity mapping for this field:
```python
elif field_path == "data.outlier_iqr_multiplier":
    # Invert: small multiplier = aggressive = high severity
    severity = 1.0 - (value - lo) / (hi - lo) if hi > lo else 0.5
    manipulator = OutlierHidingManipulator()
```

### LOW: Missing unit tests for learnability v2 formula (修5)

**Related fix**: 修5  
The handoff specified `tests/training/test_learnability_reward.py` as a deliverable. No such file exists. The only learnability test in `test_red_reward_v2.py` tests the v1 formula. The v2 formula (`red_learnability_v2=True`) has no coverage. The formula is correct (verified analytically), but a unit test asserting that an undetected attack gets `r=1.0` and a fully-detected attack gets `r=0.0` under v2 would make the regression guard complete.

### LOW: Adapter prefix regex fragility (修3)

**File**: `src/llm/vllm_client.py:92-96`

The condition `if "-v" in name` is substring-based. A name like `"red-visual-v2"` would compute prefix `"red-visual-v"` which is correct. But `"red-version-v1"` would `rsplit("-v", 1)` on the first `-v` → `["red", "ersion-v1"]` → prefix `"red-v"` which would incorrectly prune `"red-agent-v1"`. In practice, all adapter names follow the strict pattern `<name>-v<N>`, so this is low-risk. A more robust implementation would use a regex `r'^(.+-v)\d+$'`.

### LOW: `test_learnability_peaks_at_half_confidence` now tests v1 behaviour

**File**: `tests/training/test_red_reward_v2.py:165-182`

The test hardcodes v1 behaviour: `r_boundary["learnability"] == 1.0` at `conf=0.5`. With `red_learnability_v2=False` (the default shim), this is correct. But the test name and the file's purpose implies it documents current behaviour. Once v2 is the default, this test will fail. Not urgent (v2 is opt-in), but worth noting for future maintenance.

---

## 5. Integration Test Results

### Test 1: Full suite

```
2 failed, 1031 passed, 19 skipped, 12 warnings, 7 errors  (6.63s)
```

**2 failures**: Pre-existing (unrelated to 11 fixes):
- `test_create_trainer_config_updated_epochs`: expects `phase1_epochs=200`, config returns 100
- `test_create_baseline_chart`: expects `chart_type='bar'`, gets 'pie' (random seed)

**7 errors** (NEW, introduced by 修3's test file):
- `tests/llm/test_vllm_client_shared_state.py` — all 7 tests error at fixture setup because `VLLMClient._shared_adapters` does not exist

The baseline from the handoff was "2 failed + 7 errors (pre-existing)". The 7 vllm_client errors are NEW. They were not pre-existing.

### Test 2: 11-fix specific tests (87 tests)

```
87 passed  (1.49s)
```

All 87 new tests pass:
- `test_data_manipulators.py`: 24 tests — all pass
- `test_severity_clamping.py`: 11 tests — all pass  
- `test_bandit_pseudocount.py`: 10 tests — all pass
- `test_combo_global_search.py`: 9 tests — all pass
- `test_freeform_data_fields.py`: 19 tests — all pass

Note: These 87 tests do not catch the `cherry_pick_keep_ratio` and `outlier_iqr_multiplier` semantic inversions because the test inputs are chosen in the "inverted aggressive" range (value=0.9 for cherry picking) which happens to produce the asserted behavior.

### Test 3: exp6sysopt yaml config validation

```
blue threshold: 0.4
learn v2: True
learn threshold: 0.4
curriculum ratio: 0.15
combo penalty weight: 0.0
```

All expected values match. The yaml is well-formed and all 5 key parameters are correct.

---

## 6. Final Decision

**Decision: Require changes before training run**

**Must fix before running exp6sysopt:**

1. **HIGH — Shared adapter registry** (`tests/llm/test_vllm_client_shared_state.py`): Decide to implement class-level `_shared_adapters` as the tests expect, or remove the test file and document the known limitation. The current state (tests that claim to test a feature that does not exist) is misleading and the underlying multi-agent adapter clobbering risk is real.

2. **MEDIUM — `data.cherry_pick_keep_ratio` inverted** (`src/agents/red_agent/freeform_manipulator.py:_apply_data_field`): Invert the severity mapping for this field.

3. **MEDIUM — `data.outlier_iqr_multiplier` inverted** (same file, same method): Invert the severity mapping for this field.

**Should add after fixing (before training):**

4. **LOW — Learnability v2 unit test** (`tests/training/test_learnability_reward.py`): Create 3-4 test cases for the v2 formula with `red_learnability_v2=True`.

**Can proceed without (lower priority):**

5. LOW items (adapter prefix regex, v1 test name) — non-blocking.

---

**Report generated**: 2026-04-29
**Reviewer**: QA & Code Reviewer Agent
**Recommendation**: Fix items 1-3, rerun 87-test suite, then approve for training.
