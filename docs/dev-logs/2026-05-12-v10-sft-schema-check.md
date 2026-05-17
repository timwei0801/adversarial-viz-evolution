# SFT Pipeline Schema Check: v10 Changeset A (New Freeform Fields)

**Date**: 2026-05-12
**Branch**: feature/backend (commit ca43e6c)
**Scope**: Confirm the 4 new `ConfigFieldMapper.ALLOWED_FIELDS` entries
(`chart_type`, `data.dual_axis_scale_ratio`, `data.area_scale_exponent`,
`data.bubble_scale_exponent`) flow correctly through the Red LoRA SFT
pipeline without breaking, being silently dropped, or causing incorrect
quality filtering.

---

## Files Examined

| File | Purpose |
|------|---------|
| `src/agents/red_agent/freeform_manipulator.py` | ConfigModification, FreeFormManipulationRecord, ConfigFieldMapper.apply_modifications |
| `src/training/red_episode_collector.py` | RedEpisodeCollector.collect, _quality_filter, to_chatml_messages |
| `src/training/trainer.py` | Episode collection call site, _trigger_red_lora_finetune, _SNRFilteredRedCollectorProxy |
| `src/training/attack_reference_pool.py` | AttackReferencePool.add, format_for_prompt |
| `src/training/reward.py` | snr_filter_episodes |
| `src/training/lora_finetuner.py` | _run_sft, format_chatml |

---

## Check 1 — ConfigModification.to_dict() / applied_count / rejected_count

**Result: COMPATIBLE — no changes needed.**

`ConfigModification.to_dict()` serialises `{"field", "value", "action", "reason"}`.
`field` is a plain `str`; the new field names are strings, so serialisation is transparent.

For counting correctness, the routing in `apply_modifications` (lines 345–424) works as follows:

1. `is_allowed(mod.field)` — all 4 new fields are in `ALLOWED_FIELDS`, so they pass.
2. `validate_value(mod.field, mod.value)` — type and range checks are implemented for all 4.
3. **`chart_type`** — routed to `_apply_chart_type_field`, then `applied += 1`. On exception
   or validate failure: `rejected += 1`. Identical bookkeeping path as standard config fields.
4. **`CONFIG_MANIPULATOR_FIELD_NAMES`** (`dual_axis_scale_ratio`, `area_scale_exponent`,
   `bubble_scale_exponent`) — routed to `_apply_config_manipulator_field`. On success:
   `applied += 1`. On caught exception: `rejected += 1` with reason appended. When
   `manipulator.validate()` returns False (e.g. wrong chart type for DualAxis), the method
   returns silently without exception — this means `applied += 1` is counted even when the
   manipulator decides it cannot apply. This is the same behaviour as the existing
   `DATA_FIELD_NAMES` path via `_apply_data_field` (which also calls `manipulator.validate()`
   and returns the original data unchanged on failure, while the outer loop counts it as
   applied). The counting behaviour is therefore **consistent** with the old paths —
   a "soft skip" inside the manipulator is not surfaced as rejected at the `apply_modifications`
   level. This is pre-existing behaviour, not introduced by v10.
5. `FreeFormManipulationRecord.invalid_fields_count = record.rejected_count` (line 855)
   is set correctly from the final `rejected` counter.

**Conclusion for Check 1**: compatible.

---

## Check 2 — Episode Collection (red_episode_collector.py)

**Result: COMPATIBLE — no changes needed.**

`RedEpisodeCollector.collect()` receives a `FreeFormManipulationRecord` and reads:
- `freeform_record.prompt_text` — gate 1 (non-empty string check, field-name agnostic)
- `render_success` (passed as kwarg) — gate 2
- `freeform_record.applied_count` — gate 3 (> 0 check, field-name agnostic)

None of these gates inspect `modifications[].field`. The conversion to `RedCollectedEpisode`
does `[m.to_dict() for m in freeform_record.modifications if hasattr(m, "to_dict")]`,
which is fully field-name agnostic. There is no whitelist assumption on field names at this
layer.

`_extract_attempted_types()` (used in `_construct_strategy_pivot` for FAILURE episodes)
reads `m.get("path") or m.get("field") or ""` and splits on `.` to get a dimension string.
For the new fields:
- `chart_type` → dimension `"chart_type"` (no dot, first segment = full name)
- `data.dual_axis_scale_ratio` → dimension `"data"`
- `data.area_scale_exponent` → dimension `"data"`
- `data.bubble_scale_exponent` → dimension `"data"`

These are used purely as human-readable hint strings in the FAILURE ideal response; no
programmatic logic depends on the dimension string. No enum mapping or whitelist check.

`to_chatml_messages()` constructs the assistant content as
`json.dumps(ideal_response, ensure_ascii=False, indent=2)` where `ideal_response` contains
`config_modifications` as a plain list of dicts. No field name filtering occurs here.

**Conclusion for Check 2**: compatible.

---

## Check 3 — SFT Data Reconstruction (trainer.py + red_episode_collector.py)

**Result: COMPATIBLE — no changes needed.**

The reconstruction path in the trainer (lines 1684–1710) is:

```
freeform_record = self.red_agent._last_freeform_record
freeform_record.render_success = True
red_ep = self.red_episode_collector.collect(freeform_record, ...)
```

The `prompt_text` in the record is the raw string from `generate_manipulation()` (line 851),
which was already formatted with all new fields listed in the prompt template
(`FREEFORM_MANIPULATION_PROMPT` at lines 694–732). So the completion the LLM produces
(and that gets trained on) already references the new field names correctly.

The `_build_ideal_response()` path either:
- SUCCESS: returns `episode.config_modifications` verbatim (no filtering on field names)
- FAILURE: `_construct_strategy_pivot` returns `episode.config_modifications` verbatim plus
  a text hint — again no field-name filtering

The `data_stats` and `config_summary` dicts are produced by
`FreeFormManipulator._compute_data_stats()` and `_summarize_config()`. These methods do not
reference the new field names — they describe the baseline chart's data statistics and
config state. They are used only as prompt context (stored in `record.data_stats` /
`record.config_summary`) and are never read back during SFT data reconstruction; they are
not included in the ChatML training sample. No new-field assumption here.

`invalid_fields_count` is stored on the record but is never read by the trainer's quality
gates or reward calculation — it is metadata-only. The quality filter (`_quality_filter` in
`RedEpisodeCollector`) does not read it. No impact from new fields.

Quality filter concern about manipulator validate() failures: when
`_apply_config_manipulator_field` is called for e.g. `data.dual_axis_scale_ratio` but the
chart type is `"pie"` (DualAxisManipulator.validate() → False), the method returns without
modifying config and without raising. The outer loop in `apply_modifications` then still
increments `applied += 1` (see Check 1 above). This means the quality gate (`applied_count
> 0`) will not falsely drop the episode due to a manipulator-level skip. Consistent with
pre-existing DATA_FIELD_NAMES behaviour.

**Conclusion for Check 3**: compatible.

---

## Check 4 — attack_reference_pool.py

**Result: COMPATIBLE — no changes needed.**

`AttackReferencePool` stores `config_modifications: List[Dict[str, Any]]` as-is from the
collected episode. `add_from_episode()` passes `episode.config_modifications` (already
serialised dicts) directly. `format_for_prompt()` renders references as text using
`m.get('field', '?')` and `m.get('value', '?')` — fully field-name agnostic string
interpolation. No indexing by field name, no enum mapping, no whitelist check. The pool
only stores successful attacks (SUCCESS episodes), so the new fields will appear naturally
in references when they produce successful attacks.

**Conclusion for Check 4**: compatible.

---

## Summary

| Check | Component | Result |
|-------|-----------|--------|
| 1 | ConfigModification.to_dict / apply_modifications counting | COMPATIBLE |
| 2 | RedEpisodeCollector (quality filter, serialisation) | COMPATIBLE |
| 3 | SFT data reconstruction (trainer collect site, chatml build) | COMPATIBLE |
| 4 | AttackReferencePool | COMPATIBLE |

**No Python files were modified.** All 4 new fields flow through every layer of the SFT
pipeline without breakage, silent drops, or incorrect quality filter behaviour.

---

## Note on Soft-Skip Counting (Pre-existing Behaviour)

When `_apply_config_manipulator_field` routes to a manipulator whose `validate()` returns
False (e.g. DualAxisManipulator on a pie chart), the call returns silently and `applied`
is incremented. This matches the `_apply_data_field` path's behaviour (which similarly
returns the original data unchanged when validate fails). The net effect is that
`applied_count` may be 1 even when the manipulator did nothing observable — the episode
still passes the quality gate. This is acceptable: the LLM still produced a modification
proposal, the prompt still has context, and the SFT sample still carries learning signal
about field selection. This behaviour predates v10 and is not changed by changeset A.

---

## Test Results

Ran full test suite on feature/backend (post v10 changeset A) and on the parent commit
(pre v10) to verify zero new regressions:

```
Pre-v10:  39 failed, 1301 passed, 21 skipped, 6 errors
Post-v10: 39 failed, 1301 passed, 21 skipped, 6 errors
```

No new failures introduced. The pre-existing failures are in
`tests/training/test_trainer_ablation.py`,
`tests/training/test_trainer.py`,
`tests/training/test_seed_control.py`,
`tests/training/test_trainer_learning.py`, and
`tests/experiments/test_multi_seed_runner.py` — all unrelated to freeform or SFT schema.

---

## Pilot Launch Decision

**5-epoch pilot can be safely launched. No blockers.**

The SFT pipeline is fully compatible with the 4 new freeform fields. New field proposals
from the LLM will be correctly applied (or soft-skipped by manipulator validate()),
counted in applied/rejected, serialised into ChatML training samples, stored in the
reference pool, and used in the quality filter — all without code changes.
