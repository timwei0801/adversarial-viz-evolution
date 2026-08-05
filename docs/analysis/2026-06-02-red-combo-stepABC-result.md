# Red Combo Evolution — Step A+B+C (foundation only, no training)

**Date:** 2026-06-02
**Branch:** `feature/v25-oracle-input-relative-severity`
**Scope:** matplotlib synthetic charts only. Pure construction + validation. **No training, no GPU** (render tests are CPU). Steps D/E (RL) are deliberately NOT done here.

## TL;DR

The two-layer attack foundation is built and validated end-to-end:

- **Step A (GATE A PASS):** real-data pool of **10,751 clean, unique-source Misviz tables** (deduped by `table_id`; 4 chart types, 7 magnitude buckets, 5 point-count buckets, 39% multivariate, 6.6% with negatives), diversity-balanced sampling, render-compat **80/80** (deterministic builder) and **79/80** (the *real* trainer `_create_baseline_chart`; one trainer-side NaN→int pie edge case — our builder is more robust).
- **Step B (GATE B PASS):** `RedComboPipeline` turns a Red decision `[(MisleaderType, severity), …]` → fixed manipulator functions → modified config (+ possibly data) + **guaranteed-correct multi-label** aligned to the v25cls 28-head. Applicability gate blocks nonsensical combos (pie + truncated); a **no-op guard** drops manipulations that change neither config nor data (so an idempotent re-apply never produces a false label). **16/16 unit tests pass.**
- **Step C (GATE C PASS):** render-diff validation matrix over **70 cells** (22 manipulators × applicable chart types). **12 manipulators are usable** (render-effective + label-correct). **10 are blocked by genuine renderer gaps** (config changes the renderer never reads). 0 no-ops; 9 cells pass all 4 properties. One **data-dependent render-crash** (chart_type_mismatch → pie/donut when the table has negative values) is documented separately.

**Bottom line for Step D:** there is a solid, honest set of ≥12 bottom-layer attacks the RL policy can compose right now. The 10 "problem" manipulators need renderer work before they're trainable; difficulty is triaged below.

> **Adversarially reviewed.** A 4-agent skeptical review (one per dimension) ran over all deliverables before commit. It **confirmed** the matrix verdicts are honest (the 12 usable genuinely render the misleader; the 10 renderer-gaps genuinely aren't read by the renderer; the pie-negative crash is real). It found **3 actionable bugs in our own code — all fixed** (see "Review fixes" below).

---

## Why this design (recap)

Project deadlock: good labels require knowing the answer in advance → not adversarial. Resolution = **split the attack into two layers**:

- **Bottom layer = fixed functions** ("how to make each misleading type"). We know which manipulator we invoked → **label guaranteed correct + chart guaranteed to exhibit it**. Uses the existing severity-based manipulators (`src/agents/red_agent/manipulators/`, `apply(config, data, severity)`).
- **Top layer = RL (Step D, later)** learns *which* misleaders to combine, at *what severity*, *targeted to the input chart*.

This task builds + verifies the bottom layer only.

---

## Step A — data pool (GATE A: **PASS**)

**Source.** Misviz-synth `data_tables/*.csv` (CC-BY-SA 4.0), already on disk at
`data/external/Misviz/extracted/data/misviz_synth/` (57,665 CSVs; catalog `misviz_synth.json`). We index the **clean** (`NO_MISLEADER`) tables of renderer-supported chart types so the underlying data is **not pre-distorted** — our manipulators introduce the misleading.

**Loader.** `src/data/data_pool.py` → `MisvizDataPool`:
- `build_index()` characterises each table (rows, numeric/categorical/year cols, primary value range/cv, sign, diversity buckets) and caches to `data/processed/misviz_pool_index.jsonl`.
- `diversity_stats()` — distribution summaries.
- `sample_tables(n, balanced=True)` — round-robin stratified across (chart_type × n-points × magnitude) so a sample spans diversity, not just the dominant bucket.
- `sample()` — returns a single real-data `DataFrame`, a drop-in for the trainer's `dataset.sample(...)` per-epoch call (Step D wiring).

**GATE A results** (`experiments/results/red_combo_stepA_data_pool_audit.json`):

| metric | value |
|---|---|
| clean unique-source tables indexed | **10,751** (≥ several hundred ✓; deduped by `table_id` from 19,399 variants) |
| chart types | line 5907 / scatter 2406 / bar 1814 / pie 624 (4 buckets) |
| value-range magnitude buckets | 7 (`<1` … `>100k`) |
| point-count buckets | 5 (`tiny<6` … `xlarge>100`) |
| distribution-shape buckets | 4 (flat / moderate / spread / high-cv) |
| multivariate share | 0.39 |
| has-negative share | 0.066 |
| render-compat (deterministic builder) | **80/80** |
| render-compat (real trainer `_create_baseline_chart`) | **79/80** (1 trainer-side NaN→int pie edge case) |

**Why dedup by `table_id`:** the catalog ships many *variants* of one source (e.g. one bubble source = 102 near-identical snapshots, all distinct CSVs). Keeping them all over-represents prolific sources; since the brief prioritises **diversity > quantity**, we keep one variant per `table_id` (19,399 → 10,751). `dedup_by_table_id=False` recovers all variants if quantity is preferred later.

The trainer compatibility is verified by calling the **real** `AdversarialTrainer._create_baseline_chart(None, df)` (it uses no `self` state) and rendering — so pool DataFrames feed the genuine training callsite, not just a re-implementation.

**Shared builder.** `src/data/baseline_chart.py` → `build_baseline_chart(df, chart_type)` is a *deterministic*, chart-type-honouring baseline builder (the trainer's own builder randomises). Used by Step B and Step C.

---

## Step B — Red mixed architecture (GATE B: **PASS**)

`src/agents/red_agent/combo_pipeline.py` → `RedComboPipeline.generate(baseline_config, data, specs)`:

1. For each `(MisleaderType, severity)` spec: fetch the registry manipulator.
2. **Applicability gate** = `manipulator.validate(current_config, current_data)` → not-applicable specs are *skipped* (not generated). The input-relative-severity oracle is available as a cross-check and is attached as metadata.
3. `manipulator.apply_with_data(...)` (fixed function) → modified config + possibly modified data. Sequential threading for combos.
4. **Label = the applied manipulator's type, only on `result.success`** → guaranteed correct. Combos → multi-label, deduped, order-preserving.
5. **`label_vector`** = 28-dim multi-hot aligned to the v25cls head ordering (`[t.value for t in MisleaderType]`, asserted byte-identical to `MisleaderClassifierHead.TYPE_NAMES`).

**GATE B results** (`tests/agents/test_red_combo_pipeline.py`, **14/14 pass**):
- single manipulator → label = chosen type, chart state actually changed;
- combo → multi-label, vector multi-hot, dedupe;
- **pie + truncated axis → blocked (`not_applicable`)**, not generated; a blocked manipulator doesn't stop later applicable ones;
- truncated on negative data → blocked;
- data-layer manipulator (cherry-picking) mutates data, original frame untouched;
- config-only manipulator leaves data unchanged;
- oracle severity metadata present for axis attacks; config→oracle-mods adapter emits the right field paths.

`oracle_mods_from_manipulation()` (shared with Step C) translates a manipulator's config-diff + data-layer params into the field-path `modifications` the oracle grades.

---

## Step C — bottom-layer validation matrix (GATE C: **PASS**)

`experiments/red_combo/manipulator_validation_matrix.py` renders baseline vs manipulated charts on **real pool tables** (synthetic fallback only where the pool can't satisfy a manipulator, e.g. histogram) and checks four properties via render-diff (changed-pixel fraction), with a config/data **state-change** predicate for label correctness.

**Result** (`experiments/results/red_combo_stepC_manipulator_validation_matrix.json`): 70 cells —
**9 full 4/4-pass cells**, **42 effective+labelled cells**, **22 config-only (renderer gap)**, **0 no-ops**, **6 not-applicable**. (The primary case per cell is the *median*-value-range table, so verdicts reflect a typical table, not an extreme small one.)

### ✅ Usable manipulators (render-effective + correct label, ≥1 chart type) — **12**

| manipulator | usable chart types | severity gradient | data-relative |
|---|---|---|---|
| `truncated_axis` | bar, line, area | weak on bar/line (see note), OK on area | yes (bar/line) |
| `inverted_axis` | bar, line, scatter, area | binary (Y vs Y+X) → weak | yes |
| `non_linear_scale` | line, scatter, area, bar | strong (line/scatter/area) | yes |
| `aspect_ratio_distortion` | bar, line, scatter, area | strong (dimension change) | n/a (geometry) |
| `chart_type_mismatch` | bar, scatter, pie | strong | yes |
| `cherry_picking` | bar, line, scatter | strong | yes |
| `outlier_hiding` | bar, line, pie | strong on bar | yes |
| `baseline_manipulation` | bar, line, area | strong on bar | yes |
| `binning_manipulation` | histogram | strong | yes |
| `aggregation_deception` | bar, line | OK | (skew-gated) |
| `framing_bias` | bar, line, scatter, pie | weak (title text) | partial |
| `misleading_annotation` | bar, line, scatter, area | weak→strong (scatter) | yes |

### ⚠️ Problem manipulators (config changes the renderer never reads) — **10**, triaged by fix difficulty

| manipulator | what's set | renderer reality | fix difficulty |
|---|---|---|---|
| `missing_axis_labels` | `show_title=False`, `tick_format=""` | `_set_labels` ignores `show_title`; the renderer-honored `show_labels=False` lever only triggers at severity≥0.7 but `max_severity=0.5` → unreachable | **EASY** (honor `show_title` in `_set_labels`; lower the `show_labels` threshold or raise `max_severity`) |
| `legend_manipulation` | `legend.show/position`, option flags | pie path doesn't honor; non-pie needs `color_field` (no applicable case) | **EASY–MED** |
| `color_manipulation` | `color.scheme`, `color.range` | renderer colours from `color_field`/theme only; never reads `color.scheme`/`range` | **MED** (map scheme/range → cmap) |
| `inconsistent_intervals` | `x_axis.tick_values` | renderer never reads `tick_values` | **MED** (honor custom ticks) |
| `dual_axis_manipulation` | `y_axis_secondary` | no `twinx`/secondary-axis path | **MED** (add secondary axis) |
| `area_size_manipulation` | `options.size_scale` | scatter/pie point sizing not consumed | **MED** |
| `bubble_size_scaling` | `options.bubble_scale` | scatter point sizing not consumed | **MED** |
| `misrepresentation` (visual) | `options.label_distortion` | label/visual mismatch not rendered (NB: the Q4 *axis* scale-warp path is separate and IS honored) | **MED–HARD** |
| `3d_distortion` | `use_3d`, `tilt_angle` | matplotlib 2D backend ignores | **HARD** (needs mplot3d or out-of-scope) |
| `perspective_distortion` | `options.camera_angle`, tilt | 2D backend ignores | **HARD** |

These confirm the project's prior render-audit findings (renderer silent-drops). They are **honestly flagged "needs renderer fix"**, not pretended usable.

### 🔴 Render crash (data-dependent) — verified separately
- `chart_type_mismatch` → **pie/donut** raises `Wedge sizes 'x' must be non negative values` when the underlying table has **negative values** (verified directly on a line table with `-0.74`). It does **not** surface in the matrix above because the median-primary table happened to be positive — but it is a real risk whenever a negative-data table is converted to pie/donut. (chart_type_mismatch is otherwise usable on bar/scatter/pie-from-positive.) **Fix for Step D:** guard pie/donut conversion when data has negatives (drop/abs/skip the mismatch).

### Honesty notes / caveats
- **`label_ok`** here means: the config/data state encodes the claimed misleader **and** it is visible in the render. A manipulator that changes state but the renderer ignores → `label_ok=False` + "needs renderer fix" (not silently passed).
- **`truncated_axis` severity is data-fragile:** `new_min = max(0.01, y_min − padding)`; on wide-range / low-min data, high severity yields `min≈0` (≈ no truncation). It's effective + data-relative but the severity knob is non-monotone on bar/line. Worth revisiting in Step D (don't over-weight the severity gradient) or fixing the manipulator.
- Several "usable" manipulators have a **weak severity gradient** (inverted = binary; framing/annotation = text). The Step D reward should not assume a smooth severity lever for those.
- Step C uses real pool tables for the primary/data-relative cases; synthetic suitable tables are used only where the pool can't satisfy a manipulator (clearly labelled `synthetic:*` in the JSON `source` field).

---

## Adversarial review + fixes applied

A 4-agent skeptical review (Step A / Step B / Step C-logic / honesty) ran over all deliverables. Summary:

**Confirmed correct (no change needed):** the 12 usable verdicts genuinely render the misleader; the 10 renderer-gap verdicts are genuine (renderer source never reads those fields — e.g. `_set_labels` ignores `show_title`; no `y_axis_secondary`/`color.scheme`/`tick_values` consumption); the pie-negative crash is real (`-0.74` verified). Renderer fixes are out of scope for this task (correctly flagged "needs renderer fix", not pretended usable).

**Bugs found in our own code — all fixed:**
1. **Step B label-correctness (major):** the pipeline assigned a label on `result.success` even when the manipulator was a no-op (e.g. inverting an already-reversed axis, re-truncating). **Fix:** `generate()` now drops a manipulation that changed neither config nor data (`reason="no_change"`) and assigns no label. Two regression tests added.
2. **Step A sampling under-return (major):** a corrupt CSV silently shrank `sample_tables(n)` below `n`. **Fix:** rewrote to draw a full balanced candidate order and read-until-`n`, skipping unreadable CSVs.
3. **Step A over-representation (major):** prolific sources (one `table_id` = 102 variants) dominated the pool. **Fix:** `build_index(dedup_by_table_id=True)` keeps one variant per source (diversity > quantity).
4. **Step C small-table bias (minor):** primary case is now the **median**-value-range table (was first/smallest); same-seed-for-low-and-high is documented as the intentional severity-isolation control.

## Files produced

| file | purpose |
|---|---|
| `src/data/baseline_chart.py` | deterministic chart-type-honouring baseline builder (shared) |
| `src/data/data_pool.py` | `MisvizDataPool` real-data pool loader + diversity sampling |
| `src/agents/red_agent/combo_pipeline.py` | `RedComboPipeline` (Step B) + config→oracle-mods adapter |
| `tests/agents/test_red_combo_pipeline.py` | GATE B tests (14) |
| `experiments/red_combo/build_and_audit_data_pool.py` | GATE A build + audit |
| `experiments/red_combo/manipulator_validation_matrix.py` | GATE C validation matrix |
| `experiments/results/red_combo_stepA_data_pool_audit.json` | GATE A result |
| `experiments/results/red_combo_stepC_manipulator_validation_matrix.json` | GATE C matrix |
| `data/processed/misviz_pool_index.jsonl` | cached pool index (gitignored if large) |

**Regression:** 333 CPU-safe existing tests pass (data, rendering, oracle severity, manipulators, red-combo, linters, freeform). All changes are **additive** (no edits to existing source) → no existing behaviour altered.

---

## Step D (training) preconditions — for the next agent

1. **Use ≥12 usable manipulators as the bottom-layer action space.** Don't include the 10 renderer-gap manipulators in the trainable action set until the renderer honors them (or they'll be no-op attacks Blue can never see).
2. **Wire `MisvizDataPool.sample()` into the trainer** in place of the 4 toy generators / `dataset.sample(min(100,len(dataset)))`. Per-epoch sampling stays; the pool is pre-indexed so it doesn't slow training. **Verify the callsite** (project has prior silent-wiring bugs).
3. **Multi-label target** = `RedComboPipeline.label_vector(...)` (already aligned to the 28-head).
4. **Severity lever caveat:** treat severity as graded for non_linear/aspect/cherry/outlier/binning/baseline; treat it as weak/binary for inverted/framing/annotation/truncated(bar,line). Consider fixing `truncated_axis` severity mapping.
5. **Optional renderer work (unblocks more attacks):** EASY wins first — `missing_axis_labels` (`show_title`), pie-negative guard for `chart_type_mismatch`, `legend`. Then MED — color/intervals/dual-axis/size.

**Do NOT** start Step D, modify the Blue agent, or touch real-image generalization from this task. Report to main agent and await instructions.
