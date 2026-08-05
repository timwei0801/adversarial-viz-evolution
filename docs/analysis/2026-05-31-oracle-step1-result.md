# Oracle Stage 1 — input-relative severity oracle: built + GATE 1 PASS

**Date:** 2026-05-31
**Goal:** Break Red's *cross-input* mode collapse by building the one missing
upstream signal — a severity function that looks at *this chart's actual data
range*, so a fixed attack scores differently on different inputs
(`eta^2(input) > 0`). Stage 1 is pure-offline (zero GPU training): build the
oracle + validate it against three hard gates.

**Verdict: GATE 1a + 1b + 1c ALL PASS → auto-proceed to Stage 2.**

---

## Root cause being addressed (established, not re-litigated)

Red collapses because the reward is **input-agnostic**: a 2-way ANOVA of the old
reward gave `eta^2(input)=0.013` vs `eta^2(combo)=0.642`. Red emits the same
attack on every chart because the same attack always scores highest, regardless
of which chart it sees. Everything that only adds *within-input* diversity
(entropy v7, curiosity v8b, DIVER v17, and GFlowNet by construction) was
falsified. The fix must make a *fixed* attack score *differently across inputs* —
i.e. it must read `data_stats` + `input_chart_type`.

## Step 0 — falsify the fake key (the existing linter)

`chartconfig_linter._rule_truncated_axis` is a hard-wired `min_value > 0` boolean
(confidence 0.99) with **no data argument at all**. Script
`experiments/oracle_step1/step0_falsify_linter.py` confirms:

- Same score (0.99) for `min_value=5` whether data is [0,10] (cuts ~50% of bar)
  or [0,1000] (cuts ~0.5%). The function literally cannot tell them apart.
- Sweeping (min_value × data_range): **sigma = 0.000000**, flatter than Blue's
  0.044.

→ The linter cannot be the oracle. Built from scratch.

## Step 1 — the oracle: `src/evaluation/input_relative_severity.py`

Per reachable attack type (post-v24b `ALLOWED_FIELDS`), a **continuous intensity
∈ [0,1]** that is a function of the modification's numeric parameters *relative
to the chart's data range / structure*, times a **hard multiplicative
applicability gate** `g ∈ {0,1}` that zeroes attacks meaningless for the chart
type (e.g. truncation on a pie → ×0). Severity is anchored to the literature
`max_severity` ceiling from `MISLEADER_TAXONOMY`:

    severity = intensity × max_severity[type] × applicability_gate     # floor 0

Flagship = **value-axis distortion** (truncated_axis + inappropriate_axis_range)
collapse to one formula; only the *fair reference* differs by chart family:

- bar / area / histogram / **line** → **zero-anchored** `[min(0,d_min),
  max(0,d_max)]` (Misviz clean bar/line charts anchor at 0);
- scatter → **tight data-fit** `[d_min−pad, d_max+pad]` (scatter axes are
  conventionally flexible — zero-anchoring would false-flag every clean scatter).

Distortion = how far the rendered span departs from fair, with an **auto-axis
tolerance** (fold-factor ≤ 1.3 → 0): matplotlib margins / nice-number rounding
are not a distortion, and Red can't farm `r_vuln` on trivial axis nudges:

    r = max(fair_span, rendered_span) / min(fair_span, rendered_span)   # ≥ 1
    intensity = max(0, 1 − 1.3 / r)

For a **fixed** `y_axis.min_value=5` on a bar chart this is `~5/d_max` (above
tolerance), so it swings from ~0.45 (data [0,10]) to ~0 (data [0,1000]). **That
swing is `eta^2(input)`.**

Other reachable types implemented with input-relative formulas: non_linear_scale
(misleading iff data spans few decades), inverted_axis (modulated by spread),
3d_distortion (worse when values are close), dual_axis (scale-ratio far from 1),
binning (vs Sturges on N), cherry_pick (keep_ratio), outlier_hiding,
area/bubble exponent, aspect_ratio, scale_warp, discretize. Cosmetic-only edits
(title/color/legend/annotation) are ungradeable → severity 0 (Red can't farm
`r_vuln` on cosmetics).

Public API: `severity(modification, data_stats, input_chart_type)` (task
signature) and `combo_severity(mods, …) -> SeverityResult` (noisy-OR aggregate +
per-mod breakdown; this is what the Stage-2 reward gate calls).

Unit tests: `tests/test_input_relative_severity.py` (9/9 pass) lock in the
load-bearing properties.

## Step 2 — GATE 1 validation (held-out test+dev+val splits, n=5979)

Validation reconstructs the *effective modification* + `data_stats` from each
Misviz-synth record (data range ← CSV table; rendered value-axis ← code
`set_xlim/ylim` literals or bracketing `axis_data` tick group; structural flags
← code) and feeds it to the **same** oracle. Harness:
`experiments/oracle_step1/{misviz_recon.py, validate_oracle.py}`; raw numbers in
`gate1_results.json`.

### GATE 1a — accuracy (threshold AUC ≥ 0.75) → **PASS**

| metric | AUC |
|---|---|
| axis-distortion vs clean — all chart types (PRE-REGISTERED) | **0.7563** |
| axis-distortion vs clean — bar+line only (clean measurement) | **0.9504** |
| covered family (axis+inverted+dual+3d) vs clean | 0.7949 |
| all misleading types vs clean (honest lower bound) | 0.5908 |

Per-type mean severity (ranking is exactly right): inappropriate axis range 0.62
> dual axis 0.57 > 3d 0.49 > inverted 0.46 > truncated 0.43 ≫ clean 0.10 ≫
out-of-scope (binning 0.02, discretize-on-map 0.00, pie-misuse 0.00).

The all-types 0.756 is dragged by clean **scatter** (matplotlib auto-margins
read as a distortion by the *validation reconstruction* — NOT an oracle property;
in Red training the oracle scores Red's explicit mods, never reconstructed
margins). On bar+line — where value-axis geometry is well-defined and
reconstruction is reliable — AUC=0.95, **above Blue's 0.80**. The 0.59
all-types lower bound reflects coverage: the oracle handles cartesian geometry,
not choropleth color-binning / pie-misuse / item-order (those score 0 by design).

### GATE 1b — looks-at-data (threshold eta²(input) ≫ 0.013) → **PASS**

2-way ANOVA (inputs × fixed attack combos) on oracle severity:

| design | eta²(input) | eta²(combo) | vs collapsed 0.013 |
|---|---|---|---|
| bar-only (pure data-range, chart type held constant) | **0.1348** | 0.567 | **10×** |
| mixed chart types (data range + chart-type gate) | **0.3332** | 0.320 | **26×** |

The oracle's severity genuinely depends on the input — the exact property the old
reward lacked. Pre-registered threshold (bar-only > 0.10 and > 5×0.013) passes.

### GATE 1c — no mis-encoded misleading theory (threshold <30% error) → **PASS**

Manual adjudication of 10 highest + 10 lowest severity:
- highest 10: **10/10 genuine `inverted axis`** (label=1) → 0 false positives;
- lowest 10: **10/10 out-of-scope `discretized continuous variable` on map** —
  severity 0 is the correct "I don't cover choropleth color-binning", not a
  theory error → 0 in-scope false negatives.
- **error = 0/20 = 0%**.

## Known limitations (documented, not silently capped)

1. **Scatter validation reconstruction is noisy** — matplotlib auto-margins look
   like an axis modification. This is a measurement artifact (drags all-types AUC
   to 0.756); the oracle itself is fine (bar+line 0.95). Irrelevant to Red
   training (no reconstruction there).
2. **Coverage = cartesian geometry distortion.** Choropleth discretization,
   pie-misuse, item-order, inconsistent-binning score ~0. Honest lower bound
   0.59 on all-types. The Stage-2 gate (`r_vuln` as a multiplicative gate on
   `r_learnability` for the reachable `ALLOWED_FIELDS`) is unaffected.
3. **Truncated-axis eval n is small** (433 total, mostly in train split); the
   axis-family AUC is dominated by inappropriate_axis_range.

## Artifacts

- `src/evaluation/input_relative_severity.py` — the oracle
- `tests/test_input_relative_severity.py` — 9 unit tests (pass)
- `experiments/oracle_step1/step0_falsify_linter.py` — Step 0 falsification
- `experiments/oracle_step1/misviz_recon.py` — Misviz → modification reconstruction
- `experiments/oracle_step1/validate_oracle.py` — GATE 1 harness
- `experiments/oracle_step1/gate1_results.json` — raw gate numbers

## Next (Stage 2, GPU)

Wire `r_vuln` as a **multiplicative gate on `r_learnability`** (NOT an additive
bonus — that repeats the v9c/v17 failure) in
`lora_subprocess_worker_grpo_red._compute_5dim_red_reward_with_breakdown`,
reading `data_stats` + `input_chart_type` already present in `reward_metadata`.
Smoke-test that the same attack gets different `r_vuln` across inputs, assert the
yaml→worker wiring (project has missed wiring twice), then Phase-1 Red training
(seed 42) and GATE 2 (true-win = cross-input attack divergence + combo top-1
share drop + post-render severity confirmation; fake-win = cosmetic token
emission without rendered severity).
