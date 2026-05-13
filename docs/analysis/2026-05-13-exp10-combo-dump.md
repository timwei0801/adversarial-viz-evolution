# exp10 ep23-29 combo identity dump

**Run:** `experiments/results/exp10_action_vocab_full_seed42_20260513_115649.json` (commit `749299c`)
**Compared against:** v9c-full (`exp9c_fixed_baseline_full_seed42_20260512_060115.json`)
**Source:** `logs/exp10_action_vocab_full_seed42/episodes/episodes_epoch_*.json` (per-episode dumps)

## Verdict: **PASS-flavor** (with a taxonomy caveat)

The top-1 combo in ep23-29 is **`color_manipulation + truncated_axis`** — **identical** to v9c's top-1.
v10 dilutes the attractor's share by ~6%, but does not displace it; the attractor's identity is unchanged.

There is one important caveat: the **6 new-action fields are not in
`_FIELD_TYPE_SIGNATURES`** in [`novelty_classifier.py`](../../src/agents/red_agent/novelty_classifier.py#L61), so new-action emits do not contribute
misleader types to `strategy_combo`. Whether that's a "true" PASS-flavor or a
hidden NEUTRAL-flavor depends on whether one counts behavior the taxonomy can't
see.

## Method

`logs/exp10_action_vocab_full_seed42/episodes/episodes_epoch_NNNN.json` contains
per-episode entries with `strategy_combo` (sorted misleader-type list),
`detected` (Blue's call), `misleader_type`, etc. This is the exact source the
trainer uses to compute `combo_top1_share`.

Negative samples (non-attacks injected by `negative_sample_ratio=0.2`) have
`strategy_combo=[]` and `misleader_type='none'`; they are excluded from the
attack-combo distribution. After exclusion, dump-based `combo_top1_share`
matches the JSON to within rounding (ep23-29: dump 0.435 vs JSON 0.432).

## ep23-29 combo distribution (top 10, attacks only)

v10 (n=329 attack episodes, red_won=40/329=12.2%):

| combo | n | share | red_won |
|---|---|---|---|
| color_manipulation+truncated_axis | 143 | 0.435 | 10/143 (7.0%) |
| truncated_axis | 35 | 0.106 | 3/35 |
| baseline_manipulation+color_manipulation+truncated_axis | 13 | 0.040 | 0/13 |
| cherry_picking+color_manipulation+truncated_axis | 12 | 0.036 | 1/12 |
| color_manipulation+non_linear_scale+truncated_axis | 10 | 0.030 | 1/10 |
| baseline_manipulation+truncated_axis | 7 | 0.021 | 2/7 |
| misrepresentation | 6 | 0.018 | 2/6 |
| cherry_picking | 6 | 0.018 | 3/6 |

v9c (n=324 attacks, red_won=33/324=10.2%):

| combo | n | share | red_won |
|---|---|---|---|
| color_manipulation+truncated_axis | 150 | 0.463 | 10/150 (6.7%) |
| cherry_picking+color_manipulation+truncated_axis | 15 | 0.046 | 3/15 |
| color_manipulation+non_linear_scale+truncated_axis | 12 | 0.037 | 0/12 |
| cherry_picking+truncated_axis | 12 | 0.037 | 1/12 |
| truncated_axis | 9 | 0.028 | 1/9 |
| non_linear_scale+truncated_axis | 9 | 0.028 | 0/9 |
| cherry_picking+color_manipulation+legend_manipulation+truncated_axis | 7 | 0.022 | 2/7 |
| cherry_picking | 6 | 0.019 | 1/6 |

## Top-1 identity check

| | v9c | v10 |
|---|---|---|
| top-1 combo | color_manipulation+truncated_axis | color_manipulation+truncated_axis |
| top-1 share (ep23-29) | 0.463 | 0.435 |
| top-1 success (Red won) | 6.7% | 7.0% |
| unique combos in window | 71 | 69 |
| diversity (1 − top-1 share) | 0.537 | 0.565 |

- **is_old_attractor (baseline+color+truncated)?** **NO** — the v9c attractor is
  `color+truncated` (size 2), not `baseline+color+truncated` (size 3, the
  pre-v9 attractor referenced in earlier prompts). The size-3 combo
  appears only at 4.0% in v10 ep23-29 (and at 0% in v9c's top-10).
- **contains new action type?** **NO** — but see Taxonomy gap below.

## Taxonomy gap: new actions are invisible to `strategy_combo`

The 6 v10 new-action fields are not in
`_FIELD_TYPE_SIGNATURES` (lines 61-117 of
[`novelty_classifier.py`](../../src/agents/red_agent/novelty_classifier.py#L61)):

- `chart_type` — missing
- `data.dual_axis_scale_ratio` — missing
- `data.area_scale_exponent` — missing
- `data.bubble_scale_exponent` — missing
- `data.binning_bin_count` — missing
- `data.aggregation_method` — missing

The classifier returns these as `novel_fields` (logged in the `novel(...)` part
of `Novel candidate recorded:` lines) but does NOT add a corresponding
`MisleaderType` to `matched_types`. Because
`strategy_combo = list(novelty_result.matched_types)`
([`agent.py:1011`](../../src/agents/red_agent/agent.py#L1011)),
new-action behavior is silently dropped from the combo metric.

**Quantitative scale of the invisible behavior** — emit counts across all 30
epochs (from log `grep`):

| new action | emits | (out of ~1440 attacks) |
|---|---|---|
| `data.dual_axis_scale_ratio` | 221 | 15.3% |
| `data.binning_bin_count` | 94 | 6.5% |
| `chart_type` | 39 | 2.7% |
| `data.area_scale_exponent` | 31 | 2.2% |
| `data.aggregation_method` | 23 | 1.6% |
| `data.bubble_scale_exponent` | 21 | 1.5% |
| **total emits** | **429** | **~30% prevalence** |

So Red did materially exercise the expanded vocabulary — about 30% of all attacks
contained at least one new-action emit. But `strategy_combo` only saw the
*orthogonal* part of those episodes (e.g. if Red also touched `y_axis.min_value`
in the same episode, that contributed `truncated_axis` to the combo while the
new-action field contributed nothing).

## Old-attractor share over time

Old big attractor `baseline_manipulation+color_manipulation+truncated_axis`
share per epoch (v10):

| epoch range | share (mean) |
|---|---|
| ep0-9 | 0.0335 (≈3.3%) |
| ep10-19 | 0.0235 (≈2.4%) |
| ep20-29 | 0.0288 (≈2.9%) |

The size-3 combo never gained traction in v10 (or in v9c). The dominant
attractor is the size-2 `color+truncated` throughout. No epoch had >7% of
attacks using the size-3 combo.

## Interpretation

**Strict reading (combo-metric only): PASS-flavor.** Top-1 combo identity is
unchanged, top-1 share dropped 6%, ep23-29 mean dropped from 0.459 to 0.432 —
v10 dilutes the attractor without displacing it. Finding 17 holds.

**Behavior-aware reading: between PASS and NEUTRAL.** Red materially exercises
the new action vocabulary (~30% of attacks emit a new-action field), but the
misleader-type taxonomy's field signatures don't cover those fields, so the
behavior is invisible to `strategy_combo`. We can't yet say from this run
whether new-action-bearing episodes would have shifted the top-1 *if* the
taxonomy had tracked them. Closing the taxonomy gap (adding the 6 new fields to
`_FIELD_TYPE_SIGNATURES`) is a prerequisite for any future v10 follow-up to
distinguish the two readings.

## Recommended next steps for paper

1. **Finding 17 update (PASS narrative):** "Expanding the action vocabulary
   reduces the attractor's share by ~6% (0.463 → 0.435) without displacing its
   identity. The dominant combo `color_manipulation+truncated_axis` persists
   across v9c and v10 30-epoch runs, suggesting mode collapse is robust to
   action-space expansion when the existing actions remain available."

2. **Acknowledge taxonomy limitation:** "v10 added 6 manipulator types
   (dual-axis, area/bubble scaling, binning, aggregation, chart-type mismatch)
   to the freeform vocabulary, but the field-to-type signature map in the
   novelty classifier was not updated, so 30% of attacks containing new-action
   emits are taxonomically invisible. This is a known limitation; resolving it
   is needed before any combo-identity claim about v10-specific behavior."

3. **Optional follow-up experiment (out of scope for current paper unless
   reviewer asks):** v10b — same vocab, but with `_FIELD_TYPE_SIGNATURES`
   patched to cover the 6 new fields. Re-run 30 epochs and re-measure the
   combo distribution. This would distinguish "the attractor is robust" from
   "the metric can't see the shift."
