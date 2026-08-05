# Task B — Per-chart-type calibration scout (zero-GPU)

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Scope:** pure offline analysis. **No GPU, no training, no model, no inference re-score.**
**Script:** [experiments/scout/per_chart_type_calibration_scout.py](../../experiments/scout/per_chart_type_calibration_scout.py)
**Data:** [per_chart_type_calibration_scout.json](../../experiments/scout/per_chart_type_calibration_scout.json)

## The question

Blue's confidence = `max` over 28 head sigmoids; the Red reward is the "tent"
`r_learnability = 4·c·(1−c)` (peak at c=0.5, paying Red to keep Blue *uncertain*).
On saturated chart types (notably **pie**) Blue's conf is pinned at ~0.99 → tent ≈ 0
**and** nearly constant within the type → the GRPO advantage `(r − group_mean)/group_std`
degenerates. The proposed (high-risk, retrain) fix is a **per-chart-type recalibration**
of conf before the tent. **Would it recover a real within-group gradient?** This scout
answers offline, so we know whether to risk the retrain.

## Method (audited, reproducible)

- Source: `outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl` (primary, 240 rows =
  30 ep × 8 rollouts; matches the prior committed `blueconf_by_charttype` audit) +
  `outputs/exp25grpo_oracle_rerun_postfix/rvuln_all.jsonl` (cross-check).
- **Exclusions (the "gradient-table" lesson):** keep only rows where Blue scored a
  real rendered image — `conf_source == 'head'` **and** not a render-failure
  (`_audit_common.is_real_blue_row`). Keyword-fallback, `ambiguous`, and render-fail
  rows are dropped and counted. There is no `fallback` flag in the log; it is
  reconstructed from the bf16/keyword-grid test + the tent-zeroing test, exactly as
  `experiments/oracle_audit/_audit_common.py` does.
- **Pipeline validated:** `tent(blue_conf) == stored r_learnability` for **210/210**
  clean head rows that applied an attack — confirms we read the right column and the
  exact trainer formula.
- Both tents reported: actual `4·c·(1−c)` (trainer) and the linear `max(0,1−|c−0.5|·2)`
  quoted in the task brief — **conclusions identical**. (The brief's "tent at trainer.py
  ~6697" is the linear form; the code actually uses `4·c·(1−c)` at
  `lora_subprocess_worker_grpo_red.py:887`. Both are concave, peak at 0.5, zero at the
  extremes; the std comparison is qualitatively the same.)
- Simulated calibration: per-type **rank/empirical-CDF** remap and **z-score→normal-CDF**
  remap of conf, then tent → within-type `r_learnability` std (pre vs post).

## Result — primary dataset (step4_full), `4·c·(1−c)`

| type | n_head | conf_std | range | n_distinct | **pre r_std** | post_rank | post_z | between-combo conf_std | saturated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|
| **pie** | 28 | **0.007** | 0.027 | **7** | **0.026** | 0.272 | 0.285 | **0.007** | **SAT** |
| line | 23 | 0.326 | 0.987 | 20 | 0.350 | 0.301 | 0.284 | 0.328 | – |
| scatter | 26 | 0.405 | 0.986 | 19 | 0.318 | 0.299 | 0.189 | 0.398 | – |
| bar | 32 | 0.327 | 0.899 | 20 | 0.369 | 0.297 | 0.277 | 0.324 | – |
| area | 20 | 0.407 | 0.956 | 14 | 0.352 | 0.297 | 0.190 | 0.407 | – |
| box | 26 | 0.385 | 0.975 | 15 | 0.288 | 0.292 | 0.256 | 0.389 | – |
| grouped_bar | 30 | 0.293 | 0.899 | 23 | 0.383 | 0.301 | 0.264 | 0.268 | – |
| histogram | 32 | 0.291 | 0.995 | 24 | 0.245 | 0.301 | 0.272 | 0.298 | – |

**Cross-check (rerun_postfix) is identical in shape:** pie alone saturated
(conf_std 0.005, range 0.019, n_distinct 4, between-combo 0.005); every other type has
conf_std 0.14–0.46 with between-combo conf std ≈ its raw std (conf tracks the attack).

## GATE B — verdict: **FAIL (路死 / path dead)**

Two independent findings, both pointing the same way:

**1. The PASS premise is false for the cartesian-main types.** bar/line/scatter are
NOT saturation-compressed: raw conf_std = 0.33/0.33/0.41 and pre-calibration within-type
`r_std` = 0.37/0.35/0.32 — already far from 0. They carry full dynamic range, and their
conf *tracks the attack combo* (between-combo conf std ≈ raw std). They already have
within-group reward variance, so they are **not the bottleneck and need no per-type
calibration**. (The gate's PASS condition — "post-cal std ≫ pre-cal ~0 on bar/line/
scatter" — cannot even apply, because pre-cal is not ~0.)

**2. The one genuinely saturated type (pie) cannot be re-spread — calibration only
manufactures noise.** pie conf is pinned in [0.973, 1.0] with std 0.007, only **7
distinct bf16 values across 28 rollouts**, and **between-combo conf std = 0.007**: Blue's
score does NOT move with the attack within pie. So pie's pre-cal `r_std` ≈ 0.026 (≈ 0,
advantage degenerate) — and there is no real within-pie ordering to exploit.

> **Why post-cal std is a trap (the honesty guard).** A per-type rank/z-score remap
> mechanically stretches *any* distinct-valued set to ~uniform. The within-group std of
> the tent over Uniform(0,1) is a **mathematical constant ≈ 0.298** (`4U(1−U)`,
> U∼Uniform). And indeed every well-populated type's post_rank std lands at **0.29–0.30
> regardless of its raw conf_std (which spans 0.007 → 0.41)** — pie's manufactured 0.272
> is the *same artifact* as scatter's 0.299. The post-cal "spread" for pie is bf16
> quantisation jitter on 7 indistinguishable "Blue is 99% sure" rollouts, stretched to
> look like a gradient. Feeding that into GRPO trains Red on **rounding noise, not attack
> quality.** Hence post-cal std is NOT valid evidence; the raw conf std + attack-tracking
> are, and by those pie is dead.

Net: per-type calibration neither helps where signal exists (it would even compress
bar/line/scatter's existing gradient toward the same ~0.30) nor recovers it where it is
missing (pie). **The pie saturation is a genuine frozen-critic ceiling.**

## Is per-chart-type calibration worth investing in? — **No.**

Do **not** wire per-chart-type calibration into the trainer, and do **not** spend a
retrain on it. The zero-GPU evidence is robust across both logged runs and the formula
is validated against the trainer's own output (210/210). The honest publishable
conclusion (the "零-GPU 換確定論文結論" outcome):

> The frozen v25cls critic **saturates to conf ≈ 0.99 ± 0.007 on pie** with only ~4–7
> distinct values that do not vary with the attack — so the learnability tent collapses
> to a near-constant ~0 within pie and no monotonic recalibration of confidence can
> restore a discriminative within-group gradient. On the cartesian chart types the
> critic is *not* saturated (conf spans the full range and tracks the attack), so the
> global threshold is not the limiting factor there either. The bottleneck is the
> frozen critic's representation on saturated chart types, which lies below the
> reward-shaping / threshold layer — consistent with the project-wide "binary policy
> collapse is structural" finding.

If the pie/saturation gradient is ever to be unblocked, it requires a *representation*
change (encoder unfreeze / multi-label calibration retrain, already scoped as Option C
elsewhere), **not** a per-chart-type threshold remap. That is a high-risk model-training
question and explicitly out of scope here.
