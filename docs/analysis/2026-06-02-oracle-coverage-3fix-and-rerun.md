# v25-oracle coverage — 3 fixes + GATEs + clean Red re-run

**Date**: 2026-06-02
**Branch**: `feature/v25-oracle-input-relative-severity`
**Scope**: matplotlib synthetic charts (Misviz-synth) ONLY. No real-chart (ChartQA/HTP) generalisation in any verdict.
**Commits**: render prereq `44fd921`; Fix1 `bc6135a`; Fix2 `48f74c9`; Fix3 `d3bd507`.
**Interpreter**: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python` (the `/Users/weiqihong/...` path in the task brief is the Mac path in CLAUDE.md and does not exist on this server).

---

## Why

Root cause of Red input-agnostic mode-collapse on synth charts: the oracle
(`input_relative_severity.py`) was **data-starved** — `trainer.py` fed it only
`{y_field:{min,max,mean,std}}` (one value column), so every attack that depends
on the X domain / a 2nd series / the raw distribution had no input to read and
was forced FLAT (`eta²(input)=0`). A flat reward term forces Red to flatten →
re-collapse. (Fixing rendering alone only recovered ~2%; the bottleneck is oracle
coverage, not rendering — see `2026-06-01-render-fixes-and-training-reach.md`.)

**Iron rule (anti-flat, from the linter lesson):** every new/patched severity
cell must prove it is genuinely input-relative — `eta²(input) >> 0.013` AND ≥3
unit tests where the SAME attack scores `>5×` differently across inputs (AUC≥0.75
where the Misviz reconstruction can emit the attack). **Any reduces-to-flat
formula is REJECTED, not added** (it would build a new attractor and re-collapse
Red).

---

## Fix 1 — feed COMPLETE data to the oracle + input-relative cells  (commit bc6135a)

`build_data_stats_from_df` (shared by trainer + bench) computes the full context
once: per-column stats + `__meta__` {x_type, x_values, 2nd series + Pearson r,
raw value arrays}. The **filtered single-column `data_stats` is kept UNCHANGED
for the SFT prompt** (verified byte-identical — `build_sft_aligned_user_message`);
a separate `data_stats_full` carries the richer context to the oracle ONLY. Both
GRPO callsites in `trainer.py` build it; the worker r_vuln call consumes it.

### GATE 1 (honest, per cell)

| cell | eta²(input) | unit >5× | AUC | verdict |
|---|---|---|---|---|
| **aspect_ratio** (banking-to-45, fair=span_y/n_pts) | **0.458** | **17.0×** | N/A (no Misviz label) | **PASS** |
| **scale_warp** (tanh(cv) + breakpoint-in-range gate) | **0.886** | **7.4×** | N/A (recon can't emit) | **PASS** |
| **dual_axis** (honest ratio span1/span2 + Pearson r) | **0.365** | **∞** | 0.795 (covered-family) | **PASS** |
| chart_type_mismatch (X semantic type) | 0.044† | 18.0× | 0.66† | PARTIAL |
| binning (Sturges + gap-separated multimodality) | 0.159 | 2.5× | N/A | PARTIAL |
| baseline_shift (axis-distortion + closeness) | 0.180 | 1.6× | axis-family | PARTIAL |
| inconsistent_intervals (X-gap irregularity) | 0.000‡ | ∞ | N/A | PARTIAL |

- **3 clean PASS** (eta² ≫ 0.013 AND unit >5×).
- **NONE reduces-to-flat** — all strictly beat their old `eta²≈0` versions.
- † `chart_type` formula is correct (unit 18×) but its **bench** eta²/AUC are
  bottlenecked by the CSV reconstruction losing the X dtype; the trainer sees the
  real DataFrame, so x_type detection there is more reliable than the bench's.
- ‡ `inconsistent_intervals` discriminates perfectly when triggered (∞) but is
  **dormant** on real Misviz line charts (regular year-x → eta²=0). It scores ~0
  unless the input actually has irregular numeric x, so it cannot create a flat
  attractor.
- **No flagship regression**: re-running `validate_oracle.py` post-fix is
  BYTE-IDENTICAL to banked GATE 1a/1b (`auc_axis 0.7563`, `eta² 0.135/0.333`).

Harness: `experiments/oracle_step1/validate_oracle_coverage.py` →
`gate1_coverage_results.json`.

---

## Fix 2 — renderer honours config.color discretize + input-relative severity  (commit 48f74c9)

The matplotlib heatmap hard-coded `cmap='YlOrRd'` and NEVER called the
`_apply_color_discretize` helper (defined but dead) → colour-discretization
attacks were a silent no-op. Now the heatmap applies discretization when
`config.color.discretize_continuous` is set; the oracle's `_discretize_intensity`
is input-relative (modulated by colour-variable spread, `tanh(cv)`), gated to the
continuous-colour family (map/heatmap/scatter) instead of the cartesian set.

### GATE 2
- render-diff: discretize-ON vs baseline **EFFECTIVE** (MSE>0); OFF byte-identical (regression).
- severity: heatmap high_cv 0.785 vs low_cv 0.358 (**2.19×**, input-relative via cv); gated to 0 on bar/line.
- regression: 47 render + oracle unit tests pass.
- **Honest caveat**: continuous-colour charts (heatmap/scatter) are NOT in the
  test-set training distribution (bar/line/pie/scatter categorical), so this is a
  correctness/completeness fix with limited direct effect on the collapse problem.

---

## Fix 3 — real sample_data through Blue/Red render path + parity + data-relative cherry/outlier  (commit d3bd507)

PATH-MISMATCH: `data.*` attacks were rejected on the Blue path AND the Red path
applied without `data=` and built its OWN minimal frame (a different generator
than Blue) → Red & Blue rendered DIFFERENT, mostly UN-attacked charts. Now the
REAL `sample_data` rides the pipeline end-to-end (trainer serialises → /critique
payload → `render_attack_image` + Red render both apply WITH data and render the
mutated frame; head-critic server threaded too). Oracle cherry/outlier severity
reads `__meta__.primary_values`: cherry = best-case kept-subset mean drift vs full
mean (spread units); outlier = clipped-point leverage on the mean.

### GATE 3
- **parity**: Red path render == Blue path render **BYTE-IDENTICAL (MSE 0.000)**.
- effective: cherry_pick on Blue path EFFECTIVE (MSE 7871 vs baseline).
- severity: cherry `eta²_input 0.298`, outlier `0.681` on real Misviz (≫0.013).
- regression: 68 oracle + freeform-data + rendering tests pass.

---

## Phase 2 — clean Red re-run (IN PROGRESS)

First test of mode-collapse under clean conditions: oracle sees complete data +
attacks actually render + Red/Blue see the same chart. Config
`exp25grpo_oracle_step4_pilot.yaml` (10-ep, seed 42, frozen Step-3 vision-LoRA
critic 0.83, `red_vuln_oracle_enabled`), launched via
`exp7_vl7b_adversarial.py --config ... --seed 42`.

### Pre-fix baseline (`outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl`, 240 rollouts, 30-ep)
| metric | baseline |
|---|---|
| combo top-1 share | 0.121 (top = empty combo) |
| combo entropy | 4.542 (141 distinct combos) |
| **r_vuln dead-zone (r_vuln<0.01)** | **0.296** (71/240) |
| per-chart-type distinct combos | area20 bar30 box24 gbar23 hist31 line23 pie29 scatter24 |
| mean r_learnability_eff | 0.1316 |

### Verdict criteria (honest, all three publishable)
- **BREAKTHROUGH**: collapse materially loosens — top-1 share drops, cross-input
  (per-type) branching appears, dead-zone falls sharply, dead arms revived.
- **PARTIAL**: effective attack surface / diversity improves but residual collapse.
- **PERSIST**: dead-zone falls but collapse unchanged → collapse is NOT coverage,
  it's a deeper policy/reward issue (coverage confound cleanly removed).

*(Re-run metrics + verdict to be appended on completion. Caveat: this pilot is
10-ep vs the 30-ep baseline; distribution metrics are comparable but a matched
30-ep run is the clean apples-to-apples follow-up.)*
