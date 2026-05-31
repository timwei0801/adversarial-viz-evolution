# Oracle Stage 2 — GATE 2: r_vuln gate fires correctly, but Red does NOT branch cross-input

**Date:** 2026-05-31
**Branch:** feature/v25-oracle-input-relative-severity
**Verdict: GATE 2 = 沒變 (NO cross-input branching). STOP — do not proceed to Stage 3, do not self-tune.**

This is the honest, rigorous negative the task brief anticipated as a valid
outcome ("oracle 對但紅方仍塌縮 → 機制發現"). The oracle makes the *reward*
input-relative (Stage 1 GATE 1b proved eta²(input) 0.13–0.33), and the gate
fires correctly per rollout — but Red's *policy* does not exploit it. The
blocker is localized precisely to **GRPO advantage degeneracy on collapsed
groups**, below the reward-shaping layer.

---

## What was run

`r_vuln` = the Stage-1 input-relative severity oracle, wired as a
**multiplicative gate** on `r_learnability` (NOT additive — additive repeats
v9c/v17): `r_learnability_eff = r_learnability × r_vuln`, where `r_vuln` =
`combo_severity(Red's attack, this chart's data_stats, input_chart_type)`. Hard
×0 for chart-type-inapplicable attacks (truncation on a pie → 0).

- Wiring asserted end-to-end before any GPU (13/13, `assert_rvuln_wiring.py`):
  same attack → r_vuln 0.705 on data[0,60] vs 0.000 on data[0,5000]; pie
  truncation → 0; flag-off byte-identical; 49 reward tests still pass.
- **Isolated** config (`exp25grpo_oracle_step4_full.yaml`): oracle ON, every
  other diversity/input mechanism OFF (GAPO 0, DIVER 0, v9c input-aware 0 +
  fixed-baseline false, empirical-success 0), frozen Step-3 vision-LoRA critic
  (0.83). So any cross-input branching is attributable to the oracle alone.
- 30 epochs, seed 42, VL-3B Red, dual-GRPO (1 GRPO step/epoch). 240 per-rollout
  records logged across 8 chart types (23–36 each).

A 10-ep pilot (n=80) first smoke-tested the mechanism: the gate visibly fires
(pie cartesian attacks → r_vuln 0; bar/line → 0.66/0.71). A naive cross-input JS
divergence *looked* like a win (0.79), but the permutation null test (below)
correctly flagged it as the diversity confound.

## GATE 2 result (n=240, 30 ep)

### Cross-input branching: FAILED (robust across granularities)

The load-bearing control is a **permutation null test**: shuffle the chart-type
labels K times and recompute mean pairwise JS divergence between chart types. If
observed ≈ shuffled, the apparent "divergence" is just global diversity ×
sparsity, NOT input-conditional branching.

| test | observed JS | null (shuffled) | p-value | conclusion |
|---|---|---|---|---|
| combo-level (full attack set) | 0.767 | 0.770 | **0.576** | not significant |
| attack-type-level (flattened) | 0.075 | — | **0.206** | not significant |

Top emitted attack-types are **near-identical across all 8 chart types**
(color_manipulation, baseline_manipulation, missing_axis_labels,
non_linear_scale, legend_manipulation dominate *every* type). Red emits the same
attack palette regardless of which chart it sees — the cross-input collapse is
intact.

### Non-cartesian charts: no migration to applicable attacks

| group | n | mean r_vuln | applic_frac | epoch trend |
|---|---|---|---|---|
| cartesian (bar/line/scatter/area/hist/grouped) | 181 | 0.548 | 0.84 | +0.006/ep (0.48→0.64), p=0.063 |
| non-cartesian (pie/box) | 59 | 0.206 | 0.29 | −0.005/ep (declining) |

The applic_frac gap (0.84 vs 0.29) is **fully explained by a fixed
cartesian-heavy policy** (cartesian attacks apply to cartesian charts, not pie)
— no branching needed to produce it, and the null test confirms no branching
exists. Non-cartesian applicability does not rise; if anything it declines.

The one weak positive: cartesian r_vuln rises +0.006/ep (p=0.063, marginal,
0.48→0.64) — a *hint* the oracle nudges Red toward more-severe cartesian attacks
(within-cartesian severity/data-range adaptation), but it is marginal, possibly
validity-driven, and is NOT the chart-type branching GATE 2 required.

## Root cause — GRPO advantage degeneracy on collapsed groups

**22/32 (69%) of non-cartesian (epoch, chart) groups have EVERY rollout at
r_vuln = 0** → `r_learnability_eff` has zero within-group variance → the GRPO
group-relative advantage `(r − mean)/std` for that dimension is **zero** → no
gradient pushes Red toward input-applicable attacks on exactly the charts where
branching is needed.

The multiplicative gate can only *reinforce* an input-applicable attack that
**already appears** in a group's 8 rollouts; it cannot *create* the exploration
to discover one. When the whole group is collapsed to cartesian attacks on a
pie, the gate zeroes uniformly and is silent.

**Precision correction (2026-06-01):** this run used `use_ngrpo: true`, so the
all-zero pie groups did NOT get an exactly-zero advantage — NGRPO's virtual-max
calibration lifts them to **−0.353 uniform** across all 8 rollouts (verified in
`ngrpo_advantage.py`). But uniform = zero *within-group* spread = **no
discriminative gradient** toward applicable attacks; it suppresses the whole
collapsed group equally. So the bottleneck is sharper than "zero advantage": even
with the advantage-layer fix (NGRPO) ALREADY active, an all-incorrect group gives
no signal pointing at an unseen applicable attack. Conversely, the moment ONE
applicable attack appears in a group, NGRPO already reinforces it correctly
(+1.19 vs −0.68 for the rest). This is why advantage-layer patches (NGRPO ✓ here;
GOPO ✓ failed v22; RL-ZVP/Sign = same class) cannot fix branching, and why the
real fix is off-policy injection of the missing applicable attack (see
`docs/research/2026-05-31-grpo-advantage-degeneracy-literature.md`).

This is the **same failure mode** as GAPO (v19b: "when 8/8 group rollouts emit
the same combo, the penalty is constant within group → cancels in the GRPO
advantage → zero gradient") and the full literature stack (v19d). The blocker is
GRPO's group-relative advantage normalization, structurally **below** the
reward-shaping layer — so no reward design (oracle, GAPO, DIVER, RAE) can move it.

## What this CLOSES (thesis value)

GATE 1 proved the input-agnostic-reward hypothesis was correct at the reward
level (the oracle restores eta²(input) from 0.013 to 0.13–0.33). **GATE 2 proves
input-relative reward is NECESSARY BUT NOT SUFFICIENT**: with a correct,
validated, input-relative oracle and every confounder isolated off, Red *still*
collapses cross-input because GRPO advantage degeneracy on collapsed groups
prevents the policy from exploiting the signal. This localizes the cross-input
collapse precisely to the **GRPO advantage layer**, not the reward — a cleaner,
more fundamental result than "the reward was input-agnostic." It triangulates
with v19b/v19d (the same degeneracy under different reward shaping) into a
single structural conclusion.

## Per the one-dragon rule

GATE 2 is a "沒變" (no-change) outcome → **STOP and report. Do NOT proceed to
Stage 3 (co-evolution). Do NOT self-tune** (e.g. bump grpo_max_steps, switch
shapes, or add exploration bonuses to force a pass — the mechanism is structural,
so those would be cosmetic rescues the rule forbids).

The mechanism (advantage degeneracy on collapsed groups) is structural, not a
training-budget issue: more epochs cannot add gradient where the within-group
variance is identically zero. 30 ep is the task's sanctioned upper bound.

## Artifacts

- Wiring + gate: `src/training/lora_subprocess_worker_grpo_red.py`
  (`_compute_5dim_red_reward_with_breakdown`, `_make_reward_fn` per-rollout log)
- `src/training/trainer.py` (TrainerConfig.red_vuln_oracle_enabled + both
  prompt-metadata builds), `experiments/exp7_vl7b_adversarial.py`
- `experiments/oracle_step1/assert_rvuln_wiring.py` (13/13)
- `experiments/configs/exp25grpo_oracle_step4_{pilot,full,off}.yaml`
- `experiments/oracle_step1/gate2_rigorous.py` (permutation null test)
- Data: `outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl` (240 rollouts)
- Trainer result: `experiments/results/exp25grpo_oracle_step4_full_seed42_20260531_064829.json`

## Optional next steps (USER decision — not auto-run)

1. **OFF-baseline A/B** (`exp25grpo_oracle_step4_off.yaml`, ~50 min) to confirm
   ON ≈ OFF cross-input structure. (The within-ON null test already establishes
   the negative; this is confirmatory.)
2. If the goal is to *force* exploration past advantage degeneracy, that needs an
   architectural change (e.g. cross-group novelty / off-policy applicable-attack
   replay), which is a NEW research line beyond this oracle's scope — and the
   project's prior evidence (v19b/v19d) suggests it is the real wall.
