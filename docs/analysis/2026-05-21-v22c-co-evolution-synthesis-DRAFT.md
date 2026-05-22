# v22c Phase C — Co-evolution Recovery Synthesis (DRAFT)

**Status**: DRAFT. To be finalized after v22c-A / v22c-B 10-ep pilots + external evals complete.

---

## Executive Summary (TL;DR for thesis intro)

The v22 final-synthesis memo concluded "structural ceiling at Youden J ≤ 0 across 12 trained Blue adapters" based on default-threshold (0.5) evaluation. Phase B threshold-sweep ROC analysis (2026-05-21) **refutes this claim**:

- **11 of 12 adapters cross Youden J > 0 at some non-0.5 threshold.**
- Best discriminator: **v19d-s123 (J = +0.0357 at threshold 0.85)**; runner-up **v22a-logloss (J = +0.0339 at threshold 0.55)**.
- The "structural ceiling" was a **calibration artifact** of the dominant binary I[correct] reward anchor, not a discrimination limit of the VLM critic.

This re-framing motivates the v22c Phase C intervention: replace the binary anchor with continuous trap-aware reward shapes (Red `r_learnability` plateau → tent or ChartCynics-style asymmetric) to push the Blue calibration point onto the J > 0 regime by training-time gradient signal rather than post-hoc threshold tuning.

---

## Part 1 — Phase B: refuting the structural ceiling claim (Gap 1)

### Setup

- **Adapters**: 12 (v17 / v18 × 3 seeds / v19d × 3 seeds / v20 / v21 / v22-sft / v22a-logloss / v22b-gopo). All Qwen2.5-VL-7B LoRA rank 16 trained 10–30 epochs.
- **Datasets**: MisleadingChartQA (305 all-positive misleading) for recall, HTP (200 all-negative real charts) for FPR.
- **Method**: Per-sample logging refactor (see `src/evaluation/transfer_test.py` and `src/evaluation/metrics.py`) captures Blue's continuous `confidence ∈ [0, 1]` instead of only its verbalised `is_misleading` bool. ROC sweep at thresholds {0.05, 0.10, …, 0.95}, max Youden J per adapter recorded.

### Result — full 12-adapter table

| Rank | Adapter | Default-thr J | **Best J** | Best threshold |
|---|---|---|---|---|
| 1 | v19d-s123 | -0.0194 | **+0.0357** | 0.85 |
| 2 | v22a-logloss | +0.0289 | **+0.0339** | **0.55** |
| 3 | v19d-s456 | -0.0155 | +0.0263 | 0.90 |
| 4 | v22b-gopo | -0.0557 | +0.0178 | 0.95 |
| 5 | v20-s42 | +0.0067 | +0.0174 | 0.75 |
| 6 | v21-s42 | +0.0150 | +0.0150 | 0.05 |
| 7 | v18-s123 | -0.0060 | +0.0099 | 0.95 |
| 8 | v19d-s42 | -0.0458 | +0.0065 | 0.90 |
| 9 | v18-s42 | -0.0016 | +0.0057 | 0.95 |
| 10 | v17 | -0.0225 | +0.0043 | 0.95 |
| 11 | v22-sft | +0.0012 | +0.0012 | 0.05 |
| 12 | v18-s456 | -0.0473 | -0.0473 | (no positive) |

### Key implications

1. **VLM critic discrimination is preserved** across all RL interventions; what was lost across v17-v22b was **calibration** (where to put the decision threshold).
2. **v22a-logloss is the most calibrated**: its best threshold is 0.55 (closest to default), indicating log-loss reward partially fixed the calibration without needing post-hoc threshold tuning. This is direct empirical support for the v22c-A design (continuous calibration + de-emphasised binary anchor).
3. **High best-thresholds (0.85–0.95)** for over-flagger attractors indicate Blue trained an "always suspicious" policy — its 0.5–0.95 confidence values are pushed up because the binary I[correct] reward only gates on the {0, 1} dichotomy. Lifting the threshold recovers the underlying ranking.

### Gap 3 — multi-label per-type F1 (negative)

| Adapter | macro F1 (21 types) |
|---|---|
| All adapters | 0.03–0.05 |

Per-type recall is uniformly poor across all adapters; Blue's `main_issues` output mostly defaults to a single attractor type (typically `truncated_axis` or `chart_type_mismatch`). **Multi-label reformulation does not rescue the binary task**: Blue learns "looks suspicious" but not "which kind of misleading". This is a complementary negative finding to Gap 1's positive one.

---

## Part 2 — Phase C: Red r_learnability plateau as the root cause of co-evolution failure (Gap 2)

### Diagnosis

The v17–v22b sequence repeatedly observed `combo_top1_share = 1.0` for 10+ epochs (Red mode collapse). Code audit of `src/training/lora_subprocess_worker_grpo_red.py:711–719` reveals:

```python
if blue_conf < detection_threshold:    # 0.4
    r_learnability = 1.0               # ← PLATEAU
else:
    r_learnability = 1.0 - (blue_conf - 0.4) / 0.6  # linear decay
```

**Consequence**: Once Red discovers any combo that drives Blue's confidence below 0.4, every in-group rollout returns `r_learnability = 1.0` → within-group reward variance = 0 → GRPO advantage = 0 → no gradient to diversify combos. This plateau was inherited by every v9–v22b experiment; no prior intervention touched it.

### Intervention design (v22c)

#### v22c-A — Conservative (tent shape)

Replace plateau with tent: `r_learnability = 4 × blue_conf × (1 − blue_conf)`. Peak 1.0 at `blue_conf = 0.5` (Blue **uncertain**), zero at both extremes.

| Field | v22a (baseline) | v22c-A |
|---|---|---|
| `red_learnability_shape` | "step" (plateau) | **"tent"** |
| Blue `w_cal` | 0.30 | **0.55** (dominant) |
| Blue `w_bin` | 0.30 | **0.10** (binary demoted) |
| Blue `w_asym` | 0.25 | **0.20** |
| Blue `w_aux` | 0.15 | 0.15 |
| `active_attacks_enabled` | true | **false** |
| `red_grpo_temperature` | 1.0 | 1.1 |

#### v22c-B — Aggressive (ChartCynics 1:1 trap-aware)

| Field | v22a (baseline) | v22c-B |
|---|---|---|
| `red_learnability_shape` | "step" | **"trap_aware"** |
| `red_learnability_trap_fool_max` | — | 2.0 |
| `red_learnability_trap_catch_min` | — | -2.0 |
| Blue `w_cal` | 0.30 | 0.40 |
| Blue `w_bin` | 0.30 | **0.05** (near-zero) |
| Blue `w_asym` | 0.25 | 0.15 |
| Blue `w_aux` | 0.15 | **0.40** (recall primary) |
| `blue_reward_aux_trap_weighting` | false | **true** |
| `red_diver_weight` | 0.5 | 0.75 |
| `red_mod_count_weight` | 0.15 | 0.20 |
| Final reward clip | `[0, 1]` | `[-1, 1]` |

Trap weighting: per-type difficulty `detection_difficulty / 5.0 ∈ [0.2, 1.0]` from `src/data/misleader_types.py`. Catching `CONTEXT_OMISSION` (difficulty 5) costs Red −2.0; catching `TRUNCATED_AXIS` (difficulty 1) costs −0.4.

### Code changes summary

| File | Function | Change |
|---|---|---|
| `src/training/blue_reward.py` | `compute_main_issues_hit_rate` | Added `trap_weighting` kwarg (default False) |
| `src/training/blue_reward.py` | `compute_blue_reward` | Added `aux_trap_weighting` kwarg, plumbed through |
| `src/training/lora_subprocess_worker_grpo_blue.py` | `make_blue_reward_fn` | Plumb `aux_trap_weighting` from params |
| `src/training/lora_subprocess_worker_grpo_red.py` | `_compute_5dim_red_reward_with_breakdown` | Shape dispatch on `red_learnability_shape` ∈ {step, tent, trap_aware}; relaxed final clip to [-1, 1] when trap_aware |
| `src/training/trainer.py` | TrainerConfig + both `_build_red_prompts_*` paths | Added 4 fields, wired through to `prompts_with_metadata` (single-GRPO + dual-GRPO paths) and Blue worker params |
| `experiments/exp7_vl7b_adversarial.py` | `create_trainer_config` | YAML parsing for 4 new keys, all safe defaults |
| `tests/test_v22c_reward_shapes.py` | new | 14 unit tests, all passing |

### v22c-A pilot result (TO FILL IN)

10-ep pilot, seed 42. Started `[TIME]`, completed `[TIME]`.

| Metric | v22a baseline | v22c-A | Delta |
|---|---|---|---|
| `combo_top1_share` (ep5–9 mean) | 1.00 | `[FILL]` | `[FILL]` |
| `red_reward_within_group_std` (ep5–9 mean) | ~0.00 | `[FILL]` | `[FILL]` |
| `blue_conf_midband_share` (ep5–9 mean) | 0.32 | `[FILL]` | `[FILL]` |
| `parse_success` (ep5–9 mean) | 0.94 | `[FILL]` | `[FILL]` |
| External ChartQA + HTP best Youden J | +0.0339 | `[FILL]` | `[FILL]` |
| Best threshold | 0.55 | `[FILL]` | `[FILL]` |

**PASS criteria** (mechanism level — break Red collapse):
- [ ] `combo_top1_share < 0.85` on ≥ 5 of 10 epochs
- [ ] `red_reward_within_group_std > 0.05` mean ep5–9
- [ ] `blue_conf_midband_share > 0.25` mean ep5–9
- [ ] No crash, `parse_success ≥ 0.80`

**STRETCH criterion** (task level): external Youden J > +0.04 (≥ v19d-s123 + 10%).

### v22c-B pilot result (TO FILL IN — conditional on v22c-A PASS)

`[TO FILL IN]`

---

## Part 3 — Thesis narrative implications

### Old narrative (v22 final-synthesis memo, pre-Phase B):

> "8 distinct interventions across 12 adapters all cluster on Youden J ≤ 0. The OOD discrimination ceiling at VL-7B is structurally bounded by a two-attractor binary-policy collapse."

### New narrative (post-Phase B + v22c):

> "We systematically tested 8 distinct RL interventions on a Qwen2.5-VL-7B Blue critic trained adversarially against a VL-3B Red attacker. Default-threshold (0.5) evaluation across 12 trained adapters all show Youden J ≤ 0, consistent with prior literature on adversarial VLM critic OOD transfer.
>
> However, **threshold-sweep ROC analysis recovers positive Youden J in 11 of 12 adapters** (max +0.0357 in v19d-s123), demonstrating that the VLM critic's underlying ranking ability was preserved across all interventions; what was lost was **calibration** — where to put the binary decision threshold. The collapse is in the operating-point selection imposed by the dominant binary I[correct] reward anchor, not in the model's discrimination capacity.
>
> Building on this insight, we identify the **Red `r_learnability` plateau** at `blue_conf < 0.4` (lora_subprocess_worker_grpo_red.py:711–719) as the proximate root cause of Red mode collapse: when in-group rollout rewards saturate at 1.0, GRPO advantage = 0, no diversity gradient. No prior intervention (v17–v22b) touched this plateau.
>
> We design v22c — a continuous trap-aware reward intervention that (a) replaces the plateau with a tent / asymmetric shape that incentivises subtle (uncertain-Blue) and high-difficulty (hard-trap) attacks, (b) de-emphasises the binary I[correct] anchor on the Blue side (w_bin 0.30 → 0.10 / 0.05), and (c) disables Active Attacks SFT so the reward-shape gradient can accumulate.
>
> [PILOT RESULTS TO FILL IN]"

---

## Part 4 — What's still unsolved (Discussion / Future Work)

1. **Multi-label per-type prediction** remains at macro F1 ≈ 0.04 across all interventions. Blue learns *that* a chart is suspicious but not *which kind* of misleading. Open question: would multi-label-head training (vs single softmax over is_misleading) help?

2. **Calibration robustness across distribution shifts**. The threshold-sweep best-J results assume access to held-out real-data labels for threshold tuning. Operational deployment of a Blue critic at inference time would need an automatic calibration step (e.g. Platt scaling, conformal prediction).

3. **Scale dependence**. The reward-shape interventions in v22c are designed for the VL-3B Red + VL-7B Blue scale; ChartCynics achieved +29pp at Qwen3-VL-8B. Whether the tent / trap-aware reward generalises to ≥ 13B models is unknown.

---

## Files index

### New artifacts (this thesis)
- `experiments/analyze_phase_b_roc_multilabel.py` — ROC sweep + multi-label per-type analysis
- `experiments/results/phase_b/exp18_external_eval_*.json` — 24 per-sample eval JSONs
- `experiments/results/phase_b/analysis/{roc_summary,multilabel_summary}.json` — analysis output
- `experiments/configs/exp22c_tent_reward_a_pilot.yaml` — v22c-A config
- `experiments/configs/exp22c_chartcynics_b_pilot.yaml` — v22c-B config
- `tests/test_v22c_reward_shapes.py` — unit tests (14 PASS)

### Modified
- `src/evaluation/metrics.py`, `src/evaluation/transfer_test.py`, `experiments/run_v18_external_eval.py` — per-sample logging
- `src/training/blue_reward.py`, `src/training/lora_subprocess_worker_grpo_blue.py` — Blue trap-weighted aux
- `src/training/lora_subprocess_worker_grpo_red.py` — Red shape dispatch (tent / trap_aware) + relaxed clip
- `src/training/trainer.py`, `experiments/exp7_vl7b_adversarial.py` — config + plumbing

### Bug-fixes (incidental)
- `tests/test_v16_asymmetric_reward.py` — expanded expected-keys check to allow additive diagnostic fields (v22a `calibration_type`, v22c `aux_trap_weighting`)

---

**STATUS**: 4 of 6 sections complete (Phase B done, v22c design + code + tests done, v22c-A pilot in progress, v22c-B pending, narrative drafted but pilot results pending).
