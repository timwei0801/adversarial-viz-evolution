# Option A — Step 2-B result (bigger-gradient-budget re-pilot of Step 2 STALL)

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Config**: [experiments/configs/exp25grpo_step2b_pilot.yaml](../../experiments/configs/exp25grpo_step2b_pilot.yaml)
**Predecessor**: Step 2 STALL ([2026-05-29-option-a-step2-result.md](2026-05-29-option-a-step2-result.md)).
**Design**: Step 2 memo §6 **Option B** (my own recommendation) — enlarge the
online-BCE gradient budget via 4 knobs and re-run the 10-epoch pilot.

---

## TL;DR

**STALL by the literal gate metric, but a functional REGRESSION — the bigger
budget actively HURT the head.**

- Canonical ep9 **BalAcc@thr=0.5 = 0.6286** → above baseline 0.6249 (+0.37pp, so
  *not* FAIL) but below the 0.65 PASS gate (−2.14pp) and below Step 2's 0.6394
  (−1.08pp). Literally → **STALL**.
- Every *other* metric regressed hard: **AUC 0.7670 → 0.6683 (−9.9pp vs Step 2,
  −10.8pp vs baseline)**; **best-Youden BalAcc 0.6929 → 0.6311 (−6.2pp vs Step 2,
  −7.3pp vs baseline)**.
- Per-type: **catastrophic forgetting** of 6/10 Misviz types
  (chart_type_mismatch F1 0.756→0.062, aggregation_deception 0.650→0.000,
  inverted_axis 0.635→0.048, inconsistent_intervals 0.538→0.088,
  truncated_axis 0.299→0.000, dual_axis 0.938→0.680). The thr=0.5 number only
  survives because a few high-recall types (misrepresentation rec 0.979,
  3d_distortion rec 0.895) prop it up.

**This falsifies Step 2 §4 hypothesis 1 (gradient budget too small) and confirms
hypothesis 4 / Option C: the frozen-encoder + small head is at its SFT optimum.
Pushing harder doesn't break the plateau — it escapes the good SFT basin and
forgets the broad Misviz type coverage.** Co-evolution on the Red side stays
healthy and diverse (no mode collapse); the limit is the head's representational
ceiling, not the arms race.

**Recommendation: stop knob-tuning Option A. Do NOT launch Step 3 30-ep on this
config (it would only amplify the forgetting). Discuss encoder unfreezing or
move to Phase 2.** See §7.

---

## 1. Setup — the 4 knobs (memo §6 Option B)

Everything else byte-identical to Step 2 (verified by YAML-load diff: only the 4
knobs + artifact-path/name strings + description differ).

| knob | location | Step 2 | Step 2-B | intent |
|---|---|---:|---:|---|
| `blue_head_lr` | `training:` | 1.0e-4 | **5.0e-4** | 5× step size |
| `phase1_episodes_per_epoch` | `training:` | 8 | **16** | (intended) Red rollout ×2 |
| `grpo_prompts_per_step` | `reward:` | 5 | **8** | more attack samples |
| `blue_head_misviz_mix_ratio` | `training:` | 1.0 | **0.5** | less SFT anchoring |

### 1.1 Wiring caveat (verified in code, 2026-05-29)

`phase1_episodes_per_epoch` is a **no-op for rollout count in `dual_grpo` mode**.
Red rollouts are built by `_build_red_prompts_dual_grpo`, which uses
`grpo_prompts_per_step` ([trainer.py:4915](../../src/training/trainer.py#L4915)).
`phase1_episodes_per_epoch` only drives the legacy SFT `_run_phase1_epoch` loop
([trainer.py:2395](../../src/training/trainer.py#L2395)) and is otherwise just
logged into the dual-GRPO state dict. So the genuine rollout growth came only
from `grpo_prompts_per_step 5→8` (8×group_size 8 = **64 rollouts** vs 40, ~1.6×),
plus the halved mix; **the dominant lever is `lr ×5`**. The 8→16 bump was applied
to match the Option B spec exactly but had no rollout effect. Confirmed at
runtime via `create_trainer_config` assertion before the run.

**Pre-flight**: pytest 86 passed (test_v14_grpo / test_v15_phase2 /
test_v16_asymmetric_reward / test_classifier_head); runtime assert confirmed all
4 knobs reach `TrainerConfig` (`dual_grpo`, lr 5e-4, episodes 16, prompts 8,
mix 0.5, group_size 8); cached features + head checkpoint present; GPUs free.

Run: 10 epochs, seed 42, **0.45 h** wall (~12 min one-time Red cold-start SFT +
~15 min GRPO loop), 11 Red LoRA runs. No crash, no NVML failure.

---

## 2. Per-epoch trajectory

Head metrics are the in-training quick-eval (cached Misviz test, thr=0.5);
Red metrics from the trainer aggregate JSON.

| ep | quick BalAcc | Δ vs base | recall | FPR | mid_frac | BCE loss | grad_norm | red+mix | red_reward | combo_top1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (baseline) | **0.6249** | — | — | — | 0.260 | — | — | — | — | — |
| 0 | 0.6071 | −0.0178 | 0.899 | 0.685 | 0.351 | 1.118 | 4.98 | 3+2 | 0.637 | 0.167 |
| 1 | 0.5747 | −0.0502 | 0.816 | 0.667 | 0.408 | 1.013 | 5.64 | 3+2 | 0.652 | 0.167 |
| 2 | 0.5583 | −0.0666 | 0.823 | 0.706 | 0.416 | 0.534 | 3.36 | 6+3 | 0.811 | 0.143 |
| 3 | 0.5911 | −0.0338 | 0.742 | 0.560 | 0.610 | 0.329 | 3.01 | 5+2 | 0.681 | 0.333 |
| 4 | 0.6045 | −0.0204 | 0.557 | 0.348 | 0.708 | 0.216 | 1.81 | 5+2 | 0.733 | 0.286 |
| 5 | 0.6168 | −0.0081 | 0.517 | 0.284 | 0.783 | 0.197 | 1.70 | 5+2 | 0.685 | 0.167 |
| 6 | 0.5859 | −0.0390 | 0.672 | 0.500 | 0.711 | 0.213 | 1.41 | 4+2 | 1.200 | 0.250 |
| 7 | 0.5867 | −0.0382 | 0.309 | 0.135 | 0.740 | 0.155 | 1.36 | 4+2 | 0.812 | 0.286 |
| 8 | 0.5241 | −0.1008 | 0.397 | 0.348 | 0.720 | 0.151 | 0.94 | 4+2 | 0.824 | 0.143 |
| **9** | **0.6286** | **+0.0037** | 0.427 | 0.169 | 0.688 | 0.138 | 0.92 | 7+4 | 0.996 | 0.143 |

Observations:
- **Volatile, not converging**: BalAcc band 0.524–0.629 (Step 2 was a tight
  0.635–0.639 plateau). The 5× LR yanks the head around each epoch. ep9 (0.6286)
  is the *peak* of the noisy band, and even the peak loses to Step 2's 0.6394.
- **Operating point unstable**: recall/FPR swing from over-flagger (ep0
  rec 0.899 / FPR 0.685) to under-flagger (ep7 rec 0.309 / FPR 0.135). ep9 lands
  at a low-FPR under-flagger point (rec 0.427 / FPR 0.169) — high precision,
  low recall — which is why thr=0.5 BalAcc looks OK while AUC is poor.
- **BCE loss collapses 1.12 → 0.14**: the head is *fitting each epoch's tiny
  batch* (the per-epoch Red+mix sample), i.e. overfitting the narrow online
  distribution rather than improving generalisation.
- **mid_frac climbs even higher than Step 2** (0.35 → 0.69–0.78 vs Step 2's
  0.42): more non-bimodal, but here that reflects the head smearing scores, not
  a discrimination gain (AUC fell).
- **Red side healthy**: reward 0.64–1.20 (mean 0.80, vs Step 2 0.51–1.21),
  win_rate up to 1.8, combo_top1 0.14–0.33 (mean 0.21 — no mode collapse, vs
  v17–v24m 0.55–1.0), combo_entropy ~2.2–2.8. The arms race is alive and diverse;
  Red is *not* the bottleneck.

---

## 3. Final canonical eval (n=2343 Misviz test, ep9)

Ran [v25cls_eval.py](../../experiments/v25cls_eval.py) on the ep9 head. Quick-eval
ep9 (0.6286) == canonical ep9 (0.6286) **exactly** → the quick-eval trajectory is
trustworthy (same finding as Step 2).

| metric | baseline (head_best) | Step 2 ep9 | **Step 2-B ep9** | Δ vs base | Δ vs Step 2 |
|---|---:|---:|---:|---:|---:|
| BalAcc @ thr=0.5 | 0.6249 | 0.6394 | **0.6286** | +0.0037 | **−0.0108** |
| Youden J @ thr=0.5 | +0.2498 | +0.2788 | +0.2572 | +0.0074 | −0.0216 |
| BalAcc @ best-Youden | **0.7037** (thr 0.823) | 0.6929 (thr 0.721) | 0.6311 (thr 0.457) | **−0.0726** | **−0.0618** |
| Youden J @ best thr | +0.4075 | +0.3858 | +0.2622 | −0.1453 | −0.1236 |
| AUC (max-score) | 0.7764 | 0.7670 | **0.6683** | **−0.1081** | **−0.0987** |
| confusion @0.5 | — | — | TP637 FP144 TN706 FN856 | | |

The thr=0.5 BalAcc is the *only* metric that didn't fall below baseline, and it
clears baseline by just 0.37pp. AUC and best-Youden BalAcc — the
threshold-independent discrimination measures — both regressed sharply. **The
head lost discriminative structure.**

### 3.1 Per-type F1 (catastrophic forgetting)

| type | baseline | Step 2 ep9 | **Step 2-B ep9** | rec (2b) | Δ vs base | Δ vs Step 2 |
|---|---:|---:|---:|---:|---:|---:|
| 3d_distortion | 0.991 | 0.891 | 0.944 | 0.895 | −0.047 | +0.053 |
| misrepresentation | 0.574 | 0.569 | 0.573 | 0.979 | −0.001 | +0.004 |
| non_linear_scale | 0.739 | 0.702 | 0.670 | 0.772 | −0.069 | −0.032 |
| binning_manipulation | 0.624 | 0.602 | 0.509 | 0.588 | −0.115 | −0.093 |
| dual_axis_manipulation | 0.952 | 0.938 | 0.680 | 0.516 | **−0.272** | −0.258 |
| inconsistent_intervals | 0.542 | 0.538 | 0.088 | 0.048 | **−0.454** | −0.450 |
| inverted_axis | 0.645 | 0.635 | 0.048 | 0.024 | **−0.597** | −0.587 |
| aggregation_deception | 0.589 | 0.650 | 0.000 | 0.000 | **−0.589** | −0.650 |
| chart_type_mismatch | 0.738 | 0.756 | 0.062 | 0.032 | **−0.675** | −0.694 |
| truncated_axis | 0.306 | 0.299 | 0.000 | 0.000 | −0.306 | −0.299 |

Two clusters:
- **Survived / improved** (high recall): 3d_distortion, misrepresentation,
  non_linear_scale, binning_manipulation — exactly the types Red attacks most
  often (the online distribution).
- **Forgotten** (recall → ~0): chart_type_mismatch, aggregation_deception,
  inverted_axis, inconsistent_intervals, truncated_axis, and a big hit to
  dual_axis. These are rare in Red's attack stream; with the Misviz anchor cut
  to 0.5× and the LR 5×, the head stopped flagging them entirely.

This is the mechanistic signature of **catastrophic forgetting driven by an
online distribution shift**: the head specialised to Red's narrow attack
distribution and the weakened (0.5×) Misviz mix could no longer retain coverage
of the rare types. AUC collapses because the head can no longer rank those
positives above negatives.

---

## 4. Item-by-item diff vs Step 2

| dimension | Step 2 | Step 2-B | direction |
|---|---|---|---|
| ep9 BalAcc@0.5 | 0.6394 | 0.6286 | worse −1.1pp |
| AUC | 0.7670 | 0.6683 | **worse −9.9pp** |
| best-Youden BalAcc | 0.6929 | 0.6311 | **worse −6.2pp** |
| BalAcc trajectory | tight plateau 0.635–0.639 | volatile 0.524–0.629 | worse (unstable) |
| BCE loss end | 0.491 | 0.138 | lower (overfitting tiny batch) |
| grad_norm range | 2.0–5.1 | 0.9–5.6 (starts 5×) | bigger early steps |
| mid_frac end | 0.419 | 0.688 | higher (smeared, not better) |
| per-type forgetting | mild redistribution | 6/10 types collapse | **much worse** |
| Red reward mean | ~0.95 | 0.80 | similar (healthy) |
| combo_top1 | 0.167 | 0.143–0.333 (mean 0.21) | similar (no collapse) |

Net: the bigger budget changed **nothing for the better** and broke the head's
threshold-independent discrimination and rare-type coverage.

---

## 5. Why worse? Hypothesis resolution

Step 2 §4 ranked four STALL hypotheses. Step 2-B is a direct test:

1. **Gradient budget too small** → **FALSIFIED.** We raised the effective budget
   (lr 5×, rollouts 1.6×, mix 0.5×) and the head got *worse*, not better. If
   budget were the bottleneck, more of it would have helped.
2. Red distribution too concentrated → **partly relevant, but as a *hazard* not a
   cure.** Red's concentration (favoring a few types) is exactly what the head
   overfit to once the LR was high and the anchor was weak.
3. Misviz mix anchors the head near SFT minimum → **CONFIRMED as load-bearing.**
   Halving the mix (1.0→0.5) removed the anchor that kept rare-type coverage
   alive; those types' recall collapsed to ~0.
4. **SFT head already near-optimal for the frozen encoder** → **CONFIRMED.** The
   SFT minimum is a *good basin*. A 5× LR escapes it; outside it the head is
   worse on AUC and rare types. There is no nearby online-BCE direction that
   improves on the SFT optimum at this encoder scale.

**Conclusion: the bottleneck is the frozen 4-bit Qwen2.5-VL-7B encoder's
representation + a 3.7M-param head, not the online optimisation budget.** The SFT
head sits at/near the best the encoder can support; online BCE with a bigger step
size trades broad calibrated coverage for overfitting Red's narrow stream. This
is the positive evidence behind Step 2 §6 **Option C**.

---

## 6. Verdict

| gate | threshold | result |
|---|---|---|
| PASS | BalAcc ≥ 0.65 | ✗ (0.6286) |
| **STALL** | **0.6249 ≤ BalAcc < 0.65** | **✓ (0.6286) — literal** |
| FAIL | BalAcc < 0.6249 | ✗ by 0.37pp |

**STALL by the literal BalAcc@thr=0.5 gate, but functionally a regression**
(AUC −9.9pp, best-Youden −7.3pp vs baseline, 6/10 types catastrophically
forgotten). The +0.37pp at thr=0.5 is an artifact of ep9 landing at a low-FPR
under-flagger operating point, not a capability gain.

Per the Step 2-B handoff: a STALL outcome means **stop tuning knobs**. Step 2-B
goes further — it shows the bigger budget is *harmful*, so the case for stopping
is stronger than a plain plateau.

---

## 7. Next-step recommendation

**Do NOT launch Step 3 30-ep on the Step 2-B config.** 30 epochs of the same
dynamics would deepen the catastrophic forgetting (the trajectory is already
diverging by ep8). Step 3 on the *Step 2* config is also not advised — Step 2
plateaus and adds no discrimination.

Two viable directions (for user decision):

- **A. Encoder unfreezing.** The frozen 4-bit encoder is the binding constraint.
  Unfreeze the top encoder block(s) (or use a higher-rank LoRA on the vision
  tower) so the representation can move, not just the head. Higher cost / VRAM,
  but it's the only lever left that targets the actual bottleneck. *Recommended
  if the goal is to push model-only BalAcc past 0.65.*
- **B. Go to Phase 2 with the head as-is.** The v25cls SFT head (model-only
  0.6249 @0.5, 0.7037 best-Youden) is the strongest single-model critic the
  project has, and **fused with the 11-rule linter it already hits BalAcc 0.8120
  / J +0.624** (project best). If the thesis goal is the *fused* critic and the
  Phase 2 generator loop, the head is good enough now — online co-evolution
  doesn't need to clear 0.65 model-only first. *Recommended if the goal is the
  end-to-end self-evolution result.*

If neither: take the Step 2 +1.45pp as the Option A result and write the
"co-evolution works mechanically but the frozen-encoder head is at its SFT
ceiling" finding — Step 2-B is the clean negative control that proves the ceiling
is representational, not optimisational.

A genuinely useful by-product for the thesis: **the 1:1 Misviz anchor + small LR
in Step 2 were load-bearing for rare-type coverage** — a concrete data point on
online-critic stability under adversarial distribution shift.

---

## 8. Files / artifacts

- Config: [experiments/configs/exp25grpo_step2b_pilot.yaml](../../experiments/configs/exp25grpo_step2b_pilot.yaml)
- Trainer aggregate: `experiments/results/exp25grpo_step2b_pilot_seed42_20260529_120015.json`
- Head checkpoints: `outputs/exp25grpo_step2b_pilot/head_checkpoints/head_ep{0..9}.pt`
- Canonical ep9 eval: `/tmp/v25grpo_step2b_ep9_eval.json`
- Training log: `/tmp/exp25grpo_step2b.log`
- Predecessor: [2026-05-29-option-a-step2-result.md](2026-05-29-option-a-step2-result.md)

---

## 9. Status

**STALL (literal) / functional regression.** Option B (bigger gradient budget) is
falsified as a way past the plateau; Option C (frozen-encoder representational
ceiling) is confirmed with positive evidence. **Pausing for user decision: encoder
unfreezing (A) vs proceed to Phase 2 with the head as-is (B).** Not launching
Step 3.
