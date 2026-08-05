# Option B — re-attach the Step-3 vision-LoRA critic to dual-GRPO (FROZEN) — result

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Config**: [experiments/configs/exp25grpo_vloracritic_pilot.yaml](../../experiments/configs/exp25grpo_vloracritic_pilot.yaml)
**Code**: commit `9f2bd15` (HeadInferenceServer LoRA support + wiring)
**Predecessor**: Step 3 vision-LoRA STRONG PASS + fusion 0.8328
([2026-05-29-option-a-step3-result.md](2026-05-29-option-a-step3-result.md)).

---

## TL;DR

**Clean success on integration + arms-race health.** The Step-3 critic (vision-tower
LoRA encoder + LoRA-trained head) plugs into dual-GRPO end-to-end as a FROZEN reward
model; Red GRPO co-evolves against it for 10 epochs with **no mode collapse**, and
the stronger critic gives a **wider, more-discriminating** reward signal than Step
1's frozen `head_best` — while Red still finds ~44% blind-spot attacks (an alive
arms race).

Caveat by design: the critic is **frozen**, so B does **not** itself raise the
0.8328 fused ceiling. It (1) validates the LoRA-critic integration, (2) confirms a
healthy co-evolution dynamic with the stronger critic, and (3) characterises Red's
blind spots — the inputs for the next step.

---

## 1. Setup

Frozen-first per user choice (online co-evolution is the riskier follow-up — Step
2/2-B showed online head training plateaus/regresses, and Bug K drags the critic to
over-flagger). Engineering (commit `9f2bd15`):
- `HeadInferenceServer` gains `encoder_adapter_path`: loads base + the Step-3 vision
  LoRA via `FastVisionModel.from_pretrained(adapter_dir)`, runs critique + extract
  forwards under **bf16 autocast** (fp32-LoRA vs bf16-base merger dtype fix).
  `None` = frozen base → Step 1/2 byte-identical.
- Wired `blue_head_encoder_adapter_path` through `TrainerConfig` → exp7
  `create_trainer_config` → trainer `_factory`.
- Config: `classifier_head` backend → LoRA head (`epoch_best/head.pt`) + adapter
  (`epoch_best/lora_adapter`); `blue_skip_training=true` AND
  `blue_head_train_online=false` (critic FROZEN); Active Attacks OFF.

**Pre-flight (all pass)**: pytest 57; runtime `create_trainer_config` assert of the
new field; standalone HeadInferenceServer LoRA smoke (5.58M LoRA params attached,
autocast forward OK, 3 critiques non-degenerate); in-trainer confirmation
(`[HeadServer] vision LoRA attached: 5,575,680 params` → first epoch Red phase
pointed at the head server).

Run: 10 epochs, seed 42, **0.42 h** (~12.5 min Red cold-start + GRPO loop), 11 Red
LoRA runs, no crash. 80 `/critique` calls, 73 rendered (91%), 7 fallback (9%).

---

## 2. Arms-race trajectory (Red side)

| ep | red_reward | red_win_rate | combo_top1 | combo_entropy | red_diversity |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.627 | 0.653 | 0.167 | 2.585 | 0.750 |
| 1 | 0.907 | 1.214 | 0.125 | 3.000 | 1.000 |
| 2 | 0.859 | 1.119 | 0.286 | 2.522 | 0.875 |
| 3 | 0.865 | 1.130 | 0.286 | 2.522 | 0.875 |
| 4 | 0.948 | 1.296 | 0.143 | 2.807 | 0.875 |
| 5 | 1.190 | 1.781 | 0.250 | 2.750 | 1.000 |
| 6 | 0.956 | 1.312 | 0.125 | 3.000 | 1.000 |
| 7 | 0.665 | 0.729 | 0.167 | 2.585 | 0.750 |
| 8 | 1.119 | 1.638 | 0.143 | 2.807 | 1.000 |
| 9 | 0.809 | 1.017 | 0.200 | 2.322 | 1.000 |

- **Red co-evolves**: reward 0.63 → up to 1.19 (mean 0.89), win_rate up to 1.78.
- **No mode collapse**: combo_top1_share 0.125–0.286 (mean **0.189**) — vs v17–v24m's
  0.55–1.0 collapse, and ≈ Step 1's 0.167. combo_entropy 2.32–3.00, diversity 0.75–1.0.
- (`avg_confidence=0.500` constant in the results JSON is a stale default field for
  the head backend, not the critic's real output — see §3.)

## 3. Critic behaviour on Red attacks (the point of B)

80 `/critique` confidences on Red's rendered attacks:

| | this run (frozen LoRA critic) | Step 1 (frozen head_best) |
|---|---|---|
| mean conf | 0.515 | — |
| std | **0.372** | 0.22 |
| range | **[0.006, 1.000]** | [0.42, 0.996] |
| mid-band [0.2,0.7) | 32% | ~37% (3/8) |
| low <0.2 / high ≥0.7 | 30% / 38% | — |
| detect rate (conf≥0.4) | 56% (45/80) | — |

- The LoRA critic gives a **wider, more-discriminating** spread (std 0.37 vs 0.22,
  range down to 0.006) — consistent with its higher AUC (0.801 vs 0.776). It
  confidently *passes* ~30% of Red attacks and *flags* ~38%, with a healthy 32%
  middle band (not bimodal, not degenerate).
- **Detect rate 56%**: the critic catches just over half of Red's attacks; the other
  **~44% are Red blind spots** (conf < 0.4) — an alive arms race (Red has room to
  exploit, critic is not trivially beaten).
- Flagged-type distribution: `inverted_axis` 41, `inconsistent_intervals` 21,
  `dual_axis_manipulation` 6, `non_linear_scale` 5 — Red's freeform y-axis attacks
  read mostly as axis-structural types (where the critic is strongest).

## 4. Verdict

**B (frozen) succeeds on what it set out to test**: the stronger Step-3 critic
integrates cleanly into dual-GRPO, the co-evolution dynamic is healthy (Red adapts +
diversifies, no collapse), and the critic provides a better reward signal than Step
1's head_best. It does **not** raise the 0.8328 ceiling — by design, the critic is
frozen.

## 5. Next steps (for user decision — NOT auto-executed)

- **B-online (risky)** — turn on online critic training in dual-GRPO (head ± vision
  LoRA). True two-sided co-evolution, but Step 2/2-B showed online head training
  regresses and Bug K drags the critic to over-flagger; with the encoder unfrozen
  online it's riskier still. Would need careful guards.
- **B-offline-iterate (cleaner, recommended if pushing co-evolution)** — harvest the
  ~44% blind-spot Red attacks (conf < 0.4) from this run, add them to the Misviz
  training set, **re-run Step-3 offline vision-LoRA training** → stronger critic →
  repeat. This is iterated co-evolution that sidesteps online-GRPO instability and
  reuses the validated, well-behaved Step-3 recipe.
- **Phase 2** — use this critic (frozen, fused 0.8328) to drive the generator
  self-evolution loop (the thesis Phase 2 main line).
- **Write-up** — target (0.65) exceeded by 18pp; the chain v25cls → Step2/2-B
  (negative control) → Step3 (vision-LoRA breaks ceiling) → fusion 0.8328 → B
  (healthy co-evolution with the stronger critic) is a complete story.

## 5a. B-offline-iterate harvest (executed) — too small to move the ceiling

Per the user's choice, harvested this run's blind-spot attacks
([harvest_red_blindspots.py](../../experiments/harvest_red_blindspots.py)): walk
the per-epoch `grpo_result.json` (`per_completion_attacks` + `per_completion_combos`),
re-score each rendered image with the frozen LoRA critic, keep conf < 0.4
(critic-missed) with a non-empty head-vocab label.

Result (`data/red_blindspots_vloracritic.jsonl`):
- 52 distinct rendered attacks; critic conf mean 0.494 / std 0.399 / range
  [0.001, 1.000] (reproduces the in-run 0.515/0.372).
- **Blind spots (conf<0.4): 26/52 (50%); 25 with a trainable label.**
- Type mix is Red's **strategy** types, NOT the Misviz-test axis-structural types:
  baseline_manipulation 19, color_manipulation 16, outlier_hiding 10,
  cherry_picking 7, legend_manipulation 6, 3d_distortion 5, aspect_ratio 4 …
  inverted_axis 2, inconsistent_intervals 2.

**Verdict on retraining this harvest: not worth it.** 25 positives = **0.45%**
augmentation of the 5522-sample Step-3 set, skewed toward types the Misviz test
barely measures → a ~5h retrain would be a near-certain **null result on the
0.8328 Misviz ceiling**. Also two caveats: (a) the labels are Red's
`_classify_completion_combo` strategy tags, not visually-verified misleaders, so
adding them risks teaching the critic to over-flag those strategies; (b) Red's
renders differ from Misviz-test renders (the W1/W2 renderer-shift finding), so
even at scale the gain would land on *Red-distribution robustness* (a real
co-evolution result) more than on the Misviz benchmark.

**To make offline-iterate impactful** you'd scale Red generation to hundreds of
attacks (reuse the pilot's GRPO'd Red adapter as a misleading-chart generator) +
a visual-misleadingness label oracle, then retrain. That is a larger build with
payoff concentrated on robustness-vs-Red, not the benchmark number. The harvest
tool + loop are built and validated; the decision to scale is the user's.

## 6. Artifacts

- Config: `experiments/configs/exp25grpo_vloracritic_pilot.yaml`
- Trainer aggregate: `experiments/results/exp25grpo_vloracritic_pilot_seed42_20260529_230745.json`
- Log: `/tmp/vloracritic_pilot.log`
- Server/wiring code: commit `9f2bd15`.

## 7. Status

**SUCCESS (frozen-critic integration + healthy arms race).** Pausing for user
decision among §5 (B-online / B-offline-iterate / Phase 2 / write-up).
