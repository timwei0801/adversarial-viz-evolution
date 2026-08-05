# Step E2 "CEILING" audit — real capacity ceiling (A) or training-volume false ceiling (B)?

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Audits target:** [docs/analysis/2026-06-03-red-combo-stepE2-online-vlora-result.md](2026-06-03-red-combo-stepE2-online-vlora-result.md) (exp28, commit `8bb5439`), which judged online vision-LoRA a **CEILING / "capacity limit"**.
**Auditor stance:** default-skeptic; the project has a history of fast conclusions corrected on deep-dive (JS-divergence artefact, Blue-over-flag mis-attribution, stale-file misuse), so "capacity ceiling" must survive elimination of the obvious alternative — that online simply got too little training.

---

## TL;DR — VERDICT: **UNCERTAIN-NEEDS-EXPERIMENT, strongly leaning DATA-BOTTLENECK.** The Step E2 "capacity ceiling" verdict is **over-claimed.**

The thing Step E2 actually labelled a *capacity* ceiling — the online vision-LoRA stalling at ~0.78 — is **not** a capacity ceiling. It is a **training-volume / online-dynamics** floor:

- Online gave the 5.58M-param vision-LoRA **10 optimizer steps** total; offline (same byte-identical recipe) gave it **~5,528** — a **552.8× optimizer-step gap** (279.6× image-passes).
- The **same recipe run offline reached AUC 0.8007 / best-Youden 0.7223 — *above* online's 0.78 peak.** A representation cannot be "at capacity at 0.78" when the identical LoRA reached 0.80 with more data. This is a direct **existence-proof refutation** of the online capacity claim.
- The online curve **peaks at its first trained checkpoint then declines 100%-monotonically** with FPR drifting 0.698→0.816 and BCE loss never converging — the **undertrained-overfit-drift** signature, the *opposite* of a rise-then-flat saturation plateau.

But we stop short of a clean **DATA-BOTTLENECK** verdict because the *deeper* question — is the **offline ~0.80** itself the model's true ceiling? — is **also unproven**: offline's final epoch *is* its max AUC (still rising, slope +0.0058/ep), and it used only **5,522 of 46,164 available training images (12%)**. So "~0.80 is the cap" is an *inference from a noisy, still-rising, data-starved curve*, not an observed asymptote. Either the cap is higher (→ DATA-BOTTLENECK) or it really is ~0.80 (→ A's steelman) — **only the decisive experiment (§6) separates them.** Per the task's standing rule ("不確定時偏 UNCERTAIN-NEEDS-EXPERIMENT，別硬下 REAL-CEILING"), the verdict is UNCERTAIN-leaning-B.

**One narrow claim survives and should be kept:** online vision-LoRA *ties-but-cannot-exceed its own frozen-live baseline* (best-Youden 0.7051→0.7058 peak→0.6672). That is true and corroborated by 4 prior online-Blue runs. What is wrong is *re-labelling that tie-then-regress as a model-capacity ceiling.*

---

## 1. The training-volume gap (Query 1) — audit `stepE2_01_training_volume.py`

Computed from the run artifacts (`outputs/exp25cls_vlora/history.json`, `logs/exp28_full/full.log`, the cached `train_small` tensor, and the training code), **not** the memos:

| | OFFLINE Step 3 (broke ceiling → 0.8007) | ONLINE Step E2 (stalled ~0.78) | gap |
|---|---|---|---|
| images/epoch | 5,522 (pure Misviz `train_small`) | 16 (8 Red + 8 Misviz, 1:1) | |
| training epochs | 8 | 10 | |
| **image-passes** | **44,176** | **158** | **279.6×** |
| **optimizer steps** | **~5,528** (`bs 1 × accum 8`, step every 8 imgs) | **10** (one gradient-accumulated BCE step/epoch) | **552.8×** |
| data composition | balanced Misviz | positive-skewed (8 Red all `is_misleading=1`) | — |
| model selection | val-512, picked best ckpt (ep8) | **none** (earlystop/AUC-guard neutralised, patience 99) | — |

Source code confirming the step counts:
- Online: [blue_inference_server_head.py:473-501](../../src/training/blue_inference_server_head.py#L473-L501) — `train_step_joint_live` accumulates over all 16 images and calls `optimizer.step()` **once**; [trainer.py:4812](../../src/training/trainer.py#L4812) calls it **once per epoch** → **10 steps total**.
- Offline: [v25cls_train_vlora.py:382-392](../../experiments/v25cls_train_vlora.py#L382-L392) — `optim.step()` every `grad_accum=8` micro-batches + trailing flush → ~691 steps/epoch × 8.

**Memo factual error (load-bearing):** the Step E2 memo states offline ran **"12 ep" / "5522 × 12 = 66,264"** (lines 26, 33). `history.json` shows `epochs_run=8`, `best_epoch=8`. True offline volume is **5,522 × 8 = 44,176**. The error overstates offline budget by 50% and is repeated twice — but even corrected, the gap is enormous (553×). A 5.58M-parameter LoRA **cannot be meaningfully optimized in 10 AdamW updates.**

---

## 2. Curve shape: saturation (A) or undertrained-drift (B)? (Query 2) — audit `stepE2_02_curve_shape.py`

The defining discriminator: **A** = AUC rises then goes **flat** (more data doesn't move it); **B** = still **climbing** at the stop, or online **peaks-then-declines** from too-few/too-skewed batches.

### Offline (the only clean capacity probe) — **NOT a demonstrated plateau**
Val-512 AUC per epoch: `0.7645(warm) 0.7411 0.7872 0.7793 0.7879 0.7776 0.7982 0.7878 0.8031`.
- **Final epoch (ep8) IS the max AUC (0.8031)**; OLS slope over training epochs **+0.0058/ep (still positive)**; FPR still falling 0.679→0.473 (genuinely *more discriminating*, not just re-thresholded); `aborted=false`, no early-stop fired — **stopped at an arbitrary 8-epoch cutoff while still climbing.**
- **Headroom:** offline used only **5,522 / 46,164** available `train` images (**12%**). The full `train` split (46,164) was never touched.
- Honest caveat (A-champion's best point): the per-epoch swings (±0.02) exceed the +0.0058/ep slope, so "still rising" could also be "noise around a ~0.79–0.80 band." **This is exactly why the absolute ceiling is UNCERTAIN** — the curve neither plateaus nor cleanly ramps.

### Online (full-test n=2343, the 4 post-hoc JSONs) — **undertrained-drift, not saturation**
| ckpt | AUC | best-Youden BalAcc | FPR@0.5 | FPR@bestY |
|---|---|---|---|---|
| frozen-live (δ-0) | 0.7742 | 0.7051 | 0.698 | 0.282 |
| ep0 (peak) | **0.7814** | 0.7058 | 0.685 | 0.244 |
| ep2 | 0.7783 | 0.7042 | 0.675 | 0.308 |
| ep9 | 0.7156 | 0.6672 | **0.816** | 0.292 |

- AUC **peaks within the first 2 epochs then declines 100%-monotonically**; FPR@0.5 climbs **0.698→0.816** (over-flagger drift); **BCE loss never converges** (oscillates 1.60, 0.31, 0.38, 0.95, 1.25, 1.32, 1.61, 1.85, 0.44, 0.71; positive slope +0.014/ep); `lora_gn` stays large and erratic (1.4–16.6) to the last epoch — **the weights are still being thrown around = undertrained, not converged.**
- Even the cherry-picked peak **0.7814 sits −0.0193 below the offline 0.8007** the same recipe reached with ~280× more images.

**Audit instrument call:** *"B-leaning: NEITHER curve shows the A-signature (rise-then-flat-plateau)."*

---

## 3. Variable parity — the gap is purely {volume, regime, composition} (audit `stepE2_03_variable_parity.py`)

Every **capacity-relevant** knob is **byte-identical** between offline and online: `lora_r=8`, `lora_alpha=16`, `lora_dropout=0`, `vision_lr=1e-5`, `head_lr=1e-4`, `weight_decay=1e-4`, `grad_clip=1.0`, grad-checkpointing OFF, bf16 autocast, `finetune_vision_layers=True`, head warm-started from `head_best.pt`. (Online LoRA `adapter_config.json` confirms `r=8/α=16/dropout=0`.)

→ The offline-broke-ceiling vs online-stalled gap is **fully attributable to the three NON-capacity axes** — training **volume** (§1), **regime** (selection on vs off, static vs co-evolving), and **data composition** (balanced vs positive-skewed) — **none of which is the VL-7B representation's capacity.**

---

## 4. Query 4 — is the online decline "capacity" or "online small-batch drift"?

The ep9 regression is **over-flagger drift**: FPR@0.5 0.698→0.816 while `mid_frac` stays healthy (0.27–0.32, no bimodal collapse) and best-Youden only mildly degrades (the swept threshold rescues FPR@bestY to ~0.29). The mechanism is documented (Bug-K family, `project_bug_j_k_stage_b_collapse`): each epoch trains on **8 Red attacks all labelled `is_misleading=1`** mixed with the **61.5%-positive** Misviz anchor → a positive-skewed batch that drags the head toward flagging-everything. This is a **data-composition / online-dynamics** effect, **orthogonal to capacity.**

The **4-run "tie-then-regress" pattern** (Step 2 @0.6394, Step 2-B AUC→0.668, B-online 1b ~0.7211, E2 0.7058) is consistently an **online** phenomenon — the **offline** line never regresses, it improves. So the pattern is evidence for an **online-regime** limit, *not* a representational-capacity limit. (It does leave open whether the online adversarial regime is *intrinsically* corrosive vs merely undertrained — the warm-start experiment in §6 resolves this; it is the one residual reason the verdict isn't a clean DATA-BOTTLENECK.)

---

## 5. Adversarial review (Query / §4 of the task) — `experiments/audit/` + workflow `stepE2-ceiling-adversarial-review`

A 4-lens workflow re-derived every number from the artifacts, then a synthesis judge adjudicated:

- **A-champion (real capacity ceiling)** — confidence **0.50**. Honest steelman rests entirely on the *offline* run: 5,528 steps bought only +0.024 AUC; three regimes (frozen 0.774 / online 0.781 / offline 0.801) all land in a 0.77–0.80 envelope = "what a capacity ceiling looks like." **But it concedes: the online run is "essentially USELESS as evidence for the capacity claim," and the offline run "does NOT demonstrate saturation by the textbook test."**
- **B-champion (data/dynamics bottleneck)** — the offline existence-proof (0.8007 > 0.78, same recipe) *logically refutes* a capacity ceiling at 0.78; 553× fewer steps; BCE loss oscillating, `lora_gn` erratic = undertrained.
- **Comparison-validity** — 0.8007 is a **stop-point on a still-rising curve, not a valid ceiling bound**; the memo conflates "online can't exceed its frozen baseline" with "VL-7B capacity exhausted."
- **Synthesis judge** — **UNCERTAIN-NEEDS-EXPERIMENT, confidence 0.72, winner = B-champion** (reinforced by the other two). "The offline existence-proof contradicts the capacity reading, NEITHER run shows a plateau, and the step-and-composition-matched experiment that would identify capacity-vs-volume has never been run."

Independent corroboration from the prior (`c93c417`) audit_B recompute (CPU, cached features): frozen **0.7764/0.7037** and offline-vLoRA **0.8007/0.7223** reproduced *exactly*; offline-LoRA-head on *frozen* features drops to 0.7521 → the eyes genuinely moved. (Note: `audit_A/B/C` are from the earlier *pre-run* "PREMATURE" audit and are superseded by the completed run; only their recomputed baselines are cited here.)

---

## 6. Decisive experiment design (Query 3) — **design + cost only; NOT run; awaiting user decision**

Throughput from `history.json`: clean offline epoch ≈ 2,625 s for 5,522 imgs → **~0.475 s/image** (live fwd+bwd, bs1/accum8, no grad-ckpt, bf16). Full `train` (46,164) ≈ **6.1 GPU-h/epoch**.

Three experiments, cheapest-decisive first. Each *falsifies* the "capacity limit" verdict on at least one outcome.

### EXP-1 (run FIRST — cheapest, ~1 GPU-h): online warm-start **HOLD-vs-REGRESS**

> **✅ RAN 2026-06-03 → result: [exp1-warmstart-holdregress-result.md](2026-06-03-exp1-warmstart-holdregress-result.md).**
> exp28 "capacity ceiling" **FALSIFIED (conf 0.82)**. The warm critic operated at the offline 0.80 ceiling
> under the identical online loop (full-test ep2 **AUC 0.8038 / bestY 0.7236**, ties offline 0.8007/0.7223),
> held ~5 epochs, then over-flagger drift eroded it (FPR@0.5 0.52→0.73). So exp28-fresh's 0.78 stall was
> **cold-start / volume (DATA-BOTTLENECK)** — confirmed — not capacity. Two-question split: **"0.78 is
> capacity" → FALSIFIED; "0.80 itself is capacity" → STILL-UNCERTAIN** (needs EXP-3). Actual cost 2.45 GPU-h
> (incl. 4 full-test post-hoc evals). Anomaly: full run resumed from a stale smoke checkpoint (9 ep not 10);
> warm-start independently confirmed loaded — result valid. Config `exp29_redcombo_vlora_warmstart.yaml`.
Re-run exp28 **unchanged** (combo Red co-evolution, 1:1 anchor, guards live, **best-Youden selection RESTORED**) but initialize the eyes from the **offline Step-3 adapter+head** (`outputs/exp25cls_vlora/epoch_8/{lora_adapter,head.pt}`) instead of the fresh δ-0 LoRA → the run **starts at 0.8007/0.7223** (verify with a frozen-warm ep0 full-test control ≈ 0.8007 before any online step). 10 online epochs.
- **Sidesteps the entire 553× volume confound** — the eyes are already trained; this tests only whether the online *adversarial regime* can hold the level.
- **→ DATA-BOTTLENECK** if the selected ckpt **HOLDS AUC ≥ 0.795 / bestY ≥ 0.715** for 3+ epochs with controlled FPR (exp28's fresh-init stall was a cold-start/volume problem).
- **→ online-dynamics (still NOT capacity)** if it **REGRESSES** from 0.80 (AUC drop ≥ 0.01, FPR@0.5 rise > +0.05) — the adversarial regime is corrosive.
- **Either outcome falsifies the memo's "capacity limit" verdict.** Cost ≈ exp28 (0.93 h). (Caveat: B-online 1b did a near-variant with Red *frozen* and saw hold-6-then-regress; this adds *co-evolving* Red.)

### EXP-2 (run if EXP-1 is ambiguous — ~6–8 GPU-h): volume-matched online CLIMB test

> **✅ RAN 2026-06-03 → result: [exp2-volmatched-climb-result.md](2026-06-03-exp2-volmatched-climb-result.md).**
> **DATA-BOTTLENECK confirmed (moderate, conf 0.72).** Built the multi-step online BCE (anchor 1024 +
> minibatch 8 → ~129 opt-steps/epoch). Fresh δ-0 online, given ~2,451 steps (vs exp28's 10), CLIMBS
> full-test past exp28's 10-step peak (+1.7σ) and REACHES the offline 0.80 band: ep0 dip 0.7464 → **ep19
> 0.7968 / bestY 0.7188**, ties offline 0.8007/0.7223 within noise. With EXP-1 (warm-start hold), exp28's
> "capacity ceiling" is **doubly falsified** (volume bottleneck, both directions). Caveats: ties-not-
> exceeds offline; gain is *separability* (the @0.5 point is an over-flagger every epoch); noisy climb
> (+3.4σ ep15 dip); single seed; 1 NVML-failed epoch. Actual cost ~7.5 GPU-h. Hit an env NVML
> driver/lib mismatch under GPU contention (diagnosed; fixed via util 0.45). Config `exp30_*.yaml`.
Fresh δ-0 LoRA (like exp28), but raise the per-epoch BCE budget to **256 fresh Misviz/epoch (1:1 with Red) in real minibatches**, **20 epochs** → ~5,000+ image-passes / hundreds of optimizer steps (offline order of magnitude), **selection + guards live**, eval full-test n=2343/epoch. Requires a small code change (multi-step-per-epoch path). Holds capacity knobs + co-evolving regime; isolates **volume + selection**.
- **→ DATA-BOTTLENECK** if AUC climbs toward 0.80+ / bestY toward 0.72 as passes approach offline scale.
- **→ A (online-regime ceiling)** if it plateaus *flat* below 0.79 (3+ epochs within ±0.005) despite ~30× more volume.
- Cost ≈ 256 × 20 × 0.475 s + Red rollout ≈ **6–8 GPU-h.**

### EXP-3 (the clean *absolute-capacity* probe — ~12–25 GPU-h): offline data/epoch saturation sweep
The only experiment that answers "is **~0.80 itself** the real ceiling?" — pure supervised, no online confounds. Resume the offline Step-3 LoRA from `epoch_8` and **train on the full `train` split (46,164, currently 88% unused)** for 2–4 more epochs (and/or a data-size sweep {5.5k, 15k, 46k}), val-selected, watching for a true plateau.
- **→ REAL-CEILING (~0.80)** if test AUC goes **flat in the 0.80–0.81 band** with bestY stuck ~0.72 despite continued FPR movement.
- **→ DATA-BOTTLENECK (cap > 0.80)** if AUC **climbs past ~0.82 / bestY past ~0.74** → 0.80 was a small-data stop-point, the +0.0058/ep slope was real signal, and even offline hadn't found the ceiling.
- Cost: 2 epochs full `train` ≈ **12 GPU-h**; 4 epochs ≈ **24.6 GPU-h**; single-pass {15k,46k} sweep ≈ **9 GPU-h.**

**Recommendation:** EXP-1 first (1 GPU-h, kills the capacity verdict on either branch). If the project wants the *absolute* ceiling pinned for the thesis, EXP-3 is the clean answer (the 12%-data fact makes it the highest-value probe).

---

## 7. Corrections to the Step E2 memo (Query 4)

The Step E2 memo's *narrow* finding is correct and should be **kept**: online vision-LoRA recalibrates but does not add separability, and *ties-but-cannot-exceed its frozen-live baseline* (best-Youden 0.7051→0.7058→0.6672; the +0.007 AUC at ep0 is real-but-trivial and doesn't sustain). Three corrections to the **headline/verdict**:

1. **Factual (load-bearing):** "offline ran 12 ep / 5522 × 12 = 66,264" (lines 26, 33) → **8 ep / 44,176** per `history.json`. Fix both occurrences.
2. **Capacity-vs-budget conflation (verdict-level):** line 72 "a capacity limit" vs line 33 prose "the binding capacity **constraint**, not the algorithm" are different claims. The memo's own offline 0.8007 (same recipe) refutes the *representational-capacity* reading. Defensible wording: *"online vision-LoRA under this tiny-budget + no-selection + positive-skewed-label regime recalibrates but does not add separability and underperforms the offline-trained eyes — a **regime/budget ceiling on the online line**, NOT a demonstrated capacity ceiling on the model."*
3. **"0.8007 = known ceiling" overstated** (line 26): it is a **stop-point on a still-rising curve** (final epoch = argmax, slope +0.0058/ep, FPR falling) reached with **12% of the `train` data**. Reword to *"offline reached 0.8007 and was still rising at its arbitrary 8-epoch stop; its true asymptote is unknown."*

Keep the existing honest caveats (single-seed, +0.007 trivial, offline figure not freshly re-extracted in-memo) — they are good.

---

## 8. Verdict & honest caveats

**UNCERTAIN-NEEDS-EXPERIMENT, leaning DATA-BOTTLENECK (confidence ≈ 0.72).**

- The Step E2 *online* "capacity ceiling" is **over-claimed** — refuted by its own offline existence-proof, explained by a 553× optimizer-step deficit + over-flagger composition drift, and showing the undertrained-drift (not saturation) curve signature.
- The *absolute* ~0.80 ceiling is **genuinely unresolved** (offline still-rising-but-noisy, 88% of training data unused). The A-champion's steelman for ~0.80 is plausible but rests on an *inferred* asymptote, not an observed plateau.
- Honest caveats: all single-seed; offline "still rising" is within per-epoch noise (could be a noisy plateau); EXP-1 partially overlaps B-online 1b; the online-regime-corrosive hypothesis (vs pure undertraining) is the one live alternative that keeps this from a clean DATA-BOTTLENECK.

**Bottom line for the thesis:** do not write "VL-7B + LoRA hits a capacity ceiling at ~0.78/0.80." Write "online co-evolution under a tiny, positive-skewed, unselected budget recalibrates but cannot exceed the frozen-live critic; the offline-trained eyes (0.8007, still rising on 12% of data) remain the effective deployable level; whether that level is the model's true capacity is **not yet established** and requires the volume-matched / full-data probe (§6)."

---

## 9. Artifacts
- Audit scripts (this audit): `experiments/audit/stepE2_01_training_volume.py`, `stepE2_02_curve_shape.py`, `stepE2_03_variable_parity.py` (+ matching `.json`).
- Adversarial workflow: `stepE2-ceiling-adversarial-review` (4 lenses + synthesis; run `wf_9be3c44b-e5a`).
- Corroborating prior recompute (pre-run audit, superseded for its verdict): `experiments/audit/results/audit_B_stepE_recompute.json`.
- Sources read: `outputs/exp25cls_vlora/history.json`, `logs/exp28_full/full.log`, `experiments/results/exp28_fulltest_*.json`, `experiments/configs/exp28_redcombo_vlora_online.yaml`, `data/v25cls_features_{train,test}.pt`, Misviz-synth manifest (train=46,164 / train_small=5,522 / test=2,343).
