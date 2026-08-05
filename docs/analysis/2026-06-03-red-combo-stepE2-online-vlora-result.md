> **⚠️ AUDIT CORRECTION (2026-06-03, [stepE2-ceiling-real-or-data.md](2026-06-03-stepE2-ceiling-real-or-data.md)):**
> The headline **"CEILING / capacity limit"** verdict below is **OVER-CLAIMED** and is downgraded to
> **UNCERTAIN-NEEDS-EXPERIMENT, leaning DATA-BOTTLENECK.** The *online* stall is a **training-volume /
> online-dynamics** floor, not a model-capacity ceiling: online gave the vision-LoRA **10 optimizer steps**
> vs offline's **~5,528** (552.8× gap), and the **same recipe run offline reached 0.8007 > online's 0.78**,
> which logically refutes a capacity ceiling at 0.78. The online curve is **undertrained-drift** (peak-then-
> 100%-monotone-decline, FPR 0.698→0.816, BCE loss never converging), not a saturation plateau.
> **Factual fix:** offline ran **8 epochs (44,176 image-passes)**, *not* the "12 ep / 66,264" stated below;
> and offline 0.8007 was reached with only **12% (5,522/46,164)** of the available `train` data while *still
> rising*, so it is a stop-point, not a demonstrated ceiling. The **narrow** claim that online *ties-but-
> cannot-exceed its frozen-live baseline* **survives** and is kept. See the audit for the decisive experiment
> (warm-start HOLD-vs-REGRESS, ~1 GPU-h) that would settle capacity-vs-volume.

# Red Combo Evolution — Step E2: online vision-LoRA co-evolution result

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Config:** `experiments/configs/exp28_redcombo_vlora_online.yaml` (combo Red GRPO + **online Blue head + vision-LoRA** joint BCE, live forward, fresh zero-init LoRA on the base v25cls encoder, lr 1e-5, 1:1 Misviz anchor, B-online guards). Seed 42, 10 epochs, **0.93 h**, GPU1.
**Builds on:** Step E (`exp27`, head-only online BCE, frozen encoder — first non-collapsing online Blue, AUC 0.7626 @ep9). **Clean control vs Step E:** the **only** changed variable is `blue_head_train_vision_lora_online: false → true` (+ a fresh zero-init vision-LoRA + the forced live-eval flags). Same base head (`head_best.pt`), same combo Red, same oracle, same anchor.

## TL;DR — CEILING. Even with the eyes moving online under combo Red, online vision-LoRA does NOT break the discrimination ceiling.

Step E freed the **brain** (head) and proved online Blue no longer collapses under combo Red. Step E2 frees the **eyes** (vision encoder) to test whether — now that the over-flagger *collapse* is controlled — online vision-LoRA can finally raise discrimination past the frozen-encoder ceiling (AUC 0.7626 → chase 0.78+).

**It cannot.** The eyes genuinely trained (`lora_gn` 1.4–17.1 **every** epoch — the Step-3 grad-checkpointing-detach landmine was avoided; this is NOT a silent degrade to head-only) and Blue never bimodally collapsed (`mid_frac` 0.27–0.32 throughout). But the **threshold-independent** discrimination — best-Youden BalAcc — is **dead flat at the peak and falls thereafter**: frozen-live 0.7051 → ep0 **0.7058** (+0.0007) → ep2 0.7042 → ep9 0.6672. The *only* mover is AUC, by a **statistically-real-but-substantively-trivial** +0.0072 at ep0 (paired DeLong p≈0.002, but 0.77 σ of a single AUC's own SE), which **does not sustain** (AUC 0.7814 → 0.7156 by ep9, with FPR@0.5 drifting 0.685 → 0.816). And even the cherry-picked peak (0.7814) sits **0.019 BELOW the offline Step-3 eyes-moved ceiling (0.8007)** that already exists. This is the textbook CEILING signature: well-conditioned training that the VL-7B base representation cannot convert into separability — consistent with the prior **B-online CONFIRM-CLOSE** ("online Blue ties-but-cannot-exceed frozen at VL-7B+LoRA").

## Headline: full-test (Misviz-synth test, n=2343, pos=1493/neg=850)

All rows use the same `v25cls_eval.py` metric definitions. `bestY-BalAcc` = balanced accuracy at the optimal Youden threshold (**threshold-independent** discrimination — the metric a breakthrough must move). exp28 rows are LIVE-forward extract + score (the encoder changed, so cached features are stale).

| checkpoint | AUC | **bestY-BalAcc** | BalAcc@0.5 | recall@0.5 | FPR@0.5 | mid_frac |
|---|---|---|---|---|---|---|
| frozen CACHED (project baseline) | 0.7764 | 0.7037 | 0.6249 | — | — | — |
| Step E ep9 (head-only online, cached) | 0.7626 | 0.6949 | 0.6838 | — | — | — |
| **exp28 frozen-live** (fresh δ-0 adapter + base head; apples-to-apples control) | 0.7742 | **0.7051** | 0.6264 | 0.950 | 0.698 | 0.265 |
| **exp28 ep0** (peak) | **0.7814** | **0.7058** | 0.6315 | 0.948 | 0.685 | 0.287 |
| **exp28 ep2** | 0.7783 | 0.7042 | 0.6339 | 0.943 | — | 0.310 |
| **exp28 ep9** (final) | 0.7156 | 0.6672 | 0.5677 | 0.952 | **0.816** | 0.268 |
| *offline Step-3 eyes (full train_small, 8 ep [~~12 ep~~ — audit fix]) — stop-point not ceiling* | *0.8007* | *0.7223* | — | — | — | — |

**Live path validated:** frozen-live (fresh δ-0 LoRA, `lora_B=0`) reproduces the frozen baseline to within 0.002 (AUC 0.7742 vs cached 0.7764; bestY 0.7051 vs 0.7037) — so the online evals isolate the LoRA's effect with no cached-vs-live confound.

### The decisive reads
- **best-Youden BalAcc never rises:** 0.7051 → 0.7058 (peak, +0.0007) → 0.6672 (ep9). The optimal operating point's discrimination is unmoved at the peak and degrades after. A breakthrough must raise this; it does not. The +0.0072 AUC at ep0 is re-ranking in ROC regions that don't move the optimal threshold = **cosmetic recalibration, not new separability**.
- **The peak is winner's-curse + doesn't sustain:** ep0 0.7814 is the *max* of a monotonically-declining curve, statistically indistinguishable from ep2 (paired p≈0.28), and by ep9 AUC has fallen to 0.7156 — **below frozen (−0.059) and below Step E ep9 (−0.047)**.
- **Online < offline:** moving the eyes *online* (peak 0.7814 / 0.7058) lands ~0.019 AUC and ~0.017 bestY **below** moving them *offline* (0.8007 / 0.7223). The online budget — only **8 Red + 8 Misviz images per epoch (158 total / 10 optimizer steps)** — is the binding **training-volume** constraint, not the algorithm *and not model capacity* [audit: this sentence IS the DATA-BOTTLENECK argument — it contradicts the verdict's "capacity" label]. Offline reached 0.8007 with ~5522 images × **8** epochs (~~12~~ — audit fix) = 44,176 image-passes / ~5,528 optimizer steps (552.8× the online steps).

## Subset per-epoch trajectory (live, fixed 256-img test subset; frozen-on-subset baseline AUC 0.7299 / bestY 0.6697 / mid 0.277)

| ep | AUC | bestY-BalAcc | mid_frac | FPR@0.5 | lora_gn | BCE loss |
|---|---|---|---|---|---|---|
| 0 | 0.7374 | 0.6848 | 0.285 | 0.733 | 16.61 | 1.60 |
| 1 | 0.7392 | 0.6818 | 0.309 | 0.689 | 1.39 | 0.31 |
| 2 | **0.7396** | 0.6732 | 0.316 | 0.678 | 3.14 | 0.38 |
| 3 | 0.7382 | 0.6776 | 0.316 | 0.733 | 5.06 | 0.95 |
| 4 | 0.7333 | 0.6831 | 0.312 | 0.778 | 11.93 | 1.25 |
| 5 | 0.7209 | 0.6750 | 0.289 | 0.789 | 7.22 | 1.32 |
| 6 | 0.7078 | 0.6703 | 0.281 | 0.811 | 5.30 | 1.61 |
| 7 | 0.6997 | 0.6714 | 0.281 | 0.822 | 12.23 | 1.85 |
| 8 | 0.6951 | 0.6586 | 0.289 | 0.833 | 1.63 | 0.44 |
| 9 | 0.6799 | 0.6509 | 0.285 | 0.833 | 4.66 | 0.71 |

Shape: AUC peaks ep0–2 (~+0.01 over the subset baseline, within the n=256 noise band of ±0.055), then **monotonic decline** to 0.6799; bestY oscillates 0.65–0.68 (flat-to-down vs baseline 0.6697); mid_frac healthy throughout; FPR drifts up 0.678 → 0.833. *(The 256-subset Hanley-McNeil AUC SE ≈ 0.028 ≫ the 0.007 full-test effect, so the subset curve is qualitative; the full-test n=2343 numbers above are canonical.)*

## Guards — all held; run completed clean

- **Eyes genuinely moved (not a silent degrade):** `lora_gn > 0` every epoch (1.4–17.1). The fresh 5.58M-param vision-LoRA on the base encoder trained jointly with the head on the live computation graph (grad-checkpointing OFF, bf16 autocast — the Step-3 recipe). ✔
- **No bimodal collapse:** `mid_frac` 0.27–0.32 (full-test 0.265–0.310) every epoch, never < the 0.15 Guard-2 abort line. ✔
- **Head scored real combo renders:** 79/79 `/critique` `parse=True, render=True, fallback=False` (head reads the rendered combo image, never keyword-fallback). ✔
- **Red did NOT collapse:** combo_top1_share max **0.625** (mean ~0.36, never 1.0); combo_entropy 1.55–2.75; validity & diversity 1.0; win_rate climbs 0.69 → 1.87 (arms race alive). 100% parse. ✔
- **No aborts / OOM / errors**, clean exit (0.93 h incl. cold-start). ✔
- **Operating-point caveat:** at the **default 0.5** threshold the ep9 endpoint is a mild over-flagger (FPR 0.816, BalAcc@0.5 0.5677) — the eyes drifted the bias up, though never into bimodal collapse (mid_frac healthy). The deployed operating point is the swept Youden threshold (FPR@J ≈ 0.29), which keeps ep9 at bestY 0.6672 (degradation, not runaway). Guard 2 (mid_frac, the hard bimodal-collapse line) held; B-online's Guard-3 (AUC-regress) and best-Youden early-stop were intentionally neutralised so the full 10-epoch CEILING shape could be characterised.

## Adversarial verdict review (4-lens workflow + synthesis)

A 4-lens adversarial review (`experiments/exp28_verdict_review.workflow.js`) independently re-derived every number from the result JSONs:
- **statistical → CEILING (0.80):** the ep0 > frozen-live AUC delta (+0.00717) is statistically real by the paired DeLong test (p≈0.002, survives Bonferroni×10, bootstrap P(Δ>0)=0.999) — **not chance noise**, because both share the frozen base. But it is **0.77 σ** of a single AUC's own SE, smaller than the live-vs-cached path gap (0.0022), single-seed, and ep0 is the winner's-curse max of a declining curve (n.s. vs ep2).
- **mechanistic → CEILING (0.82):** best-Youden flat; FPR monotone up; the eyes moved but produced recalibration + eventual drift, not separability; peak still −0.019 below offline 0.8007.
- **comparison-validity → FAIL-narrative (0.85):** caught that "+0.019 over Step E, eyes ROSE" is an **invalid ep0-peak-vs-Step-E-ep9-endpoint** comparison; the like-for-like **ep9-vs-ep9 is exp28 0.7156 < Step E 0.7626 (−0.047)** — online eyes degrade *harder* at the comparable endpoint. (Its secondary claim that "exp28 switched to freeform Red" is a **misread** of the inert legacy `strategy_mode` field — both exp27 and exp28 run `red_action_space: combo`; the Red regime is identical.)
- **alternative-hypothesis → CEILING (0.68).**
- **Synthesis → CEILING:** "genuine, well-conditioned training that the frozen-base representation cannot convert into separability." The breakthrough *narrative* is invalid; the *band* is CEILING (healthy-but-unproductive, drifts — not a collapse from its intended state).

## Verdict

**CEILING.** Online vision-LoRA, even with combo Red controlling the over-flagger *collapse* (Step E's win), does **not** break the VL-7B+LoRA discrimination ceiling. Best-Youden discrimination is flat at the peak and degrades after; the only positive is a **statistically-real-but-substantively-trivial** +0.007 AUC bump that doesn't sustain; and online eyes underperform the offline eyes (0.7814 < 0.8007) they're meant to match. The ceiling is a **capacity** limit (160 online images recalibrate but can't add separability; offline needs ~5522 to reach 0.8007), not a training-dynamics one — which is the clean, publishable thesis conclusion the task pre-registered ("撞天花板就說撞天花板，不調參硬救").

### Honest caveats
- **Single seed (42), single 0.93 h run.** The +0.007 peak is smaller than typical reseed/decode-RNG spread, so paired significance ≠ reproducibility. The CEILING read is reinforced by 3 prior online-Blue runs (Step 2, Step 2-B, B-online Step 1b) all showing the same tie-then-regress pattern, but no exp28 multi-seed exists.
- **The +0.007 AUC ep0 gain is real, not noise** (paired DeLong p≈0.002) — honesty requires saying "real-but-trivial (0.77 σ) and fragile," not "pure noise."
- **At the default 0.5 threshold, ep9 is a mild over-flagger** (FPR 0.816); only the swept Youden threshold rescues it. No bimodal collapse (mid_frac healthy).
- The offline-eyes ceiling (0.8007/0.7223) is cited from exp28's own training-log header + prior Step-3 memory, not re-extracted here.
- The result JSON's in-training block has stale/placeholder fields (`blue_lora_info.current_model=Qwen2.5-14B`, `blue_lora_delta=0.0`) — the real training signal is in `logs/exp28_full/full.log` (`lora_gn`, `mid_frac`) and the post-hoc full-test JSONs.

## Where this sits in the project arc
- **Step E (brain, exp27):** online head-only → recalibrates (AUC 0.7764 → 0.7626 down, BalAcc@0.5 up), no collapse. *Recalibration, not discrimination.*
- **Step E2 (eyes, exp28, this run):** online head + vision-LoRA → tiny transient AUC bump then drift; best-Youden flat. *Still recalibration, not discrimination — now with the eyes confirmed moving.*
- **Conclusion:** neither freeing the brain nor freeing the eyes *online* breaks the frozen-encoder ceiling under VL-7B+LoRA. The **frozen offline Step-3 critic (0.8007 / 0.7223; fused with the 11-rule linter → 0.8328)** remains the effective ceiling. The discrimination ceiling is structural/capacity, not an online-training-dynamics artifact.

## Artifacts
- Config: `experiments/configs/exp28_redcombo_vlora_online.yaml`
- Fresh δ-0 adapter builder: `experiments/make_fresh_vision_lora.py` → `outputs/exp28_fresh_vision_lora/lora_adapter`
- Wiring assert: `experiments/assert_exp28_wiring.py` (25/25 pass)
- Post-hoc eval: `experiments/exp28_posthoc_fulltest_eval.sh`; results `experiments/results/exp28_fulltest_{frozen_live,ep0,ep2,ep9}.json`
- Verdict review: `experiments/exp28_verdict_review.workflow.js`
- Logs: `logs/exp28_smoke/smoke.log`, `logs/exp28_full/full.log`, `logs/exp28_full/posthoc.log`
- Checkpoints: `outputs/exp28_redcombo_vlora_online/head_ckpts/{head_ep0..9.pt, adapter_ep0..9}`

## Next (user decision — NOT auto-continued)
1. **Stop the online line and write.** The CEILING is now triangulated across head-only (Step E), B-online, and eyes (Step E2). Frozen Step-3 + linter fusion (0.8328) is the deployable critic.
2. 3-seed confirm of exp28 (to bound the +0.007 within reseed variance) — *only if* a reviewer demands it.
3. Offline-iterate (harvest combo Red's blind spots → re-run Step-3 offline vision-LoRA with more data) — the only path with headroom, since offline eyes already beat online.
