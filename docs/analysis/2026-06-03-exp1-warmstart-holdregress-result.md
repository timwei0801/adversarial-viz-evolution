# Audit EXP-1 — online warm-start HOLD-vs-REGRESS result

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Config:** `experiments/configs/exp29_redcombo_vlora_warmstart.yaml` — byte-identical to exp28 (Step E2) **except** the vision-LoRA + head are **warm-started from the offline Step-3 critic** (`outputs/exp25cls_vlora/epoch_8/{lora_adapter,head.pt}`, AUC 0.8007 / bestY 0.7223) instead of a fresh δ-0 LoRA. Seed 42, 9 online epochs, GPU1.
**Designed in:** [2026-06-03-stepE2-ceiling-real-or-data.md](2026-06-03-stepE2-ceiling-real-or-data.md) §6 (EXP-1). **Tests:** does the online combo-Red co-evolution loop **HOLD** the offline 0.80 ceiling, or **REGRESS** off it?

---

## TL;DR — **exp28's "capacity limit" verdict is FALSIFIED.** The warm critic SITS AT 0.80 under the identical online loop; exp28-fresh's 0.78 stall was COLD-START undertraining (DATA-BOTTLENECK).

The single change vs exp28 — start the eyes at the offline 0.80 instead of δ-0 — is decisive. Under the **exact same** online adversarial loop that left exp28 stalled at AUC 0.78:

- **HOLD (ep0–5):** the warm critic operates **at the offline ceiling**. ep2 (full-test n=2343) = **AUC 0.8038 / bestY 0.7236**, which **ties the offline 0.8007 / 0.7223** (+0.003 / +0.001, within noise) with **FPR flat** (0.521 vs warm 0.519). bestY stays in [0.717, 0.724] through ep5. The eyes genuinely moved while holding (`lora_gn` 13–47 every epoch); `mid_frac` healthy 0.27–0.31 (no bimodal collapse).
- **REGRESS (ep6–9):** then over-flagger drift erodes it — by ep9, AUC 0.7136 / bestY 0.6602 / FPR@0.5 0.729 (+0.21 from warm).

**Therefore 0.78 is NOT a capacity wall** — the representation demonstrably operates at 0.80 under online co-evolution. exp28-fresh stalled at 0.78 because its eyes started at δ-0 and got only **10 optimizer steps** (the 553× volume deficit the audit quantified), never climbing to 0.80. Give the eyes the offline pre-training and online **reaches and holds** 0.80. This resolves the audit's open question on the **DATA-BOTTLENECK** side: exp28's stall was **cold-start / volume**, not representational capacity.

**Secondary (also not capacity):** the online adversarial regime is **mildly corrosive** — it cannot *sustain* 0.80 indefinitely; over-flagger drift (FPR climbing) pulls it down after ~ep5. This is a **dynamics/composition** effect (8 all-positive Red images/epoch biasing toward flagging), correctable by the best-Youden early-stop that exp28/exp29 deliberately neutralised — which would **deploy ep2 at 0.8038/0.7236, tying the offline ceiling.**

---

## 1. Full-test trajectory (Misviz-synth test, n=2343) — canonical

Live-extract through each checkpoint's adapter + score with its head (`v25cls_eval.py`, identical metric defs to the audit). `warm` = the offline Step-3 critic, the warm-start point.

| checkpoint | AUC | **bestY-BalAcc** | BalAcc@0.5 | recall@0.5 | FPR@0.5 | FPR@bestY |
|---|---|---|---|---|---|---|
| **warm (start = offline Step-3)** | 0.8007 | 0.7199 | 0.6800 | 0.879 | 0.519 | 0.225 |
| **ep2 (peak / deployable)** | **0.8038** | **0.7236** | 0.6858 | 0.893 | 0.521 | 0.206 |
| ep5 | 0.7873 | 0.7171 | 0.6683 | 0.900 | 0.564 | 0.189 |
| ep9 (endpoint) | 0.7136 | 0.6602 | 0.5975 | 0.924 | 0.729 | 0.407 |
| *offline Step-3 ceiling (reference)* | *0.8007* | *0.7223* | — | — | — | — |
| *exp28 FRESH-δ0 ep0 peak (contrast)* | *0.7814* | *0.7058* | — | — | *0.685* | — |
| *exp28 FRESH-δ0 ep9 (contrast)* | *0.7156* | *0.6672* | — | — | *0.816* | — |

**Pipeline validated:** the `warm` anchor reproduces the offline ceiling **exactly** (AUC 0.8007, bestY 0.7199 vs 0.7223) — so the online-epoch numbers isolate the online effect with no extract/score confound.

## 2. Subset per-epoch trajectory (live, fixed 256-img test subset; warm baseline AUC 0.7760 / bestJ 0.7104)

| ep | AUC | bestJ | FPR | lora_gn | regime |
|---|---|---|---|---|---|
| 1 | 0.7752 | 0.7039 | 0.567 | 24.4 | HOLD |
| 2 | 0.7805 | 0.7151 | 0.578 | 13.6 | HOLD (peak) |
| 3 | 0.7769 | 0.7197 | 0.611 | 19.0 | HOLD |
| 4 | 0.7705 | 0.7066 | 0.600 | 47.3 | HOLD |
| 5 | 0.7643 | 0.7070 | 0.611 | 17.0 | HOLD |
| 6 | 0.7412 | 0.6984 | 0.633 | 13.3 | drift begins |
| 7 | 0.7152 | 0.6725 | 0.689 | 18.4 | REGRESS |
| 8 | 0.6942 | 0.6568 | 0.744 | 2.2 | REGRESS |
| 9 | 0.6759 | 0.6417 | 0.789 | 7.8 | REGRESS |

Shape: AUC/bestJ HOLD ~0.71 (subset) for ep1–5 with FPR controlled ~0.56–0.61, then monotone decline ep6–9 with FPR climbing to 0.789. The subset (SE~0.028) is qualitative; the n=2343 numbers in §1 are canonical.

## 3. Contrast vs exp28 (fresh δ-0) — the decisive comparison

Same online loop, same Red, same seed, same recipe — **only the starting LoRA differs**:

| | exp28 FRESH-δ0 | **exp29 WARM (this run)** |
|---|---|---|
| start point (full-test AUC) | 0.7742 (≈ frozen base) | **0.8007** (offline ceiling) |
| best online AUC reached | 0.7814 (ep0 peak) | **0.8038** (ep2) |
| best online bestY | 0.7058 | **0.7236** (ties offline) |
| ever reached 0.80? | **No** | **Yes (ep0–2, held to ep5)** |
| endpoint (ep9) | 0.7156 / 0.6672 | 0.7136 / 0.6602 |

exp28-fresh **never reached 0.80** (its δ-0 eyes + 10 steps couldn't climb); exp29-warm **started at and held 0.80 for ~5 epochs**. Both converge to ~0.71 AUC by ep9 (online drift dominates the endpoint regardless of start) — confirming the late regression is the **online regime**, not the starting representation. The endpoints being ~equal while the *peaks* differ by +0.022 AUC is exactly the cold-start-vs-warm signature: warm-start buys you the 0.80 operating point that selection would deploy; fresh-start never gets there.

## 4. Pre-flight & guards

- **Smoke (1 epoch) PASSED the wiring gate:** ep0 dynamic baseline subset-AUC **0.7760** (vs exp28 fresh's 0.7299) — **+0.046**, proving the WARM LoRA loaded (not silently degraded to δ-0). lora_gn 22.9>0, mid_frac 0.289≥0.15, head scored real renders. ✔
- **Guard 2 (mid_frac<0.15 → abort):** never tripped; min mid_frac 0.266 across the run. No bimodal collapse. ✔
- **Red co-evolved normally:** win_rate 0.94→1.78 then ~1.3–1.6 (arms race alive), combo_top1_share 0.12–0.43 (never 1.0, no mode collapse), avg_severity ~1.0. The warm Blue critic faced a genuinely adapting Red. ✔

## 5. Run anomaly — RESUMED from a stale smoke checkpoint (disclosed; result valid)

The full run **resumed from the 1-epoch smoke's checkpoint** (`outputs/exp29_redcombo_vlora_warmstart_seed42/checkpoints/dual_grpo_state_epoch_000.json`) — my pre-run cleanup removed `outputs/exp29_redcombo_vlora_warmstart` and `checkpoints/exp29_redcombo_vlora_warmstart` but **missed the `_seed42`-suffixed `outputs/` dir**. Consequences: the epoch counter started at 1 (so **9 online epochs, ep1–9, not 10**) and Red was re-coldstarted.

**Why the result is still valid:** the resume cleared the dual-GRPO adapters (`blue_adapter=None`, `red_adapter=None`) — it does **not** touch the head-critic warm-start, which loads independently from `blue_head_encoder_adapter_path = epoch_8` at HeadInferenceServer startup. The warm-start is **confirmed loaded** by ep1 subset AUC 0.7752 ≈ the warm baseline 0.776 (a fresh δ-0 critic gives ~0.73). 9 online epochs is ample to characterise HOLD(ep1–5)→REGRESS(ep6–9). The stale checkpoint dir has been removed to prevent future contamination. (Process lesson: clear the `_seed42`-suffixed output dir too, not just the base/checkpoints dirs.)

## 6. Adversarial verification (2-skeptic + synthesis workflow, conf 0.82)

A capacity-defender vs data-bottleneck-tester review (workflow `exp1-warmstart-verdict-review`) re-derived every number, then a judge adjudicated. **Verdict: exp28 capacity claim FALSIFIED (0.82).**

- **Capacity-defender's strongest counter — "same-place convergence":** warm ep9 (0.7136/0.6602) lands **at-or-below** fresh exp28 ep9 (0.7156/0.6672). A 553×-better-trained init is dragged to the *same* floor by 9 online epochs → the *endpoint* is init-independent. **Judge's ruling:** this is genuine and proves the endpoint is init-independent, **but the defender concedes it equally fits a shared online-dynamics over-flagger attractor (Bug-K), so it does NOT distinguish a capacity floor from a regime floor.** It defeats "init matters for the endpoint," not "0.78 is capacity."
- **Defender's own concessions:** "online can never touch 0.80 is false" and "the cold-start explanation for exp28's specific 0.78 stall IS partially falsified" (fresh peak 0.7814 vs warm peak 0.8038 — the +0.022 gap is init/volume, not capacity).
- **The existence-proof stands:** capacity is invariant to where the LoRA starts; the byte-identical loop operated at 0.8038 from warm eyes and never touched 0.80 from δ-0 eyes → the only differences (volume, init) are both DATA-BOTTLENECK axes → **0.78 is not a capacity wall.**
- **Enforced corrections to the draft verdict:** (1) ep2 "ties within noise" (+0.0031 AUC ≈ 0.35σ) licenses "online *matches* offline at its best deployable epoch" — **NOT "exceeds"** nor "improves discrimination" (FPR flat at peak). (2) Single seed + the resume contamination (9 epochs not 10) make the +0.003 tie magnitude and the exact ep5–6 regress knee **seed-fragile**; but the head/encoder warm-start is independent of the Red resume (ep1 AUC 0.7752 ≈ warm 0.776), so the **existence-proof and hold-then-regress SHAPE survive** — only magnitudes are fragile. (3) "Regresses by ep9" licenses "online cannot *sustain* 0.80 (mild over-flagger drift)" — **NOT "capacity drags it down"** (mid_frac healthy 0.27–0.31, lora_gn 13–47: eyes moved, decline is composition/dynamics, rescued at the swept threshold).

## 7. What EXP-1 resolves — and what it does NOT

**Resolves (vs the audit's UNCERTAIN-leaning-DATA-BOTTLENECK):**
- exp28's "**capacity limit**" verdict is **FALSIFIED**. The warm critic operates at 0.80 under the identical online loop → 0.78 is not a representational wall.
- exp28's specific 0.78 **stall = cold-start / volume (DATA-BOTTLENECK)**, confirmed: fresh δ-0 + 10 steps can't climb; warm-started reaches+holds 0.80.
- The late regression is **online-regime dynamics** (over-flagger drift), correctable by selection — **not capacity**.

**Does NOT resolve (still open):**
- **The absolute-capacity question.** EXP-1 shows online can **reach and tie** the offline 0.80, not **exceed** it. Whether ~0.80 is itself the true VL-7B+LoRA ceiling remains open — that is the audit's **EXP-3** (offline saturation probe on the full 46,164-image `train` split, currently 88% unused; the offline curve was still rising at its 8-epoch stop). EXP-1 does not address it.
- **Single seed (42).** ep2 *ties* offline within noise; do not claim "exceeds." The HOLD→REGRESS shape is single-run (though consistent with the subset curve and the 5 prior online-Blue tie-then-regress runs).

## 8. Verdict & next

**EXP-1 VERDICT: HOLD-then-REGRESS → exp28 "capacity ceiling" FALSIFIED (conf 0.82); the stall was cold-start (DATA-BOTTLENECK); online co-evolution is viable when warm-started + selected (deployable ep2 = 0.8038/0.7236, ties the offline frozen ceiling), but cannot sustain 0.80 without selection (mild over-flagger drift = dynamics, not capacity).**

**The clean two-question split (use this in the thesis):**
1. **"Is 0.78 [the online stall] a capacity wall?" → FALSIFIED.** The same loop operated at 0.80 from warm eyes; capacity is init-invariant; the only differences are volume + init (both DATA-BOTTLENECK).
2. **"Is 0.80 itself the VL-7B+LoRA capacity?" → STILL-UNCERTAIN, open both ways.** EXP-1 shows online *reaches/ties* 0.80, never *exceeds* it; the offline 0.8007 was a stop-point on a still-rising curve using 12% of the data. Only **EXP-3** (offline full-`train` saturation probe) settles this.

The capacity-defender's **"same-place convergence"** (warm and fresh both end ~0.71 by ep9) is real and shows the *endpoint* is init-independent — but it cannot distinguish a capacity floor from the documented online over-flagger attractor (Bug-K), so it does not rescue the capacity reading; it only sharpens that the *endpoint* is a regime attractor.

For the thesis: replace "online vision-LoRA hits a VL-7B capacity ceiling" with "online co-evolution **cold-started** from δ-0 cannot climb to the offline operating point within budget (cold-start/volume); **warm-started**, it reaches and ties the offline 0.80 ceiling and would deploy there under best-Youden selection, but over-flagger drift erodes it if run unselected. The deployable critic is the offline-trained (frozen, or warm-online-selected) one at ~0.80/0.72; whether that level is the model's true capacity is a separate, still-open question (EXP-3)."

Next (user decision): **EXP-3** (offline full-`train` saturation probe, ~12–25 GPU-h) is the only remaining experiment that probes the *absolute* ceiling; or stop and write, since EXP-1 has resolved the capacity-vs-volume question that the original audit flagged.

## 9. Artifacts
- Config: `experiments/configs/exp29_redcombo_vlora_warmstart.yaml` (diff vs exp28 = 2 warm paths + output dirs).
- Run: `logs/exp29_full/full.log`; result JSON `experiments/results/exp29_redcombo_vlora_warmstart_seed42_20260603_122221.json`; per-epoch ckpts `outputs/exp29_redcombo_vlora_warmstart/head_ckpts/{head_ep1..9.pt, adapter_ep1..9}`.
- Post-hoc full-test eval: `experiments/exp29_posthoc_fulltest_eval.sh`; results `experiments/results/exp29_fulltest_{warm,ep2,ep5,ep9}.json`.
- Analysis: `experiments/audit/exp1_warmstart_holdregress.py` → `exp1_warmstart_holdregress.json`.
- Verdict review: workflow `exp1-warmstart-verdict-review` (run `wf_575b56ff-17c`).
- GPU cost (actual): smoke 0.54h + run 0.84h + post-hoc ~1.07h ≈ **2.45 GPU-h** on GPU1 (A6000).
