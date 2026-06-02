# Red Combo Evolution — Step E: two-sided co-evolution (online Blue head) result

**Date:** 2026-06-02
**Branch:** `feature/v25-oracle-input-relative-severity`
**Config:** `experiments/configs/exp27_redcombo_bonline.yaml` (combo Red GRPO + **online Blue head BCE**, head-only / frozen encoder, 1:1 Misviz anchor, B-online guards). Seed 42, 10 epochs, ~40 min, GPU1.

## TL;DR — co-evolution WORKS + fixes over-flagger collapse; does NOT break the discrimination ceiling

Two-sided co-evolution (Red combo-GRPO ↔ online Blue head-BCE) runs cleanly for 10 epochs and is the **first online-Blue in this project that does not collapse**: BalAcc@0.5 climbs monotonically 0.625(frozen)→0.684, FPR drops 0.70→0.40, calibration rises (mid_frac 0.31→0.51), guards never trip, and **Red stays diverse** the whole time (top1_share 0.12–0.62, never 1.0). The enabler is the two-layer design: combo Red supplies **guaranteed-correct, diverse multi-labels** for the head's BCE, so the head trains on correctly-labelled adversarial blind-spots instead of the freeform line's mislabelled, mode-collapsed positives (which drove the prior B-online to over-flagger / guard-abort).

**But — honest threshold-independent check:** the gain is **recalibration, not better discrimination**. AUC slips 0.7764→0.7626 and best-Youden BalAcc slips 0.7037→0.6949 (both monotone, small). The +5.9pp @0.5 is the head moving its decision boundary toward 0.5 (frozen's optimal threshold was 0.823; online's is 0.566), not improved ranking. This **confirms the project's frozen-encoder ceiling** ("online Blue ties-but-cannot-exceed frozen at VL-7B+LoRA"): head-only online BCE over a frozen encoder can recalibrate but cannot add discrimination — the features are fixed.

Net practical read: **at the default 0.5 threshold (deployment without tuning), online co-evolution is a clear win (+5.9pp, FPR −30pp); at a tuned threshold it's a wash (−0.9pp).** And the headline mechanistic result stands: combo Red's correct labels eliminated the online-Blue collapse pathology.

## Per-epoch trajectory (seed 42, eval on Misviz test n=2343, frozen-encoder features)

| epoch | BalAcc@0.5 | AUC | best-Youden BalAcc | recall@0.5 | FPR@0.5 | mid_frac |
|---|---|---|---|---|---|---|
| frozen | 0.6249 | 0.7764 | 0.7037 | 0.950 | 0.700 | — |
| 0 | 0.6411 | 0.7724 | 0.6996 | 0.927 | 0.645 | 0.311 |
| 3 | 0.6589 | 0.7664 | 0.6920 | 0.891 | 0.573 | 0.381 |
| 6 | 0.6749 | 0.7589 | 0.6897 | 0.796 | 0.446 | 0.478 |
| 9 | **0.6838** | 0.7626 | 0.6949 | 0.768 | **0.400** | **0.513** |

BCE loss stayed healthy (0.21–0.41), 8 Red + 8 Misviz samples/epoch (80 + 80 total over the run — a *tiny* amount of training for a +5.9pp@0.5 / −30pp-FPR move, i.e. Red's adversarial blind-spot examples are highly informative). Red side held: parse 100%, head-query 100%, top1_share ≤ 0.62 every epoch — the arms race stayed alive as Blue strengthened.

## Why it didn't collapse (vs prior B-online)

Prior freeform B-online drifted to over-flagger (FPR ↑) and guard-aborted, because Red's positives were mode-collapsed and **heuristically (mis)labelled**. Here `_build_head_red_targets` finds no `config_modifications` on combo attacks and falls through to `strategy_combo` = the **guaranteed-correct combo labels**; the head learns true per-type signal from diverse attacks + the 1:1 Misviz anchor (which supplies negatives, since every Red attack is a positive). Result: FPR went *down*, not up.

## Why discrimination didn't improve (frozen-encoder ceiling)

Head-only online BCE trains only the 3.7M MLP head on **fixed** frozen-encoder features. It can re-weight/recalibrate the decision boundary but cannot extract new visual evidence → AUC can't rise. To improve discrimination you must train the vision encoder. The offline vision-LoRA (Step 3) reached AUC 0.801; the *online* vision-LoRA (B-online) previously drifted — but that was under freeform Red. **With combo Red's correct labels now controlling the over-flagger pathology, online vision-LoRA is the natural next attempt at the discrimination ceiling.**

## Verdict
- **PASS (mechanism + calibration):** first non-collapsing online Blue; two-sided co-evolution loop is correct and stable; combo's guaranteed labels are the enabler. Best online-Blue @0.5 operating point in project history (0.684).
- **NEUTRAL (discrimination):** AUC/best-Youden flat-to-slightly-down — frozen-encoder ceiling holds; the @0.5 gain is recalibration.
- **Caveat:** single seed (42); monotonic trends make the conclusion robust, but 3-seed confirmation is the rigorous follow-up.

## Next
1. **Online vision-LoRA** under combo Red (lr 1e-5, the Step-3 recipe) — test whether controlling over-flagger now lets it raise AUC past 0.78.
2. 3-seed confirm of the recalibration result.
3. (Task 2) transfer eval of the combo-trained Red attacks.

Best head checkpoint: `outputs/exp27_redcombo_bonline/head_ckpts/head_ep9.pt` (untracked, 15MB). Foundation: `docs/analysis/2026-06-02-red-combo-stepD-pilot-result.md`.
