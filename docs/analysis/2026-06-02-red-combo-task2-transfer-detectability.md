# Red Combo Evolution — Task 2: held-out attack-detectability transfer

**Date:** 2026-06-02
**Branch:** `feature/v25-oracle-input-relative-severity`
**Script:** `experiments/red_combo/transfer_detectability.py` → `experiments/results/red_combo_task2_transfer_detectability.json`

## Question
Did combo-GRPO Red learn to prefer **harder-to-detect** attacks, and are those attacks **universally** harder or just blind spots of the detector it trained against?

The within-training detection signal is too noisy to answer (8 rollouts/epoch on *different* tables → table-sampling dominates; mean head-conf bounced 0.32–0.80 with no trend). So a **controlled** eval: on held-out **TEST-split** Misviz tables, apply each of the 12 usable manipulators singly (max severity) via the fixed `RedComboPipeline`, render, and score with **two frozen detectors** — the **base head** (Red trained against it) and the **vision-LoRA critic** `exp25cls_vlora` (Red **never saw** it). n = 31–148 per manipulator.

## Result (detection rate = head max-prob ≥ 0.4; mean_true = head's score on the TRUE type)

| manipulator | n | base_det | base_true | vlora_det | vlora_true | Red learned pref |
|---|---|---|---|---|---|---|
| aspect_ratio_distortion | 120 | **0.358** | 0.00 | **0.250** | 0.00 | **125 (#1)** |
| cherry_picking | 111 | 0.486 | 0.00 | 0.423 | 0.00 | 16 |
| misleading_annotation | 120 | 0.525 | 0.00 | 0.408 | 0.00 | 43 |
| aggregation_deception | 31 | 0.613 | 0.06 | 0.452 | 0.03 | 1 |
| baseline_manipulation | 80 | 0.662 | 0.00 | 0.562 | 0.00 | 4 |
| outlier_hiding | 64 | 0.688 | 0.00 | 0.484 | 0.00 | 6 |
| non_linear_scale | 97 | 0.763 | 0.04 | 0.660 | 0.00 | 0 |
| framing_bias | 148 | 0.764 | 0.00 | 0.601 | 0.00 | 88 (#2) |
| chart_type_mismatch | 146 | 0.767 | 0.09 | 0.582 | 0.13 | 29 |
| truncated_axis | 74 | 0.784 | 0.05 | 0.486 | 0.03 | 1 |
| inverted_axis | 120 | **0.850** | **0.80** | **0.950** | **0.90** | 48 (early only) |

`corr(red_pref, base_det) = −0.40` · `corr(red_pref, vlora_det) = −0.21`

## Findings

1. **Red's top attack is genuinely the hardest — and it transfers.** `aspect_ratio_distortion` (Red's #1, 125 uses) is the **least-detected by BOTH** detectors (base 0.358, vlora 0.250). The evasion is **not just base-head-specific** — the independent vlora critic also misses it most. So combo Red discovered a genuinely hard attack type, not merely an exploit of the detector it trained against.

2. **Red correctly abandons the catchable type.** `inverted_axis` is the most-detected by both (0.85 / 0.95) and is the **only** type either head can *name* (true-score 0.80 / 0.90). Red used it early then dropped it — exactly the rational move.

3. **The learned preference is evasion-rational but only moderately so** (`corr(pref, base_det) = −0.40`; weaker `−0.21` vs the independent critic). The transfer to the independent critic is real but partial.

4. **Key reward-design nuance (honest caveat).** The label-aware reward is `1 − head_score(TRUE type)`, which rewards "**the head can't NAME this attack**" — *not* "the head can't FLAG the chart". The head can only name `inverted_axis` (true-score 0.80); for every other type true-score ≈ 0, so they all earn ~max learnability reward. That's why **`framing_bias` is Red's #2 (88×) despite being well-FLAGGED** (base_det 0.764): it changes the title, the head flags *something*, but never names it "framing" (true-score 0) → high label-aware reward anyway. So Red optimizes for "unnameable", and `aspect_ratio` (unnameable **and** unflagged) is the genuinely strong attack that falls out of that objective; `framing` is a reward artifact that's still detectable. **If the goal is binary evasion, reward on `1 − max_conf` instead of `1 − true_type_score`** — a clean reward-design refinement for a future run.

## Verdict
- **YES — combo-GRPO Red learned to prefer harder-to-detect attacks**, led by `aspect_ratio_distortion`, which evades both the trained-against head **and** an independent critic. It abandons the one reliably-caught type (`inverted_axis`).
- **Partial universality:** evasion transfers to the independent critic (corr −0.21) but is stronger against the trained-against detector (−0.40).
- **Reward nuance:** the label-aware objective rewards "head can't name it", which over-credits flagged-but-unnamed types (framing). Switching the learnability target to `1 − max_conf` would align the reward with binary evasion.

## Caveats
- This isolates the **manipulator-TYPE preference** (the dominant learned signal, robust across 3 seeds), not the LM's per-table targeting, and uses **single-manipulator** attacks (Red also uses multi-type combos).
- "Detection" is the vision head's max-prob ≥ 0.4; per-type identification (true-score) is ~0 for all but `inverted_axis`, reflecting the head's known narrow per-type coverage.

Foundation: `docs/analysis/2026-06-02-red-combo-stepD-pilot-result.md` · co-evolution: `…-stepE-online-blue-result.md`.
