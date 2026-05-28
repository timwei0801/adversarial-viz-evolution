# v24l full eval (n=2343) — DOES NOT beat v24f canonical

**Date**: 2026-05-28
**Result file**: `experiments/results/phase_d_v24l/exp18_external_eval_misviz_blue-v24l-final_full_20260528_110028.json`
**Baseline**: `experiments/results/phase_d_v24f/exp18_external_eval_misviz_blue-v24f_full_20260527_191352.json`

---

## Headline

**v24l full BalAcc = 0.5110 / Youden J = +0.022 < v24f 0.5731 / +0.146**

The quick (n=200) eval was misleadingly optimistic. On canonical n=2343 Misviz-synth test, v24l is **worse than v24f** by 6.2pp BalAcc and 12.4pp Youden J. The "NEW BEST" framing in commit 64c97e9 was based only on the skewed quick eval (80% positive ratio); the full eval (63.7% positive) collapses the apparent gain.

**v24f remains the project best on canonical OOD eval.**

---

## Full canonical metrics

| Metric | v24l-final | v24f | Δ |
|---|---:|---:|---:|
| n_samples | 2343 | 2343 | — |
| pos_ratio | 0.637 | 0.637 | identical |
| accuracy | 0.3884 | 0.5356 | **−0.147** |
| precision | 0.7273 | 0.7253 | +0.002 (≈ same) |
| recall | **0.0643** | **0.4367** | **−0.372** |
| FPR | **0.0424** | **0.2906** | **−0.248** |
| BalAcc | **0.5110** | **0.5731** | **−0.062** |
| Youden J | **+0.0219** | **+0.1461** | **−0.124** |

**Confusion matrices** (TN, FP, FN, TP):
- v24l: 814, 36, 1397, **96**
- v24f: 603, 247, 841, **652**

---

## Interpretation: same ROC, different operating point

Precision is **byte-identical** between the two (0.7273 vs 0.7253). When v24l does flag, it's about as accurate as v24f. The difference is purely operating point:

- v24f sits at TPR 0.44 / FPR 0.29 — balanced-conservative
- v24l sits at TPR 0.06 / FPR 0.04 — near under-flagger

v24l essentially **slid down the ROC curve** toward the origin. The pure-GRPO loop (Active Attacks disabled, v24f cold-start) made Blue more conservative, but did NOT improve discrimination. Both adapters operate on roughly the same diagonal of {precision ≈ 0.72, J ≈ 0.02–0.15}.

This is the **same two-attractor pattern** documented in v22-final-synthesis: GRPO can flip Blue between operating points on a fixed-quality ROC, but cannot push beyond ~0.15 Youden J.

---

## Why quick eval misled us

| Eval | n | pos_ratio | v24l BalAcc | v24l recall | v24l FPR |
|---|---:|---:|---:|---:|---:|
| quick | 200 | 0.80 | 0.5906 | 0.181 | 0.000 |
| full | 2343 | 0.637 | **0.5110** | **0.064** | 0.042 |

Quick has 4× more positive samples than negative; v24l's near-zero FPR was effortless when there were only 40 negatives. On the full split's 850 negatives, FPR creeps up to 4.2% while recall stays low — the metric collapses.

**Lesson re-confirmed**: quick eval over-rewards conservative adapters. Always use full eval before declaring a new best. Commit 64c97e9 should be retroactively framed as "v24l = useful negative result for the AA-disabled hypothesis," not "new best."

---

## What v24l confirms

1. **Active Attacks SFT is harmful** at this scale (v24g/i/j/k all collapsed to over-flagger when AA fired). Disabling AA breaks the collapse pattern.
2. But pure GRPO **alone** (10 ep, v24f cold-start, no AA) **doesn't unlock new discrimination either**. It just nudges Blue to a more conservative point on the same precision diagonal.
3. The {0.55, 0.57} BalAcc ceiling holds across all v17–v24 adapters with two operating-point clusters (over-flagger ≈ 0.50, balanced ≈ 0.57).

---

## v24m hypothesis revisited

Original (handoff §7.A): "v24l's recall=0.18 may climb past 0.30 with more training while keeping precision=1.0."

Now that quick was 0.18 but full is 0.064, the trajectory is different. Per-epoch recall (full eval would be needed for true progression but quick gives a hint):
- ep4: 0.000
- ep8: 0.056 (quick)
- ep10 (final): 0.181 quick / **0.064 full**

If recall continues growing roughly linearly with epochs, v24m at ep20 might land at recall 0.10–0.15 (full) and BalAcc maybe 0.52–0.54. Still under v24f 0.5731. But:
- v24m is cheap (~1.5h training + ~3h eval)
- A clean negative result is informative — it would close the "more pure GRPO is enough" door
- An unexpected positive (recall jumps to 0.30+) would be a major finding

**Decision**: launch v24m as planned, in parallel spawn an audit subagent to identify orthogonal optimization paths.

---

## Next iteration

1. ✅ memo + commit (this doc)
2. Spawn audit subagent (read-only, no GPU) on root cause: why is the precision diagonal stuck at J ≈ 0.15?
3. Kill vLLM, launch v24m
4. While v24m runs (~1.5h), proceed with active-mining design (handoff §7.C) based on audit output
5. Re-evaluate after v24m completes
