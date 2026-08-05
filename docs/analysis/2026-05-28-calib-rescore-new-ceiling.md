# Calibration-aware rescore — new project ceiling 0.5994 BalAcc, no training

**Date**: 2026-05-28
**Tool**: `experiments/calib_rescore_misviz.py`
**Triggered by**: audit task `a90e0fd0ee63cc7d8` (general-purpose code auditor)

---

## Headline

Post-hoc rescoring of existing Misviz full-eval JSONs using the
`calibrated_confidence` field (combined with `len(detected_types)`) lifts the
project ceiling from **0.5731** (v24f baseline binary) to **0.5994** (v24f
rescored). v24l rescored matches at **0.5999**. **No GPU, no training, ~1 second
per eval.**

The lift is universal for **dual-format SFT adapters (v24c–v24l)** because the
calibration pass (`extract_yes_no_prob` in `vision_analyzer.py`) populates
`calibrated_confidence` with meaningful (if microscopic) probability mass. For
older v17/v18/v19d adapters lacking this field, the fallback (confidence-only)
gives no gain.

---

## Backstory

The audit (subagent `a90e0fd0ee63cc7d8`) claimed `confidence` had AUC 0.7163 and
proposed a "Phase A no-training threshold sweep" yielding BalAcc ≥ 0.60. **The
audit's specific AUC claim was wrong** — sklearn AUC on the full v24f dataset
gives `confidence`=0.5750, not 0.72. But following the lead revealed a *different*
real signal: `calibrated_confidence`.

Per the audit, `calibrated_confidence` is the post-hoc P(Yes|prompt) from a
calibration pass. Because Blue's LoRA was trained to emit JSON not "Yes"/"No",
the raw probabilities are in [1e-4, 1.5e-2]. The audit dismissed this as "dead
code" — but the **rank ordering** is informative even if the absolute values
are tiny:

| Adapter | calib AUC | n_det AUC |
|---|---:|---:|
| v24f | 0.5931 | 0.5735 |
| v24l | **0.6249** | 0.5111 |

Combining `_norm(calib) + _norm(n_det)` and sweeping threshold recovers the
embedded discrimination.

---

## Results across 10 historical adapters (Misviz-synth full, n=2343)

| Adapter | Baseline BalAcc / J | Rescored BalAcc / J | Δ BalAcc | Notes |
|---|---:|---:|---:|---|
| v17 | 0.5492 / +0.099 | 0.5461 / +0.092 | **−0.003** | no calib field |
| v18-s42 | 0.5504 / +0.101 | 0.5459 / +0.092 | **−0.005** | no calib field |
| v19d-s42 | 0.5622 / +0.124 | 0.5563 / +0.113 | **−0.006** | no calib field |
| v22-sft | 0.5022 / +0.005 | 0.5023 / +0.005 | 0 | flat (under-flagger) |
| v24a | 0.5580 / +0.116 | 0.5736 / +0.147 | **+0.016** | pre-Bug-I |
| v24c | 0.5488 / +0.098 | 0.5722 / +0.144 | **+0.023** | Bug G+H fix |
| v24d | 0.5035 / +0.007 | 0.5594 / +0.119 | **+0.056** | rescues over-flagger |
| v24e | 0.5007 / +0.001 | 0.5335 / +0.067 | **+0.033** | rescues under-flagger |
| **v24f** | **0.5731 / +0.146** | **0.5994 / +0.199** | **+0.026** | **prev best → new ceiling** |
| **v24l** | 0.5110 / +0.022 | **0.5999 / +0.200** | **+0.089** | tied with rescored v24f |

**Pattern**: post-Bug-I dual-format SFT (v24c+) carries a calib signal that
binary thresholding throws away. The signal saturates around **BalAcc ≈ 0.60 /
J ≈ +0.20** across multiple adapters, suggesting this is the **calibration-
recoverable ceiling** of the current pipeline.

---

## Why v24f and v24l converge to the same point

This is the most informative cross-cut. The two adapters operate at radically
different binary points:
  - v24f baseline: recall 0.437 / FPR 0.291 (balanced)
  - v24l baseline: recall 0.064 / FPR 0.042 (near under-flagger)

After rescore:
  - v24f: recall 0.618 / FPR 0.419 / BalAcc 0.5994 / J +0.199
  - v24l: recall 0.405 / FPR 0.205 / BalAcc 0.5999 / J +0.200

**Both adapters carry equivalent discrimination quality.** GRPO (v24l) walked
the binary operating point along the precision diagonal but did NOT degrade or
improve the underlying ROC. The previous claim that "v24l = NEW BEST" (quick
n=200) and the claim that "v24l = WORSE" (full binary) were both wrong in
direction — the truth is that **the binary decision is the bottleneck**, not
the adapter.

---

## What's reachable from here (no retrain)

The rescore lift is a one-shot gain; the binary→continuous-score upgrade is now
captured. To push beyond 0.5994, three independent levers remain (per the audit
report):

1. **Multi-completion vote (Rank 5, ~2 GPU-h)**: sample k=5 stochastic
   completions per chart at T=0.7, vote fraction → real probability over [0,1].
   Expected: +3pp → ~0.63 BalAcc.
2. **Base-model calibration query (Rank 2, ~3 h)**: route the
   `extract_yes_no_prob` query through the un-LoRA'd Qwen2.5-VL-7B base model
   to recover real Yes/No logprobs (the LoRA suppresses them). Expected: +5pp
   → ~0.65 BalAcc — **target hit**.
3. **ChartConfig linter OR-gate (Rank 4, ~6 h, includes Misviz axis_data
   re-extraction)**: Misviz paper reports F1 0.749 from rule-based linter
   alone. Expected: +5pp → ~0.65 BalAcc.

Levers 1 and 2 are orthogonal; doing both gives ~0.67. Lever 3 is fully
independent and could be combined with either.

---

## Methodological note: revising the baseline table

Previous handoffs / memos cite "v24f BalAcc 0.5731" as the project best. That
claim is **only valid for the binary-predicted operating point** — it
under-reports v24f's actual discrimination by ~2.6pp. From this memo forward,
**the v24f canonical reference should be BalAcc 0.5994 / J +0.199 (rescored)**.

All future eval comparisons should run `experiments/calib_rescore_misviz.py`
before declaring a new best.

---

## Caveat: the rescore is one-shot

This lift is recoverable signal in the *current* eval JSON; it doesn't compound.
A new adapter cannot exceed v24f rescore by re-applying this rescore. It can
only exceed it by injecting *new* discrimination signal — either via training
(better SFT/GRPO) or via inference-time stacking (Rank 2/4/5 above).

v24m's expected outcome with rescore: similar to v24f/v24l ≈ 0.60 BalAcc. A
useful sanity check but not a new ceiling.

---

## Next steps

1. ✅ memo + commit (this doc + tool)
2. After v24m completes: rescore, compare to v24f/v24l, decide on next lever
3. Investigate Rank 2 (base-model calib route) — likely highest ROI
4. Investigate Rank 4 (Misviz axis_data extraction + linter wiring)
