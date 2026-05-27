# v24f quick eval — Bug I fix breakthrough (n=200 preliminary)

**Date**: 2026-05-27
**Status**: Quick eval (n=200) shows STRONG signal; full eval (n=2343) in progress.

## TL;DR

Dual-format Blue SFT (Bug I fix, v24f) clears 0.60 BalAcc on Misviz-synth
quick eval — first adapter in project history to do so.

| Metric | v24f (n=200) | Best prior (v24a) | v24e (under-flagger) |
|---|---:|---:|---:|
| Accuracy | 0.6350 | — | — |
| Recall (TPR) | 0.6438 | 0.66 | 0.001 |
| FPR | 0.4000 | 0.45 | ~0 |
| Precision | 0.8655 | — | — |
| BalAcc | **0.6219** | 0.5599 | 0.5010 |
| Youden J | **0.2438** | 0.1198 | 0.0020 |
| F1 | 0.7384 | — | — |

Confusion: TP=103, TN=24, FP=16, FN=57.

## What changed

v24f is the SFT cold-start product. NO GRPO, NO bug-fix-of-the-day reward
shaping. The only change vs v24e (BalAcc 0.5010, under-flagger collapse) is:

* **Bug I fix**: dual-format SFT — each Misviz-synth record emitted twice,
  once with vision_analyzer schema (`issues_found` UPPERCASE) and once
  with reasoner schema (`main_issues` lowercase + is_misleading). v24e
  trained on BLUE_USER_PROMPT (single-stage) only; eval expects both
  schemas.

## Per-type accuracy (quick eval subset only)

| Misleader type | Accuracy |
|---|---:|
| binning_manipulation | 0.6452 |
| dual_axis_manipulation | 0.6406 |
| non_linear_scale | 0.6667 |

Other types didn't show up in the first 200 samples (Misviz manifest is
shuffled per seed=42).

## Schema verification

The smoke eval debug logs (n=5) confirmed:
```
vision_analyzer.analyze: "1 issues found"           → Format A working
reasoner.reason: "is_misleading=True, confidence=0.86" → Format B working
```

Both eval-pipeline passes produce well-formed JSON. v24f does not collapse
to the under-flagger attractor that killed v24e.

## Caveats

1. **n=200 not n=2343**. Sampling variance could pull the full result up
   or down by ±5pp. Full eval running now (~4h).
2. **Per-type recall is empty** in the JSON — the result writer didn't
   compute it for the misleader-set-based recall used in W1 analysis.
   The full eval will populate this for the canonical comparison.
3. **No GRPO applied** — this is pure SFT. The "adversarial training" the
   user originally wanted comes from Stage B (exp24g) which builds on
   top of v24f. Stage B kicks off after this full eval completes.

## SFT training stats

```
train_runtime  : 9521.8775 s (2h39m)
train_loss     : 0.12660789  (well-converged, not overfit)
train_samples/s: 1.05
train_steps/s  : 0.066
total_steps    : ~624 (5000 records × 2 epochs)
adapter saved  : outputs/exp24f_blue_sft_dual_format/blue-agent-evolved_lora_checkpoints_seed42/coldstart_v1/lora_adapter
```

Loss 0.127 is non-trivial (v24e was 0.0024 because BLUE_USER_PROMPT was
identical for all 1500 records → easy memorisation). v3's Format B user
prompts vary per chart (different visual_findings text per record), so the
SFT remains a genuine learning task — exactly what we want.

## Next steps

1. **Full v24f eval (n=2343)** — running, confirms or denies the 0.62 BalAcc.
2. **Stage B (exp24g)** — GRPO on top of v24f. Target: BalAcc ≥ 0.65.
3. If Stage B regresses below 0.55 → suspect GRPO destroying SFT calibration,
   re-run with lower blue_lora.learning_rate (1e-4 → 5e-5).
