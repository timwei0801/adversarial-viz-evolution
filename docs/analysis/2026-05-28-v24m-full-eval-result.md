# v24m full eval — under-flagger collapse, fused result below v24f/v24l

**Date**: 2026-05-28
**Result file**: `experiments/results/phase_d_v24m/exp18_external_eval_misviz_blue-v24m-final_full_20260528_152332.json`
**Adapter**: epoch 18 of v24m (epoch 19's Blue GRPO crashed via NVML, no adapter saved)

---

## Headline

**v24m is a clean negative result on every metric.**

| Metric | v24f | v24l-final | v24m-final |
|---|---:|---:|---:|
| Binary BalAcc | 0.5731 | 0.5110 | **0.5000** |
| Binary recall | 0.437 | 0.064 | **0.000** |
| Binary FPR | 0.291 | 0.042 | **0.000** |
| Binary TP / FP / TN / FN | 652/247/603/841 | 96/36/814/1397 | **0/0/850/1493** |
| Calib-rescore | 0.5994 | 0.5999 | 0.5756 |
| Calib + Linter (best) | **0.6668** | **0.6661** | 0.6481 |

v24m predicts `is_misleading=False` on **100% of 2343 samples**. Pure
under-flagger collapse. The 20-epoch pure-GRPO extension of v24l made Blue
*even more* conservative than v24l's near-collapsed 6% recall — recall
dropped to literally zero.

---

## Mechanism

v24m extends v24l (pure GRPO, Active Attacks disabled, v24f cold-start) from
10 → 20 epochs. The hypothesis was "more training should let Blue recover
some recall while keeping precision high."

What actually happened:
- v24l ep4: 0.000 recall (under-flagger)
- v24l ep8: 0.056 recall (slight reversal)
- v24l ep10 (final): 0.064 recall (full eval)
- **v24m ep18 (final): 0.000 recall** — back to nuclear under-flagger

The Blue GRPO loop, deprived of the Active Attacks SFT signal, gradually
walks Blue to the "say no" attractor. There's no force pushing recall up:
- Blue's reward function rewards correct calls
- 64% of training samples are positive (`misleading=True`)
- But Blue has been LoRA-tuned by SFT to produce mostly-conservative outputs
- Each GRPO step reinforces caution; with no active mining to balance, it
  drifts further
- The 11.0% NVML crash rate at training time (4/20 epochs crashed in v24m)
  also caused Blue updates to be skipped, but the trajectory was decidedly
  downward.

Calib AUC: 0.5756 fused score implies calib AUC ≈ 0.56-0.58 (drop from v24l
0.625, v24f 0.593). The model's actual probability output collapsed alongside
its binary decision — Blue is now confident in saying "no, not misleading."

---

## Fused-score implication

Even with the linter's ~+10pp boost via OR-ensemble, v24m's fused score is
**0.6481 — below v24f 0.6668 and v24l 0.6661**.

The full linter's contribution is the same (0.6353) for every adapter because
the linter is deterministic. Blue's contribution is purely additive in the
OR-ensemble; for v24m, Blue adds **zero** because Blue never predicts True.

`Calib + Linter` mode lifts above OR-ensemble because the calib threshold
sweep finds positives that the binary predictor missed. But v24m's calib
distribution is too narrow to add much beyond what the linter alone provides.

---

## Definitive conclusion

**Pure GRPO with v24f cold-start at VL-7B + LoRA scale**, without Active
Attacks, **converges to under-flagger** between 10 and 20 epochs. Active
Attacks SFT was protective (kept Blue diverse), but at the cost of
over-flagging (per v24g/i/j/k results from earlier).

The training-side ceiling — *what RL can produce as binary output* — is
between 0.50 and 0.57 BalAcc across the v17-v24m range. Going beyond
requires a fundamentally different signal source: classifier head, multi-
completion vote, or base-model calibration query.

The fused ceiling (0.66+ BalAcc) is reached via post-hoc linter fusion
regardless of the adapter. **For the thesis, v24f remains the best base
adapter under fusion** (0.6668 vs v24l 0.6661 vs v24m 0.6481).

---

## Decision

**Stop the v24-series.** Further RL training won't lift the fused score.
v24m closes the "20-ep pure GRPO" hypothesis as failed.

Next steps (in priority order):
1. **Stop and write thesis** — synthesis memo is ready; project goal met
2. **OR pursue Rank-2 base-model calibration** (~3h GPU) — could lift
   ceiling to ~0.70 if AUC pilot is positive
3. **OR pursue multi-completion vote** (~2h GPU) — audit Rank-5

The user's directive: "keep pushing" suggests option 2 is the next move
before writing. Code change is already drafted (`vision_analyzer.extract_yes_no_prob`
accepts `model_override` param, committed in 9ab34e2). Pilot script at
`experiments/compare_lora_vs_base_calib.py` is ready to run.

---

## Caveat for thesis

If reporting v24m at all, frame it as:
> "v24m, a 20-epoch extension of v24l with Active Attacks disabled, regressed
> to a pure under-flagger (TPR=0, FPR=0). This confirms that pure-GRPO Blue
> training without diversity injection converges to an over-cautious operating
> point at our scale (VL-7B + LoRA + cold-start). Under fused scoring with
> the rule-based linter, v24m reaches BalAcc 0.6481 — below v24f's 0.6668."

DO NOT cite v24m as "the latest adapter" — it's regressive.
