# Addendum — vocabulary-constraint test rules out label-mapping hypothesis

**Date**: 2026-05-25
**Trigger**: user pushback on the Q4 v24b "structural ceiling" conclusion. The original conclusion was load-bearing on the "per-type F1 = 0 across 7 Misviz target types" finding. An audit of Blue's predictions vs ground truth found Blue's output vocabulary was restricted to 6 labels while Misviz GT uses 10 — the user asked to rule out whether the F1=0 is a vocabulary mismatch (Blue detects but mislabels) vs a true representation failure.

## What I did

1. Added an explicit vocabulary constraint to `REASONING_PROMPT` in `src/agents/blue_agent/reasoner.py`: a list of all 28 `MisleaderType` enum values with concrete examples (`Uneven histogram bins → binning_manipulation`, etc.), and an instruction "DO NOT invent labels outside this list. If no label fits cleanly, use the closest from the list above."

2. Re-evaluated v24b on the same 2343 Misviz-synth samples with the modified prompt (no adapter retraining, just inference-time prompt change). Output went to `experiments/results/phase_d_vocab/`.

3. Compared per-type F1 + vocabulary usage between the two runs.

## Result — vocabulary constraint had near-zero effect

| Metric | free-form (orig) | vocab-constrained | Δ |
|---|---:|---:|---:|
| best_BalAcc | 0.5578 | 0.5469 | -0.011 (slight regression) |
| best_J | 0.1157 | 0.0939 | -0.022 |
| macro_F1 | 0.0678 | 0.0654 | -0.002 |
| Precision | 0.6780 | 0.6641 | -0.014 |
| Recall | 0.7910 | 0.8145 | +0.024 |
| FP | 561 | 615 | +54 (worse) |
| TP | 1181 | 1216 | +35 |

**Both runs produced exactly 6 distinct types**, with near-identical counts:

| Label | free-form | vocab-constrained |
|---|---:|---:|
| truncated_axis | 925 | 924 |
| color_manipulation | 845 | 885 |
| inverted_axis | 194 | 178 |
| legend_manipulation | 84 | 89 |
| 3d_distortion | 44 | 32 |
| aspect_ratio_distortion | 1 | 1 |

**Zero of the 14 newly-allowed vocabulary terms were used**: `binning_manipulation`, `misrepresentation`, `inconsistent_intervals`, `chart_type_mismatch`, `non_linear_scale`, `dual_axis_manipulation`, `aggregation_deception`, `cherry_picking`, `outlier_hiding`, `baseline_manipulation`, `context_omission`, `framing_bias`, `missing_axis_labels`, `concealed_uncertainty` — all 0/2343 each.

**Even Blue's free-text `explanation` field rarely mentions the corresponding concepts**: across the 2343 samples, keyword counts in explanations are: `"bin"` = 1, `"discretiz"` = 0, `"aggregat"` = 1, `"chart type"` = 3, `"dual axis"` = 0, `"non-linear"` = 0, `"inconsist"` = 3, `"misrepresent"` = 17. None exceed 1% of samples.

## Per-type F1 — unchanged on all 7 target types

| Misviz type | GT count | free-form F1 | vocab F1 |
|---|---:|---:|---:|
| inconsistent_intervals | 399 | 0.0000 | 0.0000 |
| aggregation_deception | 194 | 0.0000 | 0.0000 |
| binning_manipulation | 148 | 0.0000 | 0.0000 |
| misrepresentation | 140 | 0.0000 | 0.0000 |
| chart_type_mismatch | 93 | 0.0000 | 0.0000 |
| non_linear_scale | 92 | 0.0000 | 0.0000 |
| dual_axis_manipulation | 64 | 0.0000 | 0.0000 |
| inverted_axis | 286 | 0.1196 | 0.1397 |
| 3d_distortion | 57 | 0.5053 | 0.4651 |
| truncated_axis | 20 | 0.0532 | 0.0494 |

## Interpretation — the LoRA policy ignores prompt vocabulary

This is the cleanest possible test of the label-mapping hypothesis, and it **falsifies** that hypothesis. Blue's 6-label output vocabulary is a property of the trained LoRA adapter, not of the system prompt. Even with:
- an explicit list of all 28 `MisleaderType` values in the prompt,
- concrete examples mapping common chart issues to the correct label,
- a direct instruction "DO NOT invent labels outside this list",
- ~2000 char of prompt-level guidance,

Blue produced the same 6 catch-all labels and the same per-type F1 = 0 on the same 7 target Misviz types.

This refines (rather than overturns) the Q4 v24b conclusion:

- The original phrasing "Blue VL-7B cannot discriminate these types" was correct at the **functional** level: Blue's output behaviour cannot distinguish them, even when given a vocabulary that names them.
- The **mechanism** is now better understood: the issue is not visual-representation capacity per se, but **policy collapse on type-label emission**. Blue's RL training (under our pipeline, where Red's misleader-type distribution heavily favoured truncated_axis / color_manipulation / inverted_axis / 3d_distortion / legend_manipulation) has hard-baked a 6-label policy that overrides prompt-level vocabulary instructions.
- This is similar to the v22 "binary policy collapse" finding but at the **multi-class** level.

## Implications for the optimization goal

The structural-ceiling thesis stands. The per-type F1 = 0 is a real ceiling, not a label-translation artefact. The thesis now needs to distinguish:

1. **Binary task ceiling** (v22 finding): over-flagger attractor pegs BalAcc at ~0.56. Caused by reward + GRPO advantage dynamics. **Not** broken by Q1, W2, Q3, Q4.
2. **Multi-class type-emission collapse** (this finding): Blue uses 6 catch-all labels regardless of prompt. Caused by Red's heavily-skewed type distribution during training. **Not** broken by prompt-level vocabulary expansion.

Both are policy-collapse phenomena that arise from the dual-GRPO training, and both are robust against inference-time interventions.

## Cheap paths still worth trying (none in scope for thesis)

1. **Re-train Blue with balanced misleader-type label distribution** — would require sampling Red's training prompts to span all 28 types, not just the freeform default. Cost: substantial pipeline work.
2. **Replace Blue with a multi-label classifier head** (instead of free-form LLM) — could enforce balanced output. Cost: architectural change.
3. **Cascade**: use current Blue for binary detection (good enough at 0.55+) + a separate type classifier (e.g. CLIP-zero-shot) for label assignment. Cost: integration work.

None of these are needed to defend the current thesis claims, which are now cleaner:

- The 0.56 binary Misviz BalAcc is the over-flagger attractor ceiling at VL-7B.
- The 6-label multi-class collapse is a separate policy-collapse phenomenon, robust to prompt-level intervention.
- Both phenomena are demonstrated by 12 independent ablation runs (v17 → v24b across 9 distinct configurations).

## Files

- `experiments/results/phase_d_vocab/exp18_external_eval_misviz_blue-v24b_full_20260525_201126.json`
- `experiments/results/phase_d_vocab/run_blue-v24b_misviz_vocab.log`
- `experiments/results/phase_d_vocab/analysis/misviz_roc_summary.json`
- `experiments/results/phase_d_vocab/analysis/misviz_multilabel_summary.json`
- Modified prompt: `src/agents/blue_agent/reasoner.py:REASONING_PROMPT` (reverted to original after the experiment; vocab-constrained variant preserved in this memo)
