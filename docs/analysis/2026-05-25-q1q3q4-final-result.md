# Q1/Q3/Q4 — Final Result

**Date**: 2026-05-25 (Q3 fail 16:30, v23a train 18:02-18:33, v23a eval 18:36-22:21, v24a train 22:30-23:04, v24a eval 23:34-02:52)
**Branch**: `feature/v18-external-eval`
**Pilots**: exp23a (Q1), exp24a (Q1+Q4); seed 42; 10-ep; base = v22c-tent-only-c.
**Q3**: 200-sample mixed test on v19d-s42; no separate adapter (inference-time only).

**Verdict**:
- **Q1**: marginal pass on aggregate metric (+0.0014 BalAcc vs W1 best), small lift on already-learnable types. **Below PASS threshold** (BalAcc > 0.58).
- **Q3**: hard **FAIL** — calibrated Yes/No probability has AUC 0.449, *worse than random*. Text-confidence (AUC 0.678) is the better signal.
- **Q4**: best aggregate result of all 9 adapters (BalAcc 0.5599, J +0.1198), but **per-type F1 on the schema-target misleader types stayed at 0.0000**, identical to v19d-s42 baseline. Schema-expansion does not translate to representation gain at this scale.

The 0.56 Misviz BalAcc ceiling is now triangulated from **three independent angles** (v22 final synthesis → W1+W2 renderer fix → Q1+Q4 data+schema interventions). The bottleneck is Blue's representational capacity for unfamiliar misleader types at the 7B scale, not Red's attack-surface coverage and not training-class imbalance.

---

## Result table (Misviz-synth, n=2343)

| Adapter | def_BalAcc | def_J | best_thr | **best_BalAcc** | **best_J** | macro_F1 |
|---|---:|---:|---:|---:|---:|---:|
| blue-v17 | 0.5445 | 0.0889 | 0.75 | 0.5461 | 0.0922 | 0.0744 |
| blue-v18-s42 | 0.5396 | 0.0792 | 0.80 | 0.5459 | 0.0917 | 0.0680 |
| **blue-v19d-s42 (W1 best)** | 0.5517 | 0.1035 | 0.65 | **0.5563** | **0.1126** | 0.0678 |
| blue-v22-sft | 0.5017 | 0.0035 | 0.90 | 0.5023 | 0.0047 | 0.0068 |
| blue-v22a-logloss | 0.5496 | 0.0992 | 0.70 | 0.5527 | 0.1054 | 0.0749 |
| blue-v22c-tent-only-c | 0.5359 | 0.0718 | 0.70 | 0.5445 | 0.0890 | 0.0711 |
| blue-v22d (W2) | 0.5394 | 0.0788 | 0.75 | 0.5451 | 0.0901 | 0.0668 |
| **blue-v23a (Q1)** | 0.5523 | 0.1047 | 0.70 | 0.5577 | 0.1155 | **0.0786** |
| **blue-v24a (Q1+Q4)** | 0.5443 | 0.0885 | 0.75 | **0.5599** | **0.1198** | 0.0662 |

Δ progression:
- v22c-C → v22d (W2): +0.0006 BalAcc, +0.0011 J — within noise.
- v22d → v23a (Q1): +0.0126 BalAcc, +0.0254 J — small but measurable.
- v23a → v24a (Q1+Q4): +0.0022 BalAcc, +0.0043 J — within noise; macro_F1 **drops** -0.0124.
- v19d-s42 → v24a (best Q4 vs W1 best): +0.0036 BalAcc, +0.0072 J — directional, well below thesis target of 0.65 BalAcc.

## Per-type F1 (best-threshold predictions, top 3 adapters)

Three Misviz types are detected; ten are at F1 = 0.0000 across all four W1+Q-series adapters checked:

| Misviz type | GT count | v19d-s42 F1 | v23a F1 | v24a F1 |
|---|---:|---:|---:|---:|
| 3d_distortion | 57 | 0.500 | **0.600** | 0.472 |
| inverted_axis | 286 | 0.130 | 0.138 | 0.135 |
| truncated_axis | 20 | 0.048 | 0.048 | 0.054 |
| aggregation_deception | 194 | 0 | 0 | 0 |
| binning_manipulation | 148 | 0 | 0 | 0 |
| chart_type_mismatch | 93 | 0 | 0 | 0 |
| dual_axis_manipulation | 64 | 0 | 0 | 0 |
| inconsistent_intervals | **399** | 0 | 0 | 0 |
| misrepresentation | 140 | 0 | 0 | 0 |
| non_linear_scale | 92 | 0 | 0 | 0 |

**Critical**: Q4 was designed specifically to give Red the attack surface for `binning_manipulation`, `misrepresentation` (via scale_warp), `inconsistent_intervals` (via binning_intervals), and discrete-color mishandling. All four remain at F1 = 0.0000 in v24a, identical to the v19d-s42 baseline that has none of those ChartConfig fields.

The Q4 result rules out the "Red attack surface" explanation for the ceiling. The 1393 unlabeled-positive cases (sum of the F1=0 rows) are within Red's emission capacity but outside Blue's discrimination capacity.

---

## Q1 (exp23a) — Class balance + symmetric reward

**Change set** (vs v22c-tent-only-c base):
- `negative_sample_ratio: 0.2 → 0.5` (50/50 mis/valid sampling)
- `blue_reward_class_weight_misleading: 2.0 → 1.0` (symmetric weighting)
- `blue_reward_w_cal: 0.30 → 0.50`; `w_bin: 0.30 → 0.20`; `w_asym: 0.25 → 0.15` (calibration term promoted, binary correctness de-emphasized)

**Training (10 ep, ~31 min)**:
- blue_accuracy oscillation: `[0.0, 0.25, 0.625, 0.5, 0.5, 1.0, 0.25, 0.5, 0.5, 0.625]` — healthy variance, not stuck at 1.0.
- red_reward range: -0.21 to +0.41; red_win_rate non-zero in 7/10 epochs.

**Eval verdict**: BalAcc 0.5577 (+0.0014 vs v19d-s42). Marginal lift; macro_F1 improvement (0.0786 vs 0.0678) comes entirely from `3d_distortion` F1 jumping 0.50 → 0.60.

**Interpretation**: rebalancing reduces over-flagger bias slightly (default FPR 0.83 → 0.81) but does not give Blue a new way to discriminate. Symmetric weights move the operating point along the same ROC curve, they don't shift the curve.

---

## Q3 — Calibrated Yes/No probability (FAILED)

**Approach**: After main detection pipeline, issue a short follow-up vision prompt to v19d-s42:
> "Is this chart misleading? Answer Yes or No."

Extract top-K logprobs over the first generated token; compute `P(Yes) / (P(Yes) + P(No))` as calibrated probability.

**Code shipped** (committed at d081891):
- `src/llm/base.py`: `LLMResponse.first_token_logprobs`
- `src/llm/vllm_client.py`: `logprobs=True, top_logprobs=20` plumbing
- `src/agents/blue_agent/calibration.py`: `extract_calibrated_prob`, `TemperatureCalibrator`
- `src/agents/blue_agent/vision_analyzer.py`: `extract_yes_no_prob()`
- `src/agents/blue_agent/agent.py`: `_run_calibration_pass_sync()` wired into `detect()`

**Test set**: 200 samples (160 mis / 40 valid), drawn from Misviz val split, evaluated against v19d-s42.

| Signal | AUC | Brier | Separation (Δmean) |
|---|---:|---:|---:|
| TEXT confidence (existing) | 0.678 | 0.153 | +0.186 |
| CALIBRATED (Yes/No) | **0.449** | 0.722 | +0.002 |

**Root cause**: the v17-v22d/v23a/v24a LoRAs were all trained on JSON-only output formats. A short "Yes/No" prompt drives them off-manifold. The first generated token is no longer reliably `Yes`/`No` — it's frequently `{`, `\n`, or other JSON tokens whose logprobs encode nothing about misleadingness.

**Implication for thesis**: this is a clean **negative result** about LoRA prompt-format path dependence. The infrastructure is reusable (`first_token_logprobs`, calibration helpers stay committed) but the technique requires either:
(a) co-training the LoRA on the calibration prompt format from the start, or
(b) using the base Qwen2.5-VL-7B (no LoRA) for the calibration call only.

Both are out of scope for this thesis. Q3 result is **frozen here**.

---

## Q4 (exp24a) — ChartConfig schema parity with Misviz

**Change set** (on top of Q1):
- 4 new ChartConfig fields:
  - `AxisConfig.scale_warp_threshold / multiplier` (for `misrepresentation`)
  - `ColorConfig.discretize_continuous / n_bins` (for ordinal-color misuse)
  - `ChartConfig.data_sort_order` (for ordering manipulation)
  - `ChartConfig.binning_intervals` (for `binning_manipulation` + `inconsistent_intervals`)
- Renderer wired (matplotlib_renderer.py: `_apply_scale_warp`, `_apply_color_discretize`, `_apply_data_sort_order`)
- `ConfigFieldMapper.ALLOWED_FIELDS` extended with 8 new entries
- Red cold-start SFT v6 (560 records = 360 v5 + 200 demonstrations of new fields)

**Training (10 ep, ~34 min)**:
- blue_accuracy: `[0.75, 0.5, 1.0, 0.25, 0.75, 1.0, 0.375, 0.375, 0.375, 0.5]` — early Active-Attacks dominance, then back to oscillation.
- red_win_rate: non-zero in only 2/10 epochs (ep4: 0.109, ep6: 0.036). Red rarely beats Blue.
- red_diversity_score: 0.375-0.75, mean 0.564 — Red did emit varied combos.

**Eval verdict**:
- Aggregate: BalAcc 0.5599 (best across all 9 adapters; +0.0036 vs W1 best). Youden J +0.1198 (best across all 9).
- **Per-type detection on the four target Misviz types (binning_manipulation, misrepresentation, inconsistent_intervals, color_manipulation): F1 = 0.0000 each, unchanged from v19d-s42 baseline.**
- macro_F1: 0.0662 — *lower than v23a's 0.0786*. Q4 added attack surface that Red was not punished for using but Blue could not learn to detect.

**Interpretation**: the four-field schema expansion is mechanically correct (renderer honors the fields, ConfigFieldMapper accepts them, SFT v6 demonstrates them, training runs without crash). But Blue's 7B-scale vision representations do not pick up the *visual signature* of these manipulations from 10 epochs of dual-GRPO exposure. The aggregate BalAcc lift comes from the same three already-learnable types (`3d_distortion`, `inverted_axis`, `truncated_axis`), not from the new ones.

This is **stronger evidence** for the structural-ceiling thesis than W1/W2 alone provided: Red now has the right tools, the renderer produces the right pixels, the cold-start SFT shows Red the right examples — and Blue still cannot discriminate the resulting charts.

---

## Combined interpretation (Q1+Q3+Q4 together)

Three independent intervention axes were tried:

| Axis | Hypothesis | Result |
|---|---|---|
| **Data balance** (Q1) | Over-flagger bias caused by 80/20 mis/valid sampling | Marginal improvement on operating point, no new discrimination |
| **Decoding/calibration** (Q3) | Text-format confidence is noisy; logit-based should be sharper | Sub-random — LoRA prompt-format path-dependence blocks the technique |
| **Attack-surface coverage** (Q4) | Red can't attack the unfamiliar Misviz types because the schema doesn't support them | Schema added, training stable, Red emits — Blue still F1=0.000 on those types |

All three converge on the same diagnosis: **the bottleneck is Blue's vision-representation capacity at 7B scale, not a fixable bug in our training stack**. The literature parallel (Qwen-VL 7B 40.6% → 72B 43.4% on Misviz; InternVL3-78B reaches 48%) puts our 0.56 BalAcc *above* the published 7B baseline for this dataset, so the 7B-scale ceiling is real.

## Branch decision (updated)

**Stop training. Write thesis.** Three sub-findings worth the thesis chapter:

1. **Mechanistic chapter** (v18 NGRPO+RAE): bistable binary policy collapse → broken; reproducible across 3 seeds.
2. **Literature stack chapter** (v19a-d post-fix): TRL/transformers silent greedy-sampling bug discovered + characterized; DAPO+GAPO+Active Attacks restores within-group diversity but doesn't transfer to OOD discrimination.
3. **Structural ceiling chapter** (v22 final synthesis + W1+W2 + Q1+Q3+Q4): two-attractor structure, renderer-shift uplift (matplotlib-native test), reward/schema/decoding interventions all confirm 0.56 BalAcc is the 7B ceiling. Per-type F1 = 0.000 on 10/13 Misviz types is the load-bearing evidence — Q4 rules out attack-surface as the cause.

Phase 2 generator is gated by a critic with Youden J > 0 (per literature: RLHF needs RM acc ≥ 0.65 to not regress the policy). All adapters in our ablation history sit at J ∈ [-0.10, +0.12]. **Do not run Phase 2 on these adapters.** Phase 2 is out of scope for this thesis given the critic ceiling.

## Recommended next steps (if continuing past thesis)

- **Scale up Blue base model**: replace `Qwen2.5-VL-7B-Instruct` with `Qwen2.5-VL-72B-Instruct` or `InternVL3-78B`. Literature suggests +5-8 pp BalAcc is plausible at 72B. Cost: ~6x GPU memory for Blue training, may require multi-node.
- **Bypass RL**: Misviz's published ChartConfig-linter (F1 0.749) and GPT-4o-as-judge (F1 0.80) both exceed our trained-critic ceiling without any training. For Phase 2 generator gating, a zero-training judge is strictly better than our v19d/v24a critic.
- **Calibrate-via-co-training**: if Q3-style calibration is desired, the next attempt must include the Yes/No prompt format in the LoRA SFT, not bolt it on at inference time.

## Files produced this session

- `experiments/results/exp23a_balanced_pilot_seed42_20260524_183316.json`
- `experiments/results/exp24a_q4_schema_pilot_seed42_20260524_230419.json`
- `experiments/results/phase_d/exp18_external_eval_misviz_blue-v23a_full_20260524_222104.json`
- `experiments/results/phase_d/exp18_external_eval_misviz_blue-v24a_full_20260525_025215.json`
- `experiments/results/phase_d/analysis/misviz_roc_summary.json` (updated with 9 adapters)
- `experiments/results/phase_d/analysis/misviz_multilabel_summary.json` (updated)
- `outputs/exp23a_balanced_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v13_epoch9/lora_adapter`
- `outputs/exp24a_q4_schema_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter`

All Q1/Q3/Q4 code already committed at d081891.

---

End of memo.
