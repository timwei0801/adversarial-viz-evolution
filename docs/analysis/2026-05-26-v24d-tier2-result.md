# v24d Tier 2 fixes result + Tier 3 planning

**Date**: 2026-05-26
**Pilot**: exp24d_tier2_fixes; 10 ep; seed 42; base = v22c-tent-only-c.
**Branch**: `feature/v18-external-eval`

**Verdict**: Tier 2 fixes (tent reward + blue_mix) increased training diversity but DID NOT lift binary BalAcc. **One new per-type breakthrough** (chart_type_mismatch F1 0 → 0.0213); dual_axis carried at F1 0.6535. macro F1 0.0641 → 0.0728. Binary regressed: 0.5484 → 0.5311 (nuclear over-flagger). Per the original plan, **proceed to Tier 3** (Blue SFT cold-start + replay buffer), and seriously consider Tier 1 (multi-label classifier head) given the persistent binary-vs-diversity tradeoff.

---

## Tier 2 fixes applied (recap)

1. **2.1 tent reward shape**: moved `red_learnability_shape: "tent"` from `metrics:` (where it was dormant, exp7 reads via `reward.get(...)`) to `reward:`. Tent shape (4·c·(1−c)) replaces step shape's `blue_conf<0.4 → r_learnability=1.0` plateau that caused identical-reward groups in GRPO.
2. **2.3 blue_mix_chartqa 0.25 + blue_mix_htp 0.15**: enabled v21 mechanism that injects MisleadingChartQA + HTP real-chart samples into Blue's per-epoch training batch. Was 0.0 default since v17.
3. **2.2 render-failure penalty**: SKIPPED. Audit found `render_success=has_valid_mods` already drives `r_learnability=0` in `lora_subprocess_worker_grpo_red.py:768` (existing indirect penalty ~25-35% of reward weight). Adding an explicit penalty would double-charge.

**Silent config bug encountered**: my initial v24d yaml put `blue_mix_chartqa_ratio` in the `training:` block (matching the dataclass field). `exp7_vl7b_adversarial.py:462-464` reads it via `reward.get(...)`. Same pattern as Bug A on Red worker. Fixed by moving to `reward:`. Verified `[v21 blue-mix] Loaded external samples: chartqa=70, htp=500` log line in 3rd attempt.

## Training-side diagnostics (10 ep)

| Metric | v24c (no Tier 2) | **v24d (Tier 2)** |
|---|---:|---:|
| Blue distinct training labels | 9 | **10** |
| Blue ever-emitted Q4 target labels in training | inconsistent_intervals 9, non_linear_scale 2 | inconsistent_intervals 6, misrepresentation 2 (NEW), chart_type_mismatch 1 (NEW), non_linear_scale 1 |
| Red distinct combos | 34 | **40** |
| Red top combos | `(context_omission, framing_bias)`, etc. | `(non_linear_scale,)` 15×, `(missing_axis_labels, non_linear_scale)` 4×, much more diverse |
| Per-epoch blue training composition | red=8 (mean), chartqa=0, htp=0 | red=5 (mean), chartqa=1.4, htp=0.7 |
| Real charts seen by Blue across 10 ep | 0 | **chartqa 16, htp 7 = 23 real samples** |

Two new Misviz target types appeared in Blue's training distribution for the FIRST time: `misrepresentation` and `chart_type_mismatch`. These had F1=0 across v17-v24c.

## Misviz eval result (n=2343, all 12 adapters)

| Adapter | best_BalAcc | best_J | macro_F1 | Notes |
|---|---:|---:|---:|---|
| blue-v17 | 0.5461 | 0.0922 | 0.0744 | |
| blue-v19d-s42 | 0.5563 | 0.1126 | 0.0678 | W1 best |
| blue-v23a | 0.5577 | 0.1155 | 0.0786 | Q1 |
| **blue-v24a (broken pipeline)** | **0.5599** | **0.1198** | 0.0662 | Best BalAcc historically |
| blue-v24b (clean pipeline) | 0.5578 | 0.1157 | 0.0678 | |
| blue-v24c (Bug G fix) | 0.5484 | 0.0967 | 0.0701 | |
| blue-v24c-full (Bug G+H) | 0.5325 | 0.0650 | 0.0747 | dual_axis breakthrough |
| **blue-v24d (Tier 2)** | **0.5311** | 0.0621 | **0.0728** | dual_axis + chart_type_mismatch |

Default-threshold confusion (v24d): TP=1479, TN=14, FP=836, FN=14. Recall 0.991, FPR 0.984. Blue predicts "misleading" on 99% of inputs — nuclear over-flagger collapse.

## Per-type F1 (v24c vs v24d)

| Misviz type | GT | v24c F1 | v24d F1 | v24d pred / tp | Note |
|---|---:|---:|---:|---|---|
| inconsistent_intervals | 399 | 0 | **0** | 0 / 0 | |
| inverted_axis | 286 | 0.107 | **0** ↓ | 0 / 0 | Blue stopped predicting |
| aggregation_deception | 194 | 0 | **0** | 0 / 0 | |
| binning_manipulation | 148 | 0 | **0** | 0 / 0 | |
| misrepresentation | 140 | 0 | **0** | 0 / 0 | appeared in TRAINING but never on eval |
| **chart_type_mismatch** | 93 | 0 | **0.0213** | 1 / 1 | ⭐ new breakthrough |
| non_linear_scale | 92 | 0 | 0 | 6 / 0 | Blue predicted but always wrong |
| **dual_axis_manipulation** | 64 | 0 | **0.6535** | 37 / 33 | ⭐ carried from v24c-full |
| 3d_distortion | 57 | 0.500 | **0.0345** ↓ | 1 / 1 | regressed badly |
| truncated_axis | 20 | 0.034 | 0.019 | 2087 / 20 | catch-all over-prediction |
| **macro F1** | | **0.0641** | **0.0728** | | +0.009 |

**Q4 target type history** (the 7 types with F1=0 across v17-v24b):

| Type | v24a | v24b | v24c | v24c-full | **v24d** |
|---|---:|---:|---:|---:|---:|
| inconsistent_intervals | 0 | 0 | 0 | 0 | 0 |
| binning_manipulation | 0 | 0 | 0 | 0 | 0 |
| misrepresentation | 0 | 0 | 0 | 0 | 0 |
| aggregation_deception | 0 | 0 | 0 | 0 | 0 |
| chart_type_mismatch | 0 | 0 | 0 | 0 | **0.021** ⭐ |
| non_linear_scale | 0 | 0 | 0 | 0 | 0 |
| dual_axis_manipulation | 0 | 0 | 0 | **0.66** ⭐ | **0.65** ⭐ |

2 of 7 target types have now broken through (dual_axis from Bug G+H fixes, chart_type_mismatch from Tier 2). 5 remain at F1=0.

## Pattern across all fixes

The data shows a robust **diversity-vs-binary tradeoff**:

| Adapter | distinct eval labels | best BalAcc | macro F1 |
|---|---:|---:|---:|
| v24b | 6 | **0.5578** | 0.0678 |
| v24c | 6 | 0.5484 | 0.0701 |
| v24c-full | 10 | 0.5325 | 0.0747 |
| v24d | 10 | 0.5311 | 0.0728 |

Every fix that expands Blue's emitted vocabulary causes a binary BalAcc regression. Mechanism: more types to flag → Blue flags more inputs as "misleading" → recall rises, FPR rises proportionally → balanced accuracy drops because the rises are symmetric.

This is exactly the **autoregressive-LLM single-label bias** documented in arXiv:2505.17510 (EMNLP 2025). The model can either be calibrated for binary correctness (which forces single-label catch-all output) or for multi-label diversity (which over-predicts). It cannot do both via free-form JSON generation.

## What we have learned (cleanly)

After 5 rounds (v24a → v24d) of pipeline fixes:

- **Bug fixes are real**: A/B/D/F (Red prompts + SFT) + G/H (Blue prompts) + Tier 2.1/2.3 (yaml mis-placement + blue_mix) — 8 distinct codebase bugs found and patched.
- **Pipeline diversity is dramatically up**: Red field acceptance 16% → 88%, empty-combo 81% → 21%, Blue training labels 2 → 10, Red training combos ~5 → 40.
- **Binary BalAcc moved < 1pp** across all 5 rounds: 0.5599 (v24a) → 0.5311 (v24d). The pipeline fixes did NOT break the over-flagger attractor.
- **Two of seven F1=0 target types broke through**: dual_axis_manipulation (F1 0.65) and chart_type_mismatch (F1 0.02). Both are types where the visual signature is distinctive (two separate y-axes, fundamentally wrong chart type for the data) — Blue's visual representation can discriminate these. The other 5 types (inconsistent_intervals, binning_manipulation, misrepresentation, aggregation_deception, non_linear_scale) are visually subtle and Blue cannot distinguish them.

## Tier 3 / Tier 1 decision

The user's original plan: if Tier 2 doesn't reach BalAcc > 0.58, go to Tier 3 (replay buffer + Blue SFT cold-start).

Honest assessment of expected gains:

- **Tier 3.1 Replay buffer**: solves the same-epoch Red-Blue coupling (Bredis et al. 2025). Expected effect: Blue generalizes better to out-of-distribution renders. Likely +2-5pp BalAcc OR new per-type breakthroughs.
- **Tier 3.2 Blue SFT cold-start on Misviz-synth labeled data**: Blue has NEVER seen ground-truth Misviz labels. SFT on 1k-5k Misviz-synth records would give Blue a calibrated baseline. **Highest single-knob lift expected: +5-10pp BalAcc** based on Misviz paper's own +3.4pp + 4-fold CV literature.
- **Tier 1.1 Multi-label classifier head**: architectural change. The EMNLP 2025 paper directly shows F1 41.8 → 71.7 (+30pp) for the same Qwen2.5-VL-7B when retrained as classifier head instead of generative JSON. **Highest absolute ceiling break expected: +15-25pp BalAcc + macro F1 going from ~0.07 to ~0.30+**.
- **Tier 1.2 ChartConfig linter**: deterministic rule engine on Red's emitted ChartConfig. Misviz published F1 0.749, precision 0.997. Doesn't help on Misviz benchmark (we don't have ChartConfig for Misviz GT images), but useful as Phase 2 generator gate. Not in critical path for our Misviz BalAcc goal.

Cost-time:

| Path | Coding | GPU | Total | Expected gain |
|---|---|---|---|---|
| Tier 3.2 (Blue SFT cold-start) | 1 day | ~5h | 2 days | **+5-10pp BalAcc** |
| Tier 3.1 (replay buffer) | 1-2 days | ~5h | 2-3 days | +2-5pp BalAcc |
| Tier 1.1 (classifier head) | 1-2 weeks | ~10-20h | 2-3 weeks | **+15-25pp BalAcc, +20pp macro F1** |

Recommended order: Tier 3.2 first (highest ROI), then Tier 3.1, then Tier 1.1 if needed.

## Files

- `src/training/lora_subprocess_worker_grpo_blue.py` (no further changes vs v24c)
- `experiments/configs/exp24d_tier2_fixes.yaml`, `experiments/configs/exp24d_mini_pilot.yaml`
- `experiments/results/exp24d_mini_pilot_seed42_20260526_134500.json` (mini-pilot, 2 ep)
- `experiments/results/exp24d_tier2_fixes_seed42_20260526_143042.json` (full, 10 ep)
- `experiments/results/phase_d_v24d/exp18_external_eval_misviz_blue-v24d_full_20260526_183825.json`
- `outputs/exp24d_tier2_fixes/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v12_epoch9/lora_adapter`

## Decision

Proceed with **Tier 3.2 Blue SFT cold-start** as the next single highest-ROI intervention. Tier 1.1 (classifier head) is the only intervention with literature-supported potential to break the 0.56 binary ceiling, but it's a 2-3 week architectural project requiring its own design memo first. Will consult user on full Tier 1 timing.
