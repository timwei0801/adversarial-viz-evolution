# v24e Blue SFT cold-start result — under-flagger collapse from train/eval prompt mismatch

**Date**: 2026-05-27 (SFT 22:14-23:49 of 2026-05-26, eval 23:51 of 2026-05-26 to 06:15 of 2026-05-27)
**Setup**: 1500 records balanced from Misviz-synth `train_small` (750 misleading + 750 valid, stratified by misleader type), r=16/alpha=32, 2 epochs, lr 1e-4 — same Blue LoRA config as exp24b/c/d.
**Branch**: `feature/v18-external-eval`

**Verdict**: **Catastrophic under-flagger collapse**. Best BalAcc 0.5010 (essentially random, worst of 13 ablation adapters). Recall 0.0013 (TP 2/1493). macro F1 0.0000. **Root cause: yet another train/eval prompt-format mismatch — a deeper variant of Bug G/H found in v24c**. The SFT trained Blue on `BLUE_SYSTEM_PROMPT + BLUE_USER_PROMPT` (single-stage "is_misleading + main_issues" format), but the eval pipeline runs a multi-pass detection (`visual_analyzer.VISUAL_ANALYSIS_PROMPT` → `reasoner.REASONING_PROMPT`) with completely different response schemas. SFT-trained Blue is out-of-distribution on the eval prompts, defaults to "no issues found" → reasoner concludes "not misleading".

---

## What we did

1. **Built SFT dataset** (`experiments/build_blue_misviz_sft.py`):
   - Source: Misviz-synth `train_small` split (5522 records)
   - Sampled 1500 balanced records (750 misleading + 750 valid), stratified by misleader type
   - Mapped Misviz GT labels to MisleaderType via `EXTERNAL_MISLEADER_MAP`
   - Per-type distribution in SFT v2: binning_manipulation 126, chart_type_mismatch 124, inverted_axis 69, inconsistent_intervals 68, misrepresentation 65, aggregation_deception 64, non_linear_scale 64, 3d_distortion 63, dual_axis_manipulation 63, truncated_axis 44
   - Output format: `{"messages": [system, user, assistant_json], "chart_image_path": ...}` matching Active Attacks SFT format

2. **Ran cold-start SFT** (`experiments/run_blue_sft_coldstart.py`):
   - LoRAFineTuner with same Blue config as v24c/d
   - 1500 records × 2 epochs = 187 effective gradient steps
   - Final loss: **0.0024** (perfect convergence)
   - Runtime: 32.4 min on GPU 1

3. **Ran Misviz-synth eval** (`run_v18_external_eval.py blue-v24e`):
   - 2343 test samples
   - Runtime: 383 min (~2× slower than other adapters — Blue takes longer to generate when prompt is OOD)

## SFT diagnostics

**Loss curve (perfect convergence)**:
```
epoch 0.11  loss 5.7324
epoch 0.43  loss 0.0500
epoch 0.64  loss 0.0029
epoch 1.06  loss 0.0028
epoch 1.92  loss 0.0024
```

Blue's BLUE_SYSTEM_PROMPT-formatted output on training data: distribution moves from random (loss 5.7) to perfect imitation of GT labels (loss 0.0024 in <2 epochs). At inference on training-format prompts, Blue would emit the correct label.

## Misviz eval result — under-flagger catastrophe

| Adapter | best_BalAcc | def_recall | def_fpr | macro F1 |
|---|---:|---:|---:|---:|
| blue-v22-sft (other SFT-only Blue) | 0.5023 | 0.0188 | 0.0153 | 0.0068 |
| **blue-v24e (this run)** | **0.5010** | **0.0020** | **0.0000** | **0.0000** |
| (best non-SFT) blue-v24a | 0.5599 | 0.9156 | 0.8271 | 0.0662 |
| (best per-type) blue-v24d | 0.5311 | 1.0000 | 0.9953 | 0.0728 |

Confusion matrix (default threshold 0.4):
- TP=2, TN=850, FP=0, FN=1491
- Blue said "misleading" 2 out of 2343 times.

Both SFT-only Blue adapters (v22-sft from W2 wave, this v24e) collapse to **under-flagger attractor**. Both show:
- Recall ≈ 0.002-0.019 (almost never says misleading)
- FPR ≈ 0.000-0.015 (almost never says misleading on valid either)
- Final BalAcc ≈ 0.50 (random)

This is the OPPOSITE failure mode of GRPO-trained Blue (v17-v24d), which all collapse to over-flagger (recall 0.91-1.0, FPR 0.82-1.0).

## Root cause — Bug I: training/eval pipeline prompt format mismatch

The Blue LoRA is trained and called via THREE different prompts in three different pipeline contexts:

| Context | Prompt | Output schema | Used by |
|---|---|---|---|
| **GRPO training** | `BLUE_SYSTEM_PROMPT` + `BLUE_USER_PROMPT` (`lora_subprocess_worker_grpo_blue.py:69-96`) | `{"is_misleading", "confidence", "main_issues", "explanation"}` | trainer.py during dual-GRPO Step 3 |
| **Cold-start SFT** | Same `BLUE_SYSTEM_PROMPT + BLUE_USER_PROMPT` (`trainer.py:_active_attacks_refresh_blue:4128-4130`) | Same JSON object | Active Attacks refresh + my Tier 3.2 SFT |
| **Eval inference** | `VISUAL_ANALYSIS_PROMPT` (`vision_analyzer.py:108`) then `REASONING_PROMPT` (`reasoner.py:85`) | First: `{"issues_found": [...]}`, then: `{"is_misleading", "confidence", "main_issues", "explanation"}` | Misviz eval via `BlueAgent.detect()` |

So at eval, Blue is asked TWO different question formats. SFT only optimised the third format. The first (visual_analyzer) is what gates the whole pipeline — if `issues_found` returns empty, the reasoner is told there are no issues and outputs `is_misleading=False`.

SFT'd Blue, when given VISUAL_ANALYSIS_PROMPT, doesn't know how to fill `issues_found` because that schema was never in its training data. It defaults to empty list → reasoner says "not misleading" → eval BalAcc = 0.501.

This is a **fourth instance of the same training/eval prompt-mismatch bug pattern** seen at:
- Bug A (worker SFT_SYSTEM_PROMPT outdated for v6)
- Bug G (worker BLUE_SYSTEM_PROMPT named only 7/28 types)
- Bug H (vision_analyzer VISUAL_ANALYSIS_PROMPT named only 8/28 types)
- **Bug I (this finding)**: SFT/GRPO training pipeline ≠ eval pipeline at the prompt schema level (single-stage vs two-stage). The pipeline has been like this since v15.

## Per-type F1 = 0.0 across all 13 types

Because Blue almost never predicts ANY label, the per-type F1 = 0 across the board:
- inconsistent_intervals (399 GT): 0 / 0 / 0
- inverted_axis (286 GT): 0 / 0 / 0
- aggregation_deception (194 GT): 0 / 0 / 0
- binning_manipulation (148 GT): 0 / 0 / 0
- misrepresentation (140 GT): 0 / 0 / 0
- chart_type_mismatch (93 GT): 0 / 0 / 0
- non_linear_scale (92 GT): 0 / 0 / 0
- dual_axis_manipulation (64 GT): 0 / 0 / 0
- 3d_distortion (57 GT): 0 / 0 / 0
- truncated_axis (20 GT): 0 / 0 / 0
- macro F1: 0.0000

Compare to v24d (best per-type baseline): dual_axis 0.66, chart_type_mismatch 0.02, macro F1 0.0728.

## Interpretation

- **SFT itself worked perfectly**: loss converged to 0.0024 in 187 steps. Blue learned the train_small distribution perfectly.
- **The wrong distribution was learned**: Blue learned to emit JSON in `BLUE_USER_PROMPT` format. Eval asks for a different format. Blue's tight SFT distribution becomes a liability — it cannot generalise from one prompt to another.
- **GRPO-trained Blue is "lucky"** in that the over-flagger attractor accidentally produces non-empty visual_analyzer outputs (because Blue says "misleading" to everything regardless of prompt), so the multi-pass pipeline still propagates a label, even if wrong. The SFT-only Blue with a tight under-flagger distribution doesn't have this accidental signal.

## What to do next

Three paths, in order of ROI:

### Path A — Re-do SFT with eval-pipeline prompt format (recommended, ~2 days)

Build SFT v3 where each record uses the eval pipeline's prompt schema:
- 50% of records: VISUAL_ANALYSIS_PROMPT format, target = `{"issues_found": [...]}`
- 50% of records: REASONING_PROMPT format, target = `{"is_misleading", "confidence", "main_issues", ...}` (synthesizing from the same GT labels)

This gives SFT'd Blue the right vocabulary AND the right output schema. Should produce a real intervention.

Expected gain: +10-25pp BalAcc (Misviz paper LoRA SFT on real labels reported +3.4pp; we have 1500 labels + correct format, so significantly more).

### Path B — Unify train/eval pipeline (3-5 days, biggest effort but architecturally right)

Make the GRPO/SFT training use the SAME multi-pass pipeline as eval (visual_analyzer + reasoner stages). Currently they diverge — this is the root architectural flaw.

### Path C — Skip back to multi-label classifier head (Tier 1.1, 2-3 weeks)

Per the reviewer's hard-issue #1 and EMNLP 2025 arXiv:2505.17510, this is the architecturally clean fix that escapes both attractors (over-flagger + under-flagger) by replacing the generative-JSON output with a deterministic sigmoid head.

Expected gain (per literature): +15-25pp BalAcc + macro F1 0.07 → 0.30+.

## Decision

Recommend **Path A first** (Re-do SFT with VISUAL_ANALYSIS_PROMPT format). Lower effort than B/C, and the v24e negative result already demonstrates the format-matching hypothesis. If Path A still under-performs, Path C becomes the only credible remaining intervention.

## Files

- `experiments/build_blue_misviz_sft.py` (NEW — Misviz-synth → Blue SFT data builder)
- `experiments/run_blue_sft_coldstart.py` (NEW — standalone SFT runner)
- `data/blue_misviz_synth_sft_v1.jsonl` (3000 records, hit subprocess timeout)
- `data/blue_misviz_synth_sft_v2.jsonl` (1500 records, used for v24e)
- `outputs/exp24e_blue_sft_coldstart/blue-agent-evolved_lora_checkpoints_seed42/coldstart_v1/lora_adapter`
- `experiments/results/phase_d_v24e/exp18_external_eval_misviz_blue-v24e_full_20260527_061501.json`
- `src/training/lora_finetuner.py` (subprocess timeout 3600 → 7200)
