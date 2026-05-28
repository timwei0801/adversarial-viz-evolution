# Rank-2 base-model calibration FALSIFIED on n=60 ROC

**Date**: 2026-05-28
**Tool**: `experiments/compare_lora_vs_base_calib.py`
**Source**: audit task `a90e0fd0ee63cc7d8`, Rank 2 recommendation

---

## Result

**Audit prediction**: routing the calibration query through the base model
(`Qwen/Qwen2.5-VL-7B-Instruct`) instead of the LoRA adapter would recover
wider Yes/No probability spread and **lift calib AUC from 0.62 to ~0.75**,
giving +5pp on fused BalAcc.

**Actual measurement** (n=60 Misviz-synth test, 30 positives / 30 negatives,
LoRA = `blue-v24m-final`):

| Source | P(Yes) range | Median | AUC |
|---|---|---:|---:|
| LoRA-routed | [0.000, 0.154] | 0.008 | **0.5333** |
| Base-model-routed | [0.005, 0.202] | 0.037 | **0.4467** |
| **Δ AUC** | — | — | **−0.087** |

**Base model is sub-random** at this task. The audit's hypothesis is
**falsified for Misviz**.

---

## Mechanism

The audit's reasoning was correct on **one dimension** (base model gives
wider probability range — 0.005 to 0.202 vs LoRA's 0.000 to 0.154).

But the audit missed the orthogonal failure mode: **the base model doesn't
have a relevant prior for misleading-chart detection**. When asked "Is
this chart misleading? Yes/No", the un-tuned Qwen2.5-VL-7B-Instruct
pattern-matches to its pretraining data — where most chart-related text
labels charts as informative, not misleading. Its P(Yes) reflects a
*generic confidence* about the prompt, not knowledge of misleader patterns.

The LoRA-trained Blue, while suppressed in Yes/No emission (because it
was trained to emit JSON), still has weak but **correctly-signed** signal
about the misleader concept (AUC 0.53 > 0.50). The base model has **wrong
sign** (AUC 0.45 < 0.50).

This is a domain-knowledge issue. The LoRA's job IS misleader detection;
the base model's job is generic vision-language modeling. Even a small
LoRA signal beats a wider-range no-signal base model.

---

## What this rules out (and what's still open)

**Ruled out**:
- Rank-2 base-model calibration path (audit-recommended)
- Any naive "use the un-tuned model" extension at this task

**Still open**:
- Rank-5 multi-completion vote (audit, ~2 GPU-h). Distinct from Rank-2;
  this samples k=5 completions from the LoRA at higher temperature. Could
  break the bimodal calib distribution without requiring a different
  underlying model.
- Misviz paper's classifier head architecture (~2 weeks). Replaces the
  generative-JSON output with a 28-way sigmoid classifier. Likely the
  only path to BalAcc 0.75+ but a large engineering investment.
- Active mining of v24f's wrong predictions for cold-start v2 (audit
  Rank 3 variant, ~4 GPU-h).

---

## Lessons (worth saving for future audits)

1. **Wider probability range ≠ better signal.** The audit conflated range
   with rank-ordering. Always validate AUC, not just distribution shape.

2. **Audit numeric predictions need verification.** Today's audit predicted
   `confidence` AUC = 0.7163 (true 0.575) AND base-model calib AUC ≈ 0.75
   (true 0.447). The audit's *directions* were partially right (linter
   ensemble worked spectacularly; calib rescore worked modestly), but the
   numeric targets were systematically optimistic.

3. **Base models lack task priors.** Generic Yes/No questions to base
   vision-language models can be worse than uniform random. The LoRA's
   tiny relevant signal is more useful than the base's wider but uninformative
   range.

---

## Net status

The 0.65 thesis target remains achieved at BalAcc 0.6668 (v24f + calib + linter).
Rank-2 ruled out as a path to 0.70.

Next decision: stop and write thesis, OR pursue Rank-5 multi-completion vote.
