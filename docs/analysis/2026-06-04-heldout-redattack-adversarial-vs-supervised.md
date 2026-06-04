# Held-out Red-attack eval: Adversarial Blue vs Supervised Blue

**Date:** 2026-06-04
**Branch:** `feature/v25-oracle-input-relative-severity`
**Type:** pure forward evaluation — no training, no weight change
**Artifacts:** `experiments/results/heldout_redattack_adversarial_vs_supervised.json`,
`experiments/red_combo/heldout_redattack_eval.py`, `outputs/heldout_redattack_eval/recs.jsonl`

## Question

Misviz's label space does **not** cover Red's specialty attack types
(`aspect_ratio_distortion` / `framing_bias` / `misleading_annotation` —
`n_pos = 0` on both Misviz splits), so "did adversarial training make Blue
better at *Red-style* attacks?" is **unmeasurable on Misviz** (see
`2026-06-04-pertype-adversarial-vs-supervised.md`). This eval uses the **Red
agent's own held-out combo attacks** as the exam paper, where those types are
populated.

**A = Adversarial Blue** `exp29 ep2` (head_ep2.pt + adapter_ep2) — best-Youden,
pre-drift; warm-started from B then +2 epochs of dual-GRPO adversarial training.
**B = Supervised Blue** `exp25cls_vlora ep8` (head.pt + lora_adapter) — final
supervised checkpoint. **Shared ancestor → this measures the +2-epoch
adversarial increment, not adversarial-from-scratch.**

## Test set (rendered once, shared by both detectors)

- **Base charts:** `MisvizDataPool` split `=='test'` (held-out; 424 tables, all used).
- **Positives (3581):** each (test table, chart_type) × the 12 `USABLE_COMBO_TYPES`
  manipulators @ max severity via `RedComboPipeline`. Double silent-drop gate
  (validate / render) **plus** a render-diff empty-bullet gate
  (`changed_frac > 0.003`). `is_misleading=1`.
- **Negatives (424):** same test tables, clean `build_baseline_chart`, no
  manipulator. `is_misleading=0`, `true_label='__none__'`.
- **Drops:** `gate_drop` 516 (validate rejected), `empty_bullet` 47 (render-diff
  gate), `mod_render` 28.

Both detectors: `HeadInferenceServer` **LIVE-forward** (vision-LoRA changed the
encoder → cached features invalid), same PNGs, confidence = `max(28 sigmoids)`,
fixed `DETECT_THR = 0.4`.

## T2 leakage — scheme **C** (leakage-bounded disclosure)

Red's rollout tables are drawn from `MisvizDataPool(clean_only=True)` with **no
split filter** (`trainer.py:5405`), so exp29's online Red *could* have rendered
~3 test base tables (<1% of the 424-table test pool; `table_id`s not logged →
not reproducible). However, the adversarial Blue **head** trained only on
`train_small` images (`exp29 yaml: blue_head_misviz_image_split: train_small`),
so direct test-image leakage into Blue is bounded to whatever Red-attack images
on those ≤3 tables entered Blue's batch — **≤~33 attack instances, <1% of the
3581 positives**, which cannot account for a meaningful BalAcc delta. Scheme B
(rerun exp29 with Red restricted to `train_small`) was rejected: it is a
multi-hour adversarial retrain that produces a *different* checkpoint, breaking
comparability with all committed exp29 results.

---

## Results (n = 4005; 3581 pos / 424 neg; THR = 0.4)

### Overall

| detector | BalAcc | recall | FPR | Youden J | AUC | best-J BalAcc |
|---|---:|---:|---:|---:|---:|---:|
| Supervised ep8 | 0.5995 | 0.546 | 0.347 | +0.199 | 0.6298 | 0.6151 |
| Adversarial ep2 | 0.6017 | 0.555 | 0.351 | +0.204 | 0.6289 | 0.6129 |
| **Δ (adv − sup)** | **+0.0022** | +0.009 | +0.005 | +0.005 | −0.0009 | −0.0022 |

Overall McNemar: discordant b(adv-right)=120 vs c(sup-right)=89, **p = 0.038**.
→ a *statistically* detectable but **trivially small** broad tilt toward
adversarial (ΔBalAcc +0.0022). AUC is essentially identical (Δ −0.001).

### Group A — Red specialty (`aspect_ratio_distortion`, `framing_bias`, `misleading_annotation`, `chart_type_mismatch`)

n_pos = 1589, n_neg = 424 (shared).

| detector | BalAcc | recall (Wilson 95%) | FPR (Wilson 95%) |
|---|---:|---:|---:|
| Supervised ep8 | 0.5951 | 0.537 (0.512–0.561) | 0.347 (0.303–0.393) |
| Adversarial ep2 | 0.5990 | 0.549 (0.525–0.574) | 0.351 (0.307–0.398) |
| **Δ (adv − sup)** | **+0.0039** | +0.012 | +0.0047 |

- **McNemar (paired): b=60 / c=42, p = 0.0923 → NOT significant.**
- **Paired bootstrap ΔBalAcc 95% CI = [−0.0095, +0.0169] → contains 0.**

### Group B — other 8 usable types

n_pos = 1992. ΔBalAcc = **+0.0009**, McNemar p = 0.389, bootstrap CI
[−0.0126, +0.0142]. FPR Δ = +0.0047 (CIs fully overlap → not significant).

### Per-manipulator recall (sup / adv / Δ)

| grp | manipulator | n | sup | adv | Δ |
|---|---|---:|---:|---:|---:|
| A | framing_bias | 424 | 0.578 | 0.599 | +0.021 |
| A | aspect_ratio_distortion | 396 | 0.255 | 0.265 | +0.010 |
| B | inverted_axis | 394 | 0.924 | 0.926 | +0.003 |
| A | chart_type_mismatch | 393 | 0.753 | 0.774 | +0.020 |
| A | misleading_annotation | 376 | 0.561 | 0.559 | −0.003 |
| B | cherry_picking | 356 | 0.419 | 0.424 | +0.006 |
| B | non_linear_scale | 333 | 0.580 | 0.565 | −0.015 |
| B | baseline_manipulation | 314 | 0.484 | 0.500 | +0.016 |
| B | truncated_axis | 277 | 0.444 | 0.451 | +0.007 |
| B | outlier_hiding | 228 | 0.399 | 0.425 | +0.026 |
| B | aggregation_deception | 90 | 0.322 | 0.344 | +0.022 |

(All manipulators n ≥ 30 — T5 satisfied. `binning_manipulation` is
histogram-only → absent from the bar/line/scatter/pie test pool.) Every Δ is
within ±0.026; the largest Group-A gains (`framing_bias` +0.021,
`chart_type_mismatch` +0.020) are inside the per-class noise band and not
reciprocated by a real loss anywhere.

---

## Verdict: 🟡 **TIE / NO WIN**

Decision rule (all three required for an adversarial win):

| # | criterion | result |
|---|---|:--:|
| 1 | Group A ΔBalAcc > 0 **and** McNemar p < 0.05 | ❌ (Δ +0.0039 but p = 0.092) |
| 2 | Paired bootstrap ΔBalAcc CI lower bound > 0 | ❌ (CI [−0.0095, +0.0169] contains 0) |
| 3 | Group B Δ not sig-negative **and** adv FPR not sig-higher | ✅ |

Adversarial is **directionally** higher on Red's specialty types (+0.0039
BalAcc) but the effect is **not statistically separable from zero** (McNemar
p = 0.092; bootstrap CI spans 0). The faint broad tilt that *is* overall-
significant (p = 0.038, ΔBalAcc +0.0022) is **non-specific** — Group A and
Group B move together (+0.0039 vs +0.0009), i.e. the adversarial critic is
marginally *more sensitive across the board*, **not sharper on the attacks Red
specialises in**. This is the **same conclusion as the Misviz per-type memo**
(`2026-06-04-pertype-adversarial-vs-supervised.md`), now confirmed on an eval
set that *actually covers* the three previously-unmeasurable Red-specialty types
— so it is no longer a coverage-limited result.

## Honesty caveats (binding on the conclusion)

1. Even had Group A won, it would only show "+2 epochs of adversarial training
   makes Blue marginally better at **Red's own combo-synthetic attacks**." It
   would **not** show (a) better detection on **external real charts** (that line
   already hits the published 0.46–0.48 OOD glass ceiling), nor (b)
   generalisation to **non-combo** misleading sources.
2. A and B share an ancestor; this is an **increment** test (+2 adversarial
   epochs over the same supervised init), not adversarial-vs-supervised-from-
   scratch.
3. Scheme C leaves a bounded (<1%) test-table-overlap caveat; it can only
   *inflate* the adversarial side, and even so the delta is null — strengthening
   the negative result.
4. Conclusion wording is limited to "no targeted adversarial advantage on Red's
   specialty combo attacks." It must **not** be paraphrased as "adversarial Blue
   detects misleading charts better."

## Reproduce

```bash
PYTHONPATH=/tmp/nvml_shim_path VLLM_GPU_ID=1 \
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/red_combo/heldout_redattack_eval.py --per-type 0
```
