# External eval — adversarial Blue vs supervised Blue (Misviz synth + real)

**Date:** 2026-06-04
**Branch:** `feature/v25-oracle-input-relative-severity`
**Type:** pure evaluation — forward-only, **no training, no weight change.** The only
production-code edit is the 1-line `misviz.py` label fix (below).

## Core question

A and B are the **same architecture and scale** (Qwen2.5-VL-7B vision-LoRA + 28-dim
classifier head). The only difference:

- **A = adversarial** — `exp29` ep2, head + vision-LoRA trained inside the co-evolving
  Red↔Blue loop (best-Youden early-stop pre-drift). `head_ep2.pt` + `adapter_ep2`.
- **B = supervised** — `exp25cls_vlora` epoch_8, identical architecture trained with pure
  Misviz-synth supervision. (`epoch_best` == `epoch_8`, verified by md5.)

So any external-score difference = the (non-)effect of adversarial training.
**Does adversarial training generalize externally better than plain supervision?**

## 4-cell result

| cell | n_pos / n_neg | AUC | best-Youden BalAcc (J) | BalAcc@0.5 | recall@0.5 | FPR@0.5 | mid_frac | fused (Calib+Linter) |
|---|---|---|---|---|---|---|---|---|
| **A · synth** | 1493 / 850 | 0.8038 | **0.7236** (+0.447) | 0.6858 | 0.893 | 0.521 | 0.262 | **0.8355** / +0.671 |
| **B · synth** | 1493 / 850 | 0.8007 | **0.7223** (+0.445) | 0.6820 | 0.878 | 0.514 | 0.264 | **0.8328** / +0.666 |
| **A · real** | 1425 / 597 | 0.5593 | **0.5568** (+0.114) | 0.5400 | 0.504 | 0.424 | 0.521 | N/A (no axis_data) |
| **B · real** | 1425 / 597 | 0.5530 | **0.5472** (+0.095) | 0.5360 | 0.467 | 0.395 | 0.501 | N/A (no axis_data) |

Synth = misviz-synth test (matplotlib, in-renderer; n=2343). Real = misviz real test
(scraped, cross-renderer; n=2022 of 2077 — 99.6% downloaded, 47 images undecodable).
Synth model-only numbers **reproduce the stated in-distribution values exactly**
(A 0.8038/0.7236, B 0.8007/0.7223), validating the pipeline end-to-end.

## Answer: adversarial does **NOT** beat supervised externally → 🟡 (with 🔴 wall)

**1. A ≈ B on real (the core comparison) — 🟡.** A − B on real best-Youden BalAcc =
**+0.0096**, inside the ±0.02 noise band. A is *nominally* a hair higher on every real
metric (AUC +0.006, bestY +0.010, recall +0.037) but none clears noise. Adversarial
co-evolution bought **no** external-generalization advantage over plain supervision.
This is fully consistent with the project's internal finding that the online/adversarial
critic *ties-but-cannot-exceed* the frozen supervised critic (`project_b_online_step1`,
`project_option_b_vloracritic`).

**2. Both models hit the synth→real wall — 🔴.** Both collapse from ~0.80 AUC on synth
to **~0.55 on real** (near the 0.50 floor), and best-Youden BalAcc from ~0.72 to ~0.55:

| gap (synth → real) | A | B |
|---|---|---|
| AUC | 0.8038 → 0.5593 = **−0.245** | 0.8007 → 0.5530 = **−0.248** |
| best-Youden BalAcc | 0.7236 → 0.5568 = **−0.167** | 0.7223 → 0.5472 = **−0.175** |

The **~24.5pp AUC drop** sits right on the literature's ~25pp synth→real gap (Misviz
paper). The head retains only weak residual signal on real (Youden J still positive,
+0.11/+0.09 at best threshold; not pure chance), but is far below usable. `mid_frac`
roughly doubles (0.26→0.52): the head's confidence, crisply bimodal on synth, goes
diffuse/uncertain on real — the discrimination collapse shows up directly in the score
distribution.

**Combined verdict: 🟡 + 🔴** — adversarial only *ties* supervised externally (no
advantage), and *both* largely fail to transfer synth→real. This is a clean, defensible
result: the adversarial-vs-supervised distinction is **invisible at the external level**
because the dominant effect is the renderer-shift wall that caps both.

## Linter fusion is synth-only — and does not rescue real

Fused (Blue calib + 11-rule axis/code linter, best-threshold) lifts **synth** to A 0.8355 /
B 0.8328 (matching the recorded 0.8328 ceiling). But the lift is almost entirely the
**linter, which is model-independent** (linter-alone BalAcc 0.8091, identical for A and B)
and needs the synth `axis_data`/`code` sidecars. **Real ships no such sidecar**, so the
linter cannot run and the fused column is N/A — real is model-only, where both sit at
~0.55. The project's headline 0.83 "ceiling" is therefore a **synth-only, structured-data**
result that does **not** transfer to real images.

## Negative-sample source — Plan A (the 1-line fix), Plan B not needed

`src/evaluation/benchmarks/misviz.py:98` hard-coded `is_misleading=True`, so every Misviz
sample (real and synth) was labelled positive → FPR/BalAcc uncomputable, and a
flag-everything critic would fake a great recall. **Fix (1 line):**
`is_misleading = len(raw_misleaders) > 0` (keyed on the RAW annotation list, so a
misleading chart with an unmapped type is never silently relabelled "normal"; on Misviz
real+synth test all annotation strings map, so this equals `len(misleader_types) > 0`).

Misviz-**real** carries its **own native negatives** — test split = 1441 misleading + **636
normal** (≈31% negatives); of the 2022 with downloaded+decodable images, 1425 pos / **597
neg**. So **Plan A suffices; Plan B (borrowing synth's ~850 valid charts as shared
negatives) was NOT needed.** Both eval sets are natively balanced enough for FPR/BalAcc.

- Test: `tests/test_misviz_is_misleading.py` (4 cases: empty→False, single/multi→True for
  real+synth, unmapped-type stays positive, partition helpers) — all pass.
- Callsite audit: the only consumer of `MisvizDataset` / `BenchmarkSample.is_misleading`
  for metrics is `experiments/run_benchmark_eval.py:285`; `base.py` helpers
  (`get_normal_samples`/`get_misleading_samples`/`get_stats`) partition on it. No
  assert/filter assumes all-True; the fix makes ~30% negatives appear (the intended
  correction), breaking nothing. The 4-cell eval itself labels via the fixed loader (real)
  and the byte-identical extractor rule `bool(raw_ml) and bool(gt)` (synth).

## Method notes (apples-to-apples)

- Features are **adapter-specific**: each model's head is scored on features extracted with
  *its own* vision-LoRA. Synth reused the existing per-adapter caches
  (`v25cls_features_test_{exp29_ep2,vlora_ep8}.pt`); real was extracted fresh
  (`extract_misviz_real_features.py`, forward-only) mirroring the exact recipe of
  `v25cls_train_vlora.py --mode extract` (same prompt, full-res image, bf16 autocast,
  masked-mean of `hidden_states[-1]`). Both models saw the **identical** 2022-image real
  set.
- Metrics use `experiments/v25cls_eval.py` (same definitions as internal eval).
- Outputs: `experiments/results/external_eval/{A,B}_{adversarial,supervised}_{synth,real}.json`
  + combined `external_eval_adversarial_vs_supervised.json`.

## Takeaway for the thesis

Adversarial training neither helps nor hurts external generalization relative to matched
supervision (🟡); the limiting factor is the synth→real renderer shift, which knocks both
critics down ~24.5pp AUC to the ~0.55 floor (🔴). The strong Misviz numbers (~0.83 fused)
are a synth/structured-data artifact and do not survive on real scraped charts. Any future
gain on real must come from a renderer-robust *representation* (real-image training data /
encoder change), not from the adversarial-vs-supervised training-signal choice or the
structured-data linter.
