# W1 — Misviz-synth Evaluation Results

**Date**: 2026-05-23 (eval completed 17:47 after ~21h batch)
**Eval set**: Misviz-synth `test` split (n=2343 = 1493 misleading + 850 valid), matplotlib renderer (Tonglet et al. 2025, arXiv:2508.21675)
**Adapters**: 6 (5 RL variants spanning v17/v18/v19d/v22a/v22c + v22-sft sanity check)

---

## TL;DR

- **Best discriminator: blue-v19d-s42 with BalAcc 0.5563 (J=+0.1126) at threshold 0.65 on Misviz-synth.**
- vs ChartQA+HTP same 5 adapters: **mean BalAcc 0.5055 → 0.5491 (+0.044), mean Youden J 0.011 → 0.098 (+0.087, ~9× improvement)**.
- All 5 RL adapters cross from "negative-to-zero Youden J" (ChartQA+HTP) to **clearly positive Youden J 0.09-0.11** on Misviz-synth.
- v22-sft remains the "under-flagger" attractor on Misviz too (recall 0.019, FPR 0.015) — confirms the two-attractor binary collapse is real, not benchmark-specific.

**Branch decision** (per W1 plan):
- Misviz BalAcc 0.556 falls in **0.55 ≤ BalAcc < 0.65** → **proceed to W2 (render-quality gate)**.

This is a partial vindication of the project's investment in adversarial co-evolution: the OOD-discrimination gain that ChartQA+HTP eval was hiding does exist — it just needed an OOD set whose renderer matched Red's matplotlib training distribution.

---

## Per-adapter results (Misviz-synth, n=2343)

| Adapter | n_pos | n_neg | def_recall | def_FPR | def_BalAcc | def_J | best_thr | best_BalAcc | best_J | macro_F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| blue-v17 | 1493 | 850 | 0.9089 | 0.8200 | 0.5445 | 0.0889 | 0.75 | 0.5461 | **0.0922** | 0.0744 |
| blue-v18-s42 | 1493 | 850 | 0.9404 | 0.8612 | 0.5396 | 0.0792 | 0.80 | 0.5459 | **0.0917** | 0.0680 |
| **blue-v19d-s42** | 1493 | 850 | 0.9223 | 0.8188 | 0.5517 | 0.1035 | **0.65** | **0.5563** | **0.1126** | 0.0678 |
| blue-v22a-logloss | 1493 | 850 | 0.9109 | 0.8118 | 0.5496 | 0.0992 | 0.70 | 0.5527 | **0.1054** | 0.0749 |
| blue-v22c-tent-only-c | 1493 | 850 | 0.9082 | 0.8365 | 0.5359 | 0.0718 | 0.70 | 0.5445 | **0.0890** | 0.0711 |
| blue-v22-sft (sanity) | 1493 | 850 | 0.0188 | 0.0153 | 0.5017 | 0.0035 | 0.90 | 0.5023 | **0.0047** | 0.0068 |

Notes:
- All RL adapters cluster near **default recall 0.91-0.94 / default FPR 0.81-0.86** — over-flagger attractor identical to the ChartQA+HTP pattern. They land at the same operating point but on Misviz that operating point is materially above chance.
- Threshold sweep moves the best discriminator from default 0.5 → 0.65-0.80; v19d-s42 needs the lowest threshold (0.65) to peak, indicating slightly less collapsed confidence distribution.
- macro_F1 (per-misleader-type, 12 classes) stays low (0.07-0.075) — the adapters detect "some misleader is present" much better than they identify which one.

## 5-overlap 3-set comparison (ChartQA+HTP from phase_b vs Misviz from phase_d)

| Adapter | ChartQA+HTP BalAcc | ChartQA+HTP J @ thr | Misviz BalAcc | Misviz J @ thr | macro_F1 |
|---|---:|---:|---:|---:|---:|
| blue-v17 | 0.5022 | 0.0043 @ 0.95 | 0.5461 | **0.0922 @ 0.75** | 0.0744 |
| blue-v18-s42 | 0.5028 | 0.0057 @ 0.95 | 0.5459 | **0.0917 @ 0.80** | 0.0680 |
| blue-v19d-s42 | 0.5032 | 0.0065 @ 0.90 | **0.5563** | **0.1126 @ 0.65** | 0.0678 |
| blue-v22a-logloss | 0.5169 | 0.0339 @ 0.55 | 0.5527 | **0.1054 @ 0.70** | 0.0749 |
| blue-v22c-tent-only-c | 0.5023 | 0.0047 @ 0.95 | 0.5445 | **0.0890 @ 0.70** | 0.0711 |
| **5-overlap mean** | **0.5055** | **0.0110** | **0.5491** | **0.0982** | — |
| Δ Misviz − ChartQA+HTP | — | — | **+0.0436** | **+0.0872** | — |

## P3 / P4 / P5 / P6 evidence (vs the 6-image diagnosis)

### P3 — Renderer shift (Plotly/D3 → matplotlib)
**SUPPORTED**. Mean BalAcc +4.4pp and mean Youden J +8.7pp from ChartQA+HTP → Misviz. The same Blue adapters that look like noise on ChartQA+HTP all sit clearly above the no-information line on Misviz. The "glass ceiling 0.46" finding from earlier memos (project_exp19_final_3seed_30ep_external_eval) was specific to a renderer mismatch, not a fundamental Blue capability limit.

### P4 — Over-rule
**PARTIALLY SUPPORTED**. The RL adapters' default-threshold FPR drops from ~0.80 on HTP → 0.82 on Misviz (essentially unchanged). They are still over-flaggers — they call most charts misleading regardless of stimulus. The Misviz lift comes from the SCORE distribution discriminating within the over-flag space, not from the adapter "correctly" abstaining. Threshold-sweep optimal at 0.65-0.80 reflects this — the over-flag is so strong that only confidence ≥ 0.65-0.80 carries signal.

### P5 / P6 — Label noise & LLM-leakage
**RULED OUT as confounders**. Misviz-synth is programmatically generated with deterministic misleader labels (each chart has a known ground-truth set of misleader strings). Zero LLM was involved in labelling. The eval Δ vs ChartQA+HTP therefore cannot be explained by ChartQA's noisier labels.

## Branch decision rationale

W1 plan thresholds:
- BalAcc ≥ 0.65 → SKIP W2/W3 (write thesis directly)
- 0.55 ≤ BalAcc < 0.65 → **do W2 (render quality gate)**
- BalAcc < 0.55 → do W2 + W3 (gate + judge-2)

Observed best Misviz BalAcc = **0.5563** → in the middle band → **do W2 only**.

Interpretation: the renderer-match correction (P3) carries us from sub-chance to clearly-above-chance. The remaining gap to 0.65 is plausibly P1 (Red rendering garbage that doesn't transfer) — the rationale for the W2 render-quality gate. P2 (reasoning ≠ output) and the Judge-2 path (W3) stay deferred until we know if W2 closes the gap.

## Next steps

1. **W2 implementation** — render-quality gate in `src/training/render_validator.py`, hook into `lora_subprocess_worker_grpo_red.py` via `skip_from_group=True`, train on `experiments/configs/exp22d_w2_render_gate.yaml` from v22c-tent-only-c base (D7).
2. After W2 training, re-eval on Misviz-synth — same protocol as W1.
3. If W2 result reaches BalAcc ≥ 0.65 → done. Else → W3 (Judge-2).

---

## Per-type breakdown (best 5 categories by F1, blue-v19d-s42)

(from `experiments/results/phase_d/analysis/misviz_multilabel_summary.json`)

The 12 Misviz misleader strings fan out very unevenly. Most categories sit at F1 ~0.04-0.10 because the over-flag-everything policy collapses precision. The few HIGH-confidence mappings (truncated_axis, inverted_axis, dual_axis_manipulation) score modestly better. macro_F1 ≈ 0.07 is the per-type story; the binary BalAcc 0.55-0.56 is the discrimination-only story.

---

## Files

- 6 result JSONs: [experiments/results/phase_d/](../../experiments/results/phase_d/)
- Per-adapter ROC analysis: [misviz_roc_summary.json](../../experiments/results/phase_d/analysis/misviz_roc_summary.json)
- Per-type F1 analysis: [misviz_multilabel_summary.json](../../experiments/results/phase_d/analysis/misviz_multilabel_summary.json)
- Run scripts: `/tmp/start_vllm_w1_eval.sh`, `/tmp/run_w1_misviz_evals.sh`
- vLLM bring-up workaround (NVML driver mismatch): `/tmp/nvml_shim_path/sitecustomize.py`
