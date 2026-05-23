# W2 — Render-Quality Gate Pilot Result

**Date**: 2026-05-24 (eval 04:00, training 18:42 the day before)
**Pilot**: exp22d, 10 ep, seed 42, base = v22c-tent-only-c (per D7)
**Mode**: skip-blue (D4): `red_render_gate_strict=True`, `red_degenerate_penalty=0.0`, `red_degenerate_skip_blue=True`
**Verdict**: **FAIL** — marginal +0.001 BalAcc, +0.001 Youden J vs v22c-C base. No clinical improvement.

---

## TL;DR

The W2 render-quality gate (Critical-only `no_data` + `sparse_data` filter; skip Blue's training input only, no Red penalty per D4) was meant to push Blue's discrimination above the 0.5563 W1 ceiling. The 10-ep pilot was within noise of its v22c-C base. PASS criteria (BalAcc > 0.57 OR Youden J > 0.13) **NOT** reached. v22d also stays behind W1's best adapter (v19d-s42 BalAcc 0.5563 / J +0.113).

Recommendation: **stop W2 here**. W1 result is already the thesis story. W3 (Judge-2) is not auto-triggered by these numbers — the binding constraint isn't reasoning alignment, it's that the pilot didn't move the operating point.

---

## Result table (Misviz-synth, n=2343 = 850 valid + 1493 misleading)

| Adapter | def_recall | def_FPR | def_BalAcc | def_J | best_thr | best_BalAcc | best_J | macro_F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blue-v22c-tent-only-c (base) | 0.9082 | 0.8365 | 0.5359 | 0.0718 | 0.70 | 0.5445 | 0.0890 | 0.0711 |
| **blue-v22d (W2)** | 0.9176 | 0.8388 | 0.5394 | 0.0788 | 0.75 | **0.5451** | **0.0901** | 0.0668 |
| Δ (W2 − base) | +0.009 | +0.002 | +0.004 | +0.007 | +0.05 | **+0.001** | **+0.001** | -0.004 |
| W1 best (v19d-s42, context) | 0.9223 | 0.8188 | 0.5517 | 0.1035 | 0.65 | **0.5563** | **0.1126** | 0.0678 |

## Training-side diagnostics (v22d pilot, 10 ep)

| Epoch | Renders | Normal | no_data | sparse_data | check_failed |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 1 | 2 | 0 | 0 |
| 1 | 2 | 1 | 1 | 0 | 0 |
| 2 | 5 | 5 | 0 | 0 | 0 |
| 3 | 5 | 5 | 0 | 0 | 0 |
| 4 | 4 | 3 | 1 | 0 | 0 |
| 5 | 5 | 2 | 3 | 0 | 0 |
| 6 | 4 | 3 | 1 | 0 | 0 |
| 7 | 5 | 4 | 1 | 0 | 0 |
| 8 | 6 | 6 | 0 | 0 | 0 |
| 9 | 7 | 7 | 0 | 0 | 0 |
| **Total** | **46** | **37** | **9** | **0** | **0** |

- Gate detection rate: **9/46 = 19.6%** — consistent with v20 Phase 1 baseline (26.5% mean across v17/v18/v19d 30-ep runs).
- Sparse_data: 0/46. The no_data leg dominates.
- skip_blue=True confirmed in every epoch's GRPOWorkerResult.

Per-epoch training metrics:
- Red Win Rate: 0.000 in all 10 epochs (Red lost every adversarial round; Blue dominant against this matplotlib output distribution).
- Blue Accuracy: oscillates 0.0-1.0 across epochs (`[0.75, 0.75, 0.375, 0.0, 0.375, 1.0, 0.375, 0.5, 0.75, 0.75]`).
- combo_top1_share: 0.5-1.0 (`[0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5]`) — still concentrated, but never collapses below 0.5 over a 2-completion group.

## Why W2 didn't move the needle

1. **Pilot scale too small for the mechanism**. With group_size=8 × prompts_per_step=5 = 40 attack rollouts per epoch budget, the actual rendered count was 2-7 per epoch (most rollouts skipped at JSON-parse stage). Filtering 9 rollouts across 10 epochs is a homeopathic dose vs Blue's per-batch training mass.
2. **v22c-C base is not the W1 ceiling**. v22c-C base BalAcc 0.5445 vs v19d-s42's 0.5563 (+1.2 pp behind). W2's small +0.001 lift from v22c-C → 0.5451 doesn't close that gap. Building W2 on v19d-s42 instead might have given a different verdict, but D7 pinned the base.
3. **The 17-20% gate rate is in noise range** vs the 26% baseline v20 found across full 30-ep runs. In a 10-ep pilot the gate doesn't have enough cumulative effect.
4. **Underlying ceiling is real on this scale**. Even if W2 had perfectly cleaned Blue's training data, the W1 best of 0.5563 / J +0.113 sits ~9pp short of the 0.65 thesis target. A render filter doesn't add information that wasn't already in Blue's input.

## What I would NOT recommend next

- **W2 30-ep full run on v22c-C base**: extrapolating linearly, expected lift +0.003-0.005, still inside noise. Cost ~5 h training + ~4 h eval for high-confidence sub-band improvement. Skip.
- **W3 (Judge-2 reasoning-alignment penalty)**: W3 was conditioned on W2 being insufficient AND the diagnosis pointing at P2 (reasoning ≠ output). W2 numbers don't tell us "Blue is detecting but rationalising wrongly" — they tell us "Blue is not detecting much more, period". Without an upstream signal that P2 is binding, W3 is a fishing expedition.

## What I WOULD recommend (in order of expected ROI)

1. **Stop, write thesis.** W1 already supports a clean story: "renderer-shift confound debunked the structural-ceiling claim; 9× lift in Youden J on matched-renderer eval." That's a publishable chapter.
2. **(Optional, if continuing)** Re-base W2 on `blue-v19d-s42` and run full 30-ep. v19d-s42 was the W1 winner. If the W2 gate has any real lift, this is the maximum-ROI test for it. ~8h GPU. But not strictly necessary for thesis.

---

## Files

- v22d eval result: [experiments/results/phase_d/exp18_external_eval_misviz_blue-v22d_full_20260524_035633.json](../../experiments/results/phase_d/exp18_external_eval_misviz_blue-v22d_full_20260524_035633.json)
- Adapter: `outputs/exp22d_w2_render_gate_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter`
- Config: [experiments/configs/exp22d_w2_render_gate_pilot.yaml](../../experiments/configs/exp22d_w2_render_gate_pilot.yaml)
- Render validator code: [src/training/render_validator.py](../../src/training/render_validator.py)
- W1 context: [docs/analysis/2026-05-22-w1-misviz-results.md](2026-05-22-w1-misviz-results.md)
