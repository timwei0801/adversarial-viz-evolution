# Option A — Step 2 result (10-epoch online head BCE in dual-GRPO)

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Config**: [experiments/configs/exp25grpo_step2_pilot.yaml](../../experiments/configs/exp25grpo_step2_pilot.yaml)
**Predecessor**: Step 1 PASS (`commit 3a3c8ef`, head frozen, 1-epoch wiring smoke).

---

## TL;DR

**STALL — not PASS, not FAIL.** Co-evolution works mechanically (no crash, head trains every epoch, mid_frac climbs 0.32 → 0.42), but Misviz BalAcc plateaus around **0.6394** after 10 epochs:
- vs SFT baseline 0.6249 at thr=0.5: **+1.45pp** (above baseline → not FAIL)
- vs Step 2 PASS gate 0.65: −1.06pp (below gate → not PASS)
- **Best-Youden BalAcc REGRESSED** 0.7037 → 0.6929 (−1.08pp) — the head shifts operating point toward thr=0.5 but loses some overall discrimination.

Recommendation: pause before Step 3. Three options to discuss with the user — see §6.

---

## 1. Setup

Built on Step 1's design (head-based BlueServer replacing the legacy generative Blue) plus new online BCE training:
- After each Red phase, extract vision features from the rendered Red attack images via the head server's frozen encoder.
- Mix with a same-size Misviz `train_small` cached-feature sample (1:1 ratio) for type-coverage maintenance.
- One BCEWithLogitsLoss + AdamW step on the head (lr 1e-4, weight_decay 1e-4).
- Hot-swap head weights in place (no server restart).
- Quick-eval on cached Misviz test features each epoch.

10 epochs, seed 42, `n_prompts=5 × group_size=8 = 40 rollouts/epoch` of which ~5 typically rendered cleanly.

---

## 2. Per-epoch trajectory

| epoch | Red reward | BCE n (red+mix) | BCE loss | grad_norm | quick BalAcc | Δ vs baseline | mid_frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| (baseline = `head_best.pt`) | — | — | — | — | **0.6249** | — | 0.260 |
| 0 | 1.036 | 4 (2+2) | 0.2456 | 1.97 | 0.6333 | +0.0084 | 0.324 |
| 1 | 0.920 | 12 (6+6) | 0.7716 | 3.75 | 0.6354 | +0.0105 | 0.346 |
| 2 | 0.739 | 6 (3+3) | 0.6875 | 3.53 | 0.6391 | +0.0142 | 0.356 |
| 3 | 1.010 | 10 (5+5) | 0.9176 | 4.70 | 0.6360 | +0.0111 | 0.359 |
| 4 | 1.048 | 10 (5+5) | 0.7020 | 3.13 | 0.6374 | +0.0125 | 0.374 |
| 5 | 1.213 | 10 (5+5) | 0.5878 | 3.15 | 0.6389 | +0.0140 | 0.393 |
| 6 | 1.150 | 14 (7+7) | 0.9346 | 5.10 | 0.6346 | +0.0097 | 0.391 |
| 7 | 0.506 | 6 (3+3) | 0.4625 | 3.06 | 0.6354 | +0.0105 | 0.391 |
| 8 | 0.942 | 12 (6+6) | 0.5815 | 3.87 | 0.6393 | +0.0144 | 0.407 |
| **9** | **1.016** | 10 (5+5) | 0.4906 | 3.63 | **0.6394** | **+0.0145** | **0.419** |

Observations:
- BalAcc plateau: range 0.6346 – 0.6394 across all 10 epochs, no trend after ep2.
- Mid-frac (head non-bimodality) **monotonically climbed** 0.324 → 0.419 — the head got MORE non-bimodal under co-evolution, not less. Direction of mid_frac is the opposite of v17–v24m's pathology.
- Red reward swung 0.51 – 1.21: Red is *actively* exploring + finding ways to fool the evolving head. Co-evolution is real in the rollouts; it just doesn't translate to BalAcc gains.

Total wall time: ~14 min (12 min cold-start SFT + 2 min GRPO loop).

---

## 3. Final canonical eval (n=2343 Misviz test)

Ran [v25cls_eval.py](../../experiments/v25cls_eval.py) on the ep9 checkpoint to confirm the per-epoch quick-eval matches:

|  | v25cls baseline (head_best.pt) | **Step 2 ep9** | Δ |
|---|---:|---:|---:|
| BalAcc @ thr=0.5 | 0.6249 | **0.6394** | **+0.0145** |
| Youden J @ thr=0.5 | +0.2498 | +0.2788 | +0.0290 |
| BalAcc @ best-Youden thr | **0.7037** (thr=0.8234) | 0.6929 (thr=0.7213) | **−0.0108** |
| Youden J @ best thr | +0.4075 | +0.3858 | −0.0217 |
| AUC (max-score) | 0.7764 | 0.7670 | −0.0094 |

**Operating-point shift, not capability gain**: at default thr=0.5 the new head is better; at the optimally-tuned threshold the old head is better. Total discrimination (AUC) regressed slightly.

### 3.1 Per-type F1 deltas (n_pos ≥ 50)

| Type | baseline | ep9 | Δ |
|---|---:|---:|---:|
| dual_axis_manipulation | 0.952 | 0.938 | −0.014 |
| 3d_distortion | 0.991 | 0.891 | **−0.100** |
| chart_type_mismatch | 0.738 | 0.756 | +0.018 |
| non_linear_scale | 0.739 | 0.702 | −0.037 |
| aggregation_deception | 0.589 | **0.650** | **+0.061** |
| inverted_axis | 0.645 | 0.635 | −0.010 |
| binning_manipulation | 0.624 | 0.602 | −0.022 |
| misrepresentation | 0.574 | 0.569 | −0.005 |
| inconsistent_intervals | 0.542 | 0.538 | −0.004 |
| truncated_axis | 0.306 | 0.299 | −0.007 |

3d_distortion took the biggest hit (-10pp); aggregation_deception gained (+6pp). Net: redistribution rather than uniform improvement.

---

## 4. Why STALL? Hypotheses ranked

1. **Tiny gradient budget per epoch**: only ~5 Red attacks per epoch survive render, so the BCE batch is n≈10 after the 1:1 mix. One AdamW step on such a small batch is conservative by design. **Most likely cause.**
2. **Red's distribution is too concentrated**: Red's rollouts focus on a few attack types (e.g. `non_linear_scale`, `3d_distortion`, `baseline_manipulation`) — the head sees the same kinds of inputs every epoch, so BCE doesn't introduce new gradient directions after the first few epochs.
3. **Misviz mix is enough to anchor the head near its SFT minimum**: the 50/50 mix may be too conservative — the head stays close to its SFT minimum and the Red signal can't push it far.
4. **The SFT head was already near-optimal for the encoder's representations**: there may simply not be much more BalAcc to extract from a frozen 4-bit Qwen2.5-VL-7B encoder + 3.7M-param head without unfreezing the encoder.

The mid_frac monotonic climb (0.32 → 0.42) supports hypothesis 1+2: the head IS moving (more probability mass in the middle band over time), but the BalAcc-relevant direction isn't being explored heavily.

---

## 5. What worked

- **No crash, no NVML issue** across 10 epochs.
- **In-process head hot-swap works perfectly**: round-trip BalAcc bit-identical between in-process eval and saved-checkpoint reload (verified in `experiments/v25cls_head_train_smoke.py`).
- **Mid_frac trajectory**: 0.32 → 0.42 — co-evolution makes the head MORE non-bimodal, which is the architectural improvement v25cls's whole thesis rested on.
- **Co-evolution signal is alive**: Red reward swings 0.51-1.21 across epochs as Red explores + the head pushes back. This is the first project version where this dynamic exists at all (v15–v24m collapsed before any meaningful arms race).

---

## 6. Three options for the user

### Option A — Launch Step 3 30-ep as-is
- Pros: cheapest experiment, same config as Step 2. If the plateau breaks past ep 10, we get a free PASS.
- Cons: trajectory looks flat from ep5–9; 30 epochs of the same may not move it.
- Time: ~30 min.

### Option B — Re-pilot Step 2 with bigger gradient budget
Modify config and re-run 10-ep:
- `blue_head_lr: 1e-4 → 5e-4` (5× higher)
- `phase1_episodes_per_epoch: 8 → 16` (more Red rollouts → bigger BCE batch)
- `grpo_prompts_per_step: 5 → 8`
- `blue_head_misviz_mix_ratio: 1.0 → 0.5` (less SFT anchoring)
- Then if it PASSES, jump to 30-ep with the new config.
- Time: ~25 min pilot + ~75 min full.

### Option C — Stop Option A here, take the +1.45pp + commit
- Frame the result for thesis: "co-evolution works mechanically + breaks the bimodality pathology, but the encoder-frozen head is already near its SFT-optimum, and online BCE can't add meaningful BalAcc at this scale."
- Move to Step 4 viability check or pivot to encoder unfreezing.
- Time: 10 min memo + commit.

My recommendation: **Option B**. The plateau looks gradient-budget-limited (n≈10 BCE batches), and the LR + episode-count knobs are cheap to flip. If Option B also stalls, then Option C's interpretation is the right thesis story.

---

## 7. Files / artifacts

- [experiments/configs/exp25grpo_step2_pilot.yaml](../../experiments/configs/exp25grpo_step2_pilot.yaml)
- [experiments/results/exp25grpo_step2_pilot_seed42_20260529_012806.json](../../experiments/results/exp25grpo_step2_pilot_seed42_20260529_012806.json) (trainer aggregate)
- `outputs/exp25grpo_step2_pilot/head_checkpoints/head_ep{0..9}.pt` (10 checkpoints, 15 MB each)
- `/tmp/v25grpo_step2_ep9_eval.json` (canonical n=2343 eval on ep9 head)
- New trainer + server methods: `_train_head_step_online`, `extract_features_from_images`, `train_step`, `save_head`, `eval_on_cached_features`.
- Standalone smoke: [experiments/v25cls_head_train_smoke.py](../../experiments/v25cls_head_train_smoke.py) (5/5 gates PASS).

---

## 8. Status

**STALL** — pausing for user decision among Options A/B/C. Recommend Option B.
