# Q1/Q3/Q4 — Correction memo

**Date**: 2026-05-25 post-hoc audit
**Supersedes parts of**: `docs/analysis/2026-05-25-q1q3q4-final-result.md`

After committing the original Q1/Q3/Q4 final memo (commit `b19f17e`), I audited the underlying training artifacts and found three claims in the original memo are wrong or overstated. This memo records the corrections so future readers (and the thesis) don't propagate the error.

---

## Correction 1 — Q4 was not actually executed (most important)

**Original claim** (memo §"Q4 — ChartConfig schema parity with Misviz"):
> Schema added, training stable, Red emits — Blue still F1=0.000 on those types.
> [...] Q4 rules out the "Red attack surface" explanation for the ceiling.

**Reality** (verified from `outputs/exp24a_q4_schema_pilot/red-agent-evolved_lora_checkpoints_seed42/grpo_v*_epoch*/grpo_result.json`):

Across all **80 Red attacks over 10 epochs of v24a training**:

| Field | Times emitted by Red |
|---|---:|
| `scale_warp_threshold` | **0** |
| `scale_warp_multiplier` | **0** |
| `discretize_continuous` | **0** |
| `discretize_n_bins` | **0** |
| `data_sort_order` | **0** |
| `binning_intervals` | **0** |

| Combo | Count (of 80) |
|---|---:|
| `()` (empty) | **65 (81%)** |
| `(context_omission, framing_bias)` | 6 |
| `(context_omission, framing_bias, non_linear_scale, truncated_axis)` | 2 |
| `(cherry_picking, truncated_axis)` | 1 |
| 7 other combos × 1 each | 7 |

Red's actual freeform JSON output during GRPO uses ad-hoc action verbs like `set_y_axis_to_min`, `change_to_logarithmic_scale`, `cherry_pick_keep_ratio`, `scale_type`, `group_data` — **none** of which are in `ConfigFieldMapper.ALLOWED_FIELDS`. The parser rejects them all, leaving `strategy_combo = []` and `per_completion_fields = []`.

**Implication**: the v24a vs v23a +0.0022 BalAcc gap **does not measure Q4**. Q4's intervention never reached the model under test. The renderer wiring, ConfigFieldMapper whitelist extension, and SFT v6 dataset are all mechanically correct, but the Red-side cold-start → GRPO transfer collapsed — Red post-cold-start went back to its pre-cold-start v15-era patterns.

**Corrected Q4 verdict**: **INCONCLUSIVE, not a structural-ceiling confirmation**. The Q4 hypothesis (giving Red attack surface for Misviz's missing types would let Blue learn them) remains untested.

## Correction 2 — Q1 lift is bigger than the memo headline suggested

The original memo benchmarked v23a (Q1) against v19d-s42 (W1 best, different base) and reported Δ +0.0014 BalAcc, which is within noise.

The cleaner same-base comparison is v23a vs v22c-tent-only-c (both from the same Q1-yaml `base = v22c-tent-only-c` lineage):

| Adapter | best BalAcc | Youden J | macro_F1 |
|---|---:|---:|---:|
| blue-v22c-tent-only-c (same base) | 0.5445 | +0.0890 | 0.0711 |
| **blue-v23a (Q1)** | **0.5577** | **+0.1155** | **0.0786** |
| Δ (Q1 − base) | **+0.0132** | **+0.0265** | **+0.0075** |

**Corrected Q1 verdict**: Q1 delivers a real, repeatable +0.013 BalAcc / +0.027 Youden J over its same-base reference at 10 ep. Below the 0.58 PASS line but the largest reward-shape intervention lift in the v22-series. Worth re-running at 30 ep with multiple seeds before discarding.

## Correction 3 — Per-type F1=0 finding is correct but not Q4-specific

The claim "per-type F1 = 0.000 on binning_manipulation, misrepresentation, inconsistent_intervals, color_manipulation" holds for **all 4 adapters audited** (v19d-s42, v22d, v23a, v24a), not just v24a. It is a Blue-side capability finding that long predates Q4 — Q4 was supposed to break it but never got a chance to.

**Corrected wording**: "Blue VL-7B in our training pipeline cannot discriminate 10/13 Misviz misleader types regardless of which Red-side variant produced its training data. This is a Blue capacity ceiling, observed across the full v17 → v24a ablation history."

## What still holds

- **Q3 negative finding** — solid; 200-sample test on v19d-s42 stands.
- **Structural ceiling thesis** — supported by v22 final synthesis, W1+W2, and the Blue-side per-type F1=0 finding above. **Not** supported by Q4 (which didn't run).
- **Phase 2 not viable on current adapters** — Youden J ∈ [-0.10, +0.12] across full ablation history; RLHF literature requires RM acc ≥ 0.65.

---

## Why did Q4 fail to reach the model? (root-cause deep-dive — see follow-up memo)

The Red cold-start → GRPO transfer failed silently. The follow-up memo `docs/analysis/2026-05-25-q4-root-cause.md` investigates whether this is:

(a) Model-scale (3B too small to encode 6 new fields from 1 SFT epoch),
(b) LoRA capacity (r=4 too narrow),
(c) GRPO catastrophic forgetting of SFT,
(d) Reward not paying for new-field usage,
(e) Parser/manipulator pipeline rejecting valid attempts,
(f) The pre-existing 80% empty-combo problem swamping any new signal.

Pick a remediation plan based on whichever combination of (a)-(f) the data points to.
