# Red Combo Evolution — Step D pilot result (1-epoch smoke + 10-epoch pilot)

**Date:** 2026-06-02
**Branch:** `feature/v25-oracle-input-relative-severity`
**Config:** `experiments/configs/exp26_redcombo_pilot.yaml` (dual-GRPO, `red_action_space=combo`, `red_data_source=misviz_pool`, oracle on, **frozen base v25cls head** critic, `blue_skip_training=true`)
**Run:** `exp7_vl7b_adversarial.py --config exp26_redcombo_pilot.yaml --seed 42`, GPU1 (head + Red finetune), ~41 min for 10 epochs.

## TL;DR — PASS (integration + dynamics), **3-seed confirmed**

The red-combo line trains cleanly and **does not mode-collapse**, and this is **robust across seeds 42/123/456** (not a seed-42 artifact). Red emits valid structured `{"attacks":[…]}` decisions (100% parse), the fixed `RedComboPipeline` executes them (guaranteed-correct labels, only the 12 usable manipulators), the **frozen head scores every rendered attack** (real gradient), and Red **adaptively converges on the head's blind spots using multi-type combos** — the exact behaviour the two-layer design was built for. This is a sharp contrast to the freeform line's chronic collapse to `combo_top1_share=1.0`.

Caveat (honest): the critic is **frozen** (per the chosen scope), so this is a *one-sided* arms race — Red adapts to a fixed head; the head can't counter-adapt. `blue_accuracy=0` throughout is expected (Blue isn't trained/evaluated here; the head only supplies Red's reward). True co-evolution needs an online/refreshed Blue (a later step). What this pilot establishes is the foundational result: **the combo training loop is correct, stable, and escapes the binary mode-collapse pathology.**

## The 3 pre-registered risk points — all resolved

1. **Cold-start parse rate** — `parse_success=100%` on **every** epoch (8/8). The auto-generated combo cold-start (`data/red_combo_coldstart_sft.jsonl`, 2500 records) teaches the new schema reliably; it holds across 10 epochs of GRPO.
2. **Weak-Blue `type_scores` gradient** — **after one fix** (see below) the head was queried on every rollout (`blue_real=100%`), with confidences spread [0.041, 1.000], mean ≈0.63. The frozen base head (BalAcc 0.6249) gives genuine discrimination: it catches `inverted_axis` at 0.92–0.99 but misses visual/cognitive combos → a real learnability gradient for Red.
3. **No crash** — both the 1-epoch smoke and the 10-epoch pilot exited cleanly (no Traceback/OOM); 11 Red LoRA runs (cold-start + 10 GRPO epochs).

### Fix found by the smoke (committed `3d33a2a`)
The 1-epoch smoke caught that the head's `/critique` re-renders the attack from `completion_text` via the **freeform** parser, which can't read the combo schema → `"no image to score"` → keyword fallback (`blue_real=0/8`). Fix: the Red worker already renders the guaranteed-correct combo attack, so it now passes that PNG to `/critique` and the head scores **that image** directly (`attack_image_path` through worker payload → `_handle_critique` → `_scorer`). Freeform path unchanged.

## 10-epoch trajectory (seed 42)

| ep | parse% | head-real% | combo_top1_share | distinct/8 | multi-type% | red_reward_mean |
|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.25 | 7 | 0.38 | 0.681 |
| 1 | 1.00 | 1.00 | 0.38 | 5 | 0.88 | 1.013 |
| 2 | 1.00 | 1.00 | 0.25 | 7 | 0.25 | 0.679 |
| 3 | 1.00 | 1.00 | 0.38 | 5 | 0.50 | 0.579 |
| 4 | 1.00 | 1.00 | 0.62 | 4 | 0.88 | 0.972 |
| 5 | 1.00 | 1.00 | 0.38 | 5 | 0.62 | 0.924 |
| 6 | 1.00 | 1.00 | 0.62 | 3 | 1.00 | 1.069 |
| 7 | 1.00 | 1.00 | 0.38 | 4 | 0.75 | 1.117 |
| 8 | 1.00 | 1.00 | 0.25 | 7 | 1.00 | 1.147 |
| 9 | 1.00 | 1.00 | 0.25 | 6 | 0.88 | 0.974 |

(reward > 1.0 = the v17 DIVER diversity bonus, weight 0.5, added on top of the [0,1] combo reward — i.e. Red is being rewarded for diverse combos, and earning it.)

**Learned manipulator preferences across all 10 epochs** (Red gravitates to the head's blind spots, all within the 12 usable set):
`aspect_ratio_distortion` 42 · `framing_bias` 37 · `misleading_annotation` 24 · `inverted_axis` 14 (early only) · `chart_type_mismatch` 8 · `cherry_picking` 8 · `baseline_manipulation` 3 · `outlier_hiding` 3 · `truncated_axis` 1 · `aggregation_deception` 1.

Read: Red starts broad, briefly concentrates on `aspect_ratio+misleading_annotation` (ep4/6, top1 0.62), then **re-diversifies into 2–3-manipulator combos** (e.g. `aspect_ratio+cherry_picking+framing_bias`), dropping `inverted_axis` once the head reliably catches it. The combo action space is being used as intended.

## 3-seed confirmation (seeds 42 / 123 / 456, 10 epochs each)

Per the project standard (don't claim from one seed — see the exp18 multiseed lesson), the pilot was repeated on seeds 123 and 456 (both exit 0, ~41–44 min each).

| metric (3-seed mean ± std) | value |
|---|---|
| parse_rate | **1.000 ± 0.000** |
| head queried (blue_real) | **0.996 ± 0.006** |
| mean combo_top1_share | **0.400 ± 0.018** |
| **MAX combo_top1_share (collapse check)** | **0.667 ± 0.059** (peak 0.75; never approaches 1.0 on any seed) |
| multi-type fraction | 0.537 ± 0.181 |
| reward_mean | 0.916 ± 0.013 |

Per-seed final reward: 42→0.97, 123→0.93, 456→0.95. **Blind-spot convergence is seed-robust:** all three seeds rank `aspect_ratio_distortion` #1 (42/39/44 uses) and favor the same visual/cognitive cluster (aspect_ratio · framing_bias · chart_type_mismatch · misleading_annotation), all dropping `inverted_axis` after early epochs (the head catches it at 0.92–0.99). The no-collapse + multi-type + adaptive-blind-spot result is **not** a seed-42 outlier.

## What this means

- **The Step D wiring is correct and robust** end-to-end on GPU: combo schema → fixed pipeline → guaranteed labels → real-data pool → image-based head reward → GRPO, 10 epochs, no collapse.
- **Mode collapse is broken at the action-space level** (top1_share ≤ 0.62 vs freeform's 1.0), and the attacks are genuinely multi-type — the central hypothesis of the two-layer design holds at pilot scale.
- This is **not** a "better Blue" result and isn't meant to be (frozen critic). It's the green light that the combo line is trainable and well-behaved.

## Operational lessons
- **Resume trap:** a fresh run must purge `outputs/<exp>_seed42/` (the dual-GRPO checkpoint dir) AND `outputs/<exp>/` AND `checkpoints/<exp>_seed42/`. Missing the `_seed42` outputs dir made smoke-2 resume from the leftover epoch-0 checkpoint and run zero epochs. Always purge all four for a clean run.
- vLLM is **not** needed (Red rollout = HF generate; Blue = HTTP head server). nvidia-smi is down (NVML mismatch) — the torch shim handles training; nvidia-smi-based free-memory checks just time out and proceed.

## Next steps (user decision)
1. **3-seed × (10 or 30) epoch** confirmation of the no-collapse / multi-type result (the project standard is 3-seed mean±std before claiming).
2. **Online/refreshed Blue** (the head trains on Red's attacks) to test *two-sided* co-evolution — the frozen-critic arms race is one-sided by construction.
3. Optionally evaluate whether the combo-trained Red's attacks transfer to held-out Misviz (does Red find genuinely harder-to-detect charts?).

Wiring memo: `docs/analysis/2026-06-02-red-combo-stepD-wiring.md`. Foundation: `docs/analysis/2026-06-02-red-combo-stepABC-result.md`.
