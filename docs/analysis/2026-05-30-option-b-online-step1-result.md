# Option B-online Step 1 — result: open Blue online, Red frozen

**Date**: 2026-05-30
**Branch**: `feature/v18-external-eval`
**Config**: [exp25grpo_bonline_step1_pilot.yaml](../../experiments/configs/exp25grpo_bonline_step1_pilot.yaml)
**Code**: design `bd623cc`; feat (joint online + guards + red_freeze).
**Design**: [2026-05-30-option-b-online-step1-design.md](2026-05-30-option-b-online-step1-design.md)
**Baseline**: Step-3 frozen critic (full test): best-Youden 0.7223 / AUC 0.8007 / mid_frac 0.264.

---

## TL;DR

**MARGINAL PASS at the best checkpoint / effectively STALL — and the most positive
online result yet, but within noise and unstable.**

For the FIRST time, an online-trained critic **reached (slightly exceeded) the
frozen Step-3 ceiling** on the canonical full test:

| metric (full test, n=2343) | frozen Step-3 | **online best (ep3)** | online ep5 (abort) |
|---|---:|---:|---:|
| best-Youden BalAcc | 0.7223 | **0.7264** (+0.004) | 0.7080 (−0.014) |
| AUC | 0.8007 | **0.8052** (+0.005) | 0.7865 (−0.014) |
| BalAcc @0.5 | 0.6820 | 0.6758 | 0.6532 |
| FPR @0.5 | 0.514 | 0.535 | 0.582 |
| mid_frac | 0.264 | 0.285 | 0.290 |

ep3 meets the literal PASS gate (best-Youden ≥ 0.7223 AND AUC ≥ 0.8007 AND
mid_frac ≥ 0.15). **But the gain is within noise (+0.4pp / +0.45pp) and NOT
sustained** — the critic peaks at ep3 then regresses (ep5 below frozen) with
monotonic over-flagger drift (FPR 0.52 → 0.67). Guard 3 aborted at ep5.

Contrast: Step 2 stalled at 0.6394; Step 2-B regressed AUC to 0.668. Here the
anchor (1:1) + low LR (1e-5) + guards kept online Blue **at** the ceiling for ~3
epochs instead of collapsing — a real qualitative improvement over Step 2/2-B —
but it cannot sustainably *exceed* it and drifts to over-flagger.

**Honest call: STALL (touches the ceiling, doesn't beat it robustly).** Online Blue
is stabilised-but-not-improved. Plus a guard-calibration bug to fix before any
follow-up (below).

---

## 1. Setup + validation

Joint head + vision-LoRA online (live forward, no-grad-ckpt + bf16 autocast),
live Misviz-image anchor (1:1), Red frozen (`red_freeze`), 3 guards. 10-ep pilot,
seed 42. Pre-flight: pytest 57; runtime wiring assert PASS; 3-lens adversarial
review clean (grad-flow / red-freeze / guards all verified). Micro-pilot: all gates
PASS (lora_gn>0, Red delta=0, mid_frac healthy).

**Procedural note**: the first "full" run silently *resumed* the micro-pilot (the
seed-suffixed `outputs/…_seed42/checkpoints/` dual-GRPO state wasn't cleaned). It
was re-run from a fully clean state; all numbers here are the clean fresh run.

Run: cold-start (~12 min) + 6 epochs (0–5), Guard-3 abort at ep5, 0.44 h. Red frozen
verified (6 red_freeze fires, 1 distinct prior_adapter = cold-start). No crash.

## 2. Per-epoch trajectory (live eval, 256-test subset — for selection/guards)

| ep | BalAcc@0.5 | AUC | bestJ BalAcc | mid_frac | recall | FPR | lora_gn | loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.6636 | 0.7758 | 0.7147 | 0.289 | 0.849 | 0.522 | 43.4 | 7.78 |
| 1 | 0.6474 | 0.7777 | 0.7139 | 0.297 | 0.861 | 0.567 | 23.2 | 3.98 |
| 2 | 0.6539 | 0.7776 | 0.7126 | 0.285 | 0.886 | 0.578 | 43.0 | 4.43 |
| 3 | 0.6423 | 0.7787 | 0.7195 | 0.281 | 0.873 | 0.589 | 28.1 | 3.76 |
| 4 | 0.6201 | 0.7663 | 0.7191 | 0.285 | 0.873 | 0.633 | 16.4 | 2.35 |
| 5 | 0.5974 | 0.7537 | 0.7177 | 0.281 | 0.861 | **0.667** | 17.1 | 2.64 |

- **Over-flagger drift**: FPR climbs monotonically 0.522 → 0.667; BalAcc@0.5 falls
  0.664 → 0.597. recall stays high (~0.85–0.89). best-Youden BalAcc holds ~0.71–0.72
  (optimal-threshold discrimination roughly preserved while the @0.5 point drifts).
- **mid_frac healthy throughout** (0.281–0.297) → Guard 2 never tripped, no bimodal
  relapse. (lora_gn pre-clip large but clipped to 1.0 → bounded steps; the high BCE
  loss reflects the warm-started critic being hit by OOD Red attacks — its blind
  spots — exactly the signal the online step learns from.)
- Guard 3 aborted at ep5 (subset AUC 0.7787 → 0.7663 → 0.7537, falling 3 epochs).

## 3. Canonical full-test eval (n=2343) — the authoritative numbers

See §TL;DR table. The best checkpoint (ep3) **marginally beats frozen** on
best-Youden (+0.004) and AUC (+0.005); ep5 (abort point) is clearly **below** frozen
(−0.014 on both) — confirming the ep3→ep5 regression is real on full test, not just
the subset. Per-type F1 ep3-vs-frozen is a wash (ep3 better on dual_axis/binning/
aggregation/truncated, worse on non_linear/chart_type/inverted/inconsistent).

## 4. Guard-calibration bug (must fix before any follow-up)

Guard 3 compared the **256-subset** live AUC (~0.77–0.78) to the **full-test**
baseline **0.8007**. The subset AUC runs ~0.025–0.05 below the full-test AUC (e.g.
ep3: subset 0.7787 vs full-test **0.8052**), so the "< baseline" test was true every
epoch and the guard was over-eager. It fired correctly on the *downtrend* (ep3→ep5
regression is real), but the absolute threshold was mis-scaled. **Fix**: calibrate
the guard baseline to the frozen critic's AUC *on the same eval subset* (run the
frozen critic through `eval_live` once at start, use that as the baseline), or eval
on the full test. Without this, the guard aborts good runs early.

A second consequence: because the guard aborted at ep5, we don't know whether ep3's
peak would have held or kept regressing — though the full-test ep3→ep5 trend says
it was already regressing.

## 5. Verdict

**STALL (touches but does not robustly beat the frozen ceiling).** Reading the
gate literally, the best checkpoint (ep3) PASSES (best-Youden 0.7264 ≥ 0.7223, AUC
0.8052 ≥ 0.8007, mid_frac 0.285). But the margin is within noise and the trajectory
regresses after ep3 (over-flagger drift, Guard-3 abort). So online Blue is
**stabilised at the ceiling, not improved past it** — better than Step 2/2-B's
clear regression, short of a robust PASS.

What this establishes for the thesis: with the right guards (anchor ≥ 1:1, lr 1e-5,
abort-on-regress), online Blue learning **no longer collapses** (Step 2/2-B did) —
it holds at the frozen critic's level for a few epochs. But the frozen critic
remains the effective ceiling; online co-evolution of Blue does not yet push past
it at this scale.

## 6. Next steps (for user decision — NOT auto-executed; do NOT release Red yet)

- **Fix the guard baseline + re-run** (cheap, recommended first): calibrate Guard 3
  to the frozen-critic-on-subset AUC (or full-test eval each epoch), add
  best-checkpoint early-stop. This lets the run go past ep5 and tells us if ep3's
  near-ceiling can be held with the over-flagger drift checked. Only after a clean
  guarded run holds ≥ frozen for several epochs should Step 2 (release Red) be
  considered.
- **Accept frozen as the operating point**: the frozen Step-3 critic (fused 0.8328)
  is the strongest, most stable critic; online Blue does not beat it robustly.
  Proceed to Phase 2 / write-up with the frozen critic.
- **Do NOT proceed to B-online Step 2 (release Red)**: the rung-1 result is
  stabilised-but-not-improving; releasing Red now would re-introduce the instability
  the staged plan was designed to avoid.

## 7. Artifacts

- Config + design + result memos; per-epoch checkpoints
  `outputs/exp25grpo_bonline_step1_pilot/head_checkpoints/{head,adapter}_ep{0..5}`.
- Canonical evals: `experiments/results/phase_d_bonline_step1/eval_ep{3,5}.json`.
- Trainer aggregate: `experiments/results/exp25grpo_bonline_step1_pilot_seed42_20260530_155723.json`.
- Log: `/tmp/bonline_step1_fresh.log`.

## 8. Status

**STALL / marginal-PASS-at-best-checkpoint.** Online Blue stabilised at the frozen
ceiling (first online variant to do so) but does not robustly exceed it; regresses
after ep3, Guard-3 aborted. Guard-calibration bug identified (subset-vs-full
baseline). Pausing for user decision (§6). Not releasing Red, not proceeding to
Phase 2 unilaterally.
