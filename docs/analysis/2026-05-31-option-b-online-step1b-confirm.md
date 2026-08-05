# Option B-online Step 1b — confirm-or-close: CONFIRM-CLOSE

**Date**: 2026-05-31
**Branch**: `feature/v18-external-eval`
**Config**: [exp25grpo_bonline_step1b_pilot.yaml](../../experiments/configs/exp25grpo_bonline_step1b_pilot.yaml)
**Predecessor**: B-online Step 1 ([2026-05-30-option-b-online-step1-result.md](2026-05-30-option-b-online-step1-result.md)) — STALL/marginal-PASS with a guard-calibration bug.
**Frozen Step-3 baseline (full test)**: best-Youden 0.7223 / AUC 0.8007 / mid_frac 0.264.

---

## TL;DR — **CONFIRM-CLOSE**

The confirm-or-close question — *with the guard fixed, can online Blue HOLD ≥ frozen,
or does it necessarily slide down?* — is answered cleanly: **online Blue peaks at
≈frozen (a tie, not a win) for ~6 epochs, then necessarily regresses via
uncontrollable over-flagger drift.** The frozen Step-3 critic is the effective
ceiling. **Close the online-Blue line.**

The Step-1 guard-calibration bug is fixed and validated: the dynamic baseline
printed **AUC 0.7760** (frozen critic on the same 256 subset), not the mis-scaled
full-test 0.8007, and the run reached **ep8** (vs Step-1's over-eager ep5 abort).

Authoritative canonical full-test (n=2343):

| metric | frozen Step-3 | **online best (ep5)** | online endpoint (ep8) |
|---|---:|---:|---:|
| best-Youden BalAcc | 0.7223 | **0.7211** (−0.001) | 0.6962 (−0.026) |
| AUC | 0.8007 | **0.8004** (−0.000) | 0.7721 (−0.029) |
| BalAcc @0.5 | 0.6820 | 0.6582 | 0.6264 |
| FPR @0.5 | 0.514 | 0.606 | 0.674 |
| mid_frac | 0.264 | 0.260 | 0.268 |

The best online checkpoint **ties** frozen within noise (it does NOT beat it —
Step-1's +0.4pp at ep3 was run-to-run sampling luck); the endpoint clearly
regresses.

---

## 1. What changed vs Step 1 (only the guard; clean compare otherwise)

- **Guard 3 baseline now dynamic** (`blue_head_auc_baseline_dynamic=true`): at
  epoch 0, before any online update, the FROZEN critic is eval'd on the same 256
  subset → that subset-AUC (0.7760) is the Guard-3 baseline. Fixes the Step-1
  subset(~0.78)-vs-full-test(0.8007) mismatch that aborted at ep5.
- **Best-checkpoint early-stop** (`blue_head_earlystop_patience=4` on best-Youden):
  lets a healthy run reach ep8–10.
- Everything else identical: Blue online (joint head+vision-LoRA), Red frozen
  (verified: 6 red_freeze fires, 1 distinct prior_adapter), anchor 1:1, vision lr
  1e-5, mid_frac<0.15. Pre-flight: pytest 57, runtime wiring assert PASS, resume
  state cleaned (the Step-1 gotcha).

## 2. Per-epoch trajectory (live eval, 256 subset; dynamic baseline AUC 0.776 / bestJ 0.7104)

| ep | BalAcc@0.5 | AUC | bestJ BalAcc | mid_frac | recall | FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.6525 | 0.7742 | 0.7130 | 0.285 | 0.849 | 0.544 |
| 1 | 0.6509 | 0.7826 | 0.7139 | 0.273 | 0.880 | 0.578 |
| 2 | 0.6428 | 0.7831 | 0.7246 | 0.266 | 0.886 | 0.600 |
| 3 | 0.6488 | 0.7836 | 0.7216 | 0.250 | 0.898 | 0.600 |
| 4 | 0.6432 | 0.7788 | 0.7172 | 0.234 | 0.898 | 0.611 |
| **5** | 0.6266 | 0.7792 | **0.7293** | 0.246 | 0.898 | 0.644 |
| 6 | 0.5877 | 0.7667 | 0.7131 | 0.270 | 0.898 | 0.722 |
| 7 | 0.5937 | 0.7515 | 0.7075 | 0.250 | 0.910 | 0.722 |
| 8 | 0.5942 | 0.7382 | 0.6903 | 0.266 | 0.922 | **0.733** |

**Two phases**: (a) ep0–5 — online holds AUC/best-Youden at/just-above the frozen
baseline, best-Youden peaks ep5 (0.7293 subset; new best each of ep2/ep5). (b)
ep6–8 — necessarily regresses: AUC 0.784→0.738, best-Youden 0.729→0.690 (below
baseline), **FPR runs away 0.64→0.73**, BalAcc@0.5 collapses 0.63→0.59. Calibrated
Guard 3 aborts ep8 (AUC [0.767, 0.752, 0.738] < baseline 0.776, falling 3 ep).

**The mechanism is over-flagger drift**: across the whole run, recall climbs
0.85→0.92 and FPR climbs 0.54→0.73 — Blue learns to flag ever harder (fitting Red's
OOD attacks) but cannot do so without inflating false positives. mid_frac stays
> 0.15 (Guard 2 never fires) — this is NOT bimodal collapse, it's a monotone
operating-point slide toward over-flagging. The anchor (1:1) + low LR slow it but
do not stop it.

## 3. Verdict — CONFIRM-CLOSE

Against the gate:
- **CONFIRM-PASS** required ≥4 consecutive epochs holding best-Youden ≥ 0.7223 AND
  AUC ≥ baseline AND FPR not running away. **Not met**: FPR climbs monotonically
  every epoch (0.54→0.73); the full-test best checkpoint (ep5) only *ties* frozen
  (best-Youden 0.7211 vs 0.7223).
- **CONFIRM-CLOSE**: peaks (~ep5) then persistently regresses, over-flagger drift
  uncontrollable. **Met.**

**Conclusion (clean thesis result): online Blue co-evolution (Blue learns, Red
frozen) does not exceed the frozen critic at VL-7B + LoRA scale.** It can transiently
*match* the frozen ceiling for a few epochs, but the over-flagger drift the guards
were designed to detect is intrinsic and wins. Combined with Step 2 (head-only,
stalled 0.6394) and Step 2-B (bigger budget, AUC regressed to 0.668), the picture is
consistent across three independent online attempts: **the frozen Step-3 critic
(model-only best-Youden 0.7223 / AUC 0.8007; fused with the linter 0.8328) is the
effective ceiling; online critic training cannot push past it.**

This is the staged plan working as intended: rung 1 (Blue-only online) closes, so
**releasing Red (rung 2) is not warranted** — it would only re-introduce instability
on top of an already-uncontrollable Blue-side drift.

## 4. Per-type F1 (ep5 best, ep8 endpoint) — over-flagging eventually hurts strong types

ep5 ≈ frozen per-type (3d 1.0, dual_axis 0.960, etc.). By ep8 over-flagging starts
degrading even strong types: 3d_distortion 1.0→0.905, non_linear_scale 0.717→0.478
(precision collapses as FPR rises). Confirms the drift is harmful, not just an
operating-point shift.

## 5. Recommendation (for user — NOT auto-executed)

**Close the online-Blue line. Adopt the frozen Step-3 critic as the operating
point** (model-only 0.7223/0.8007; fused 0.8328 — project best, most stable).
Next: **Phase 2** (truthful-generator self-evolution with the frozen critic) or
**thesis write-up** (the 0.65 target is exceeded by 18pp; the online-vs-frozen
ceiling story — Step 2 / 2-B / B-online 1 / 1b — is a complete, well-controlled
negative result). Do **not** release Red / proceed to B-online Step 2.

## 6. Artifacts

- Config + design (2026-05-30 memo) + this result memo.
- Per-epoch checkpoints `outputs/exp25grpo_bonline_step1b_pilot/head_checkpoints/{head,adapter}_ep{0..8}`.
- Canonical evals `experiments/results/phase_d_bonline_step1b/eval_ep{5,8}.json`.
- Trainer aggregate `experiments/results/exp25grpo_bonline_step1b_pilot_seed42_20260531_030923.json`.
- Log `/tmp/bonline_step1b.log`. Guard-calibration + early-stop code committed this task.

## 7. Status

**CONFIRM-CLOSE.** Guard calibration validated (dynamic baseline 0.776, ran to ep8);
online Blue ties-then-regresses; frozen critic is the ceiling. Online line closed.
Pausing for user decision: Phase 2 vs write-up. Not releasing Red, not proceeding to
Phase 2 unilaterally.
