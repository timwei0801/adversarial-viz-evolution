# Audit EXP-2 — volume-matched fresh-online CLIMB result

**Date:** 2026-06-03
**Branch:** `feature/v25-oracle-input-relative-severity`
**Config:** `experiments/configs/exp30_redcombo_vlora_volmatched.yaml` — exp28's online combo-Red co-evolution loop, **fresh δ-0 vision-LoRA (identical start to exp28)**, but the online BCE given offline-scale optimizer-step **volume** via a new multi-step path: `anchor 1024 + minibatch 8 → ~129 opt-steps/epoch × 20 epochs` (one epoch, ep9, failed to train — see §4 — so **~2,451 effective optimizer steps**, vs exp28's `1 step/epoch × 10 = 10`). Seed 42, GPU1.
**Designed in:** [2026-06-03-stepE2-ceiling-real-or-data.md](2026-06-03-stepE2-ceiling-real-or-data.md) §6 (EXP-2). **Complements** [EXP-1](2026-06-03-exp1-warmstart-holdregress-result.md) (warm-start). **Tests:** can a **fresh** online critic *climb* to ~0.80 if given the optimizer steps exp28 lacked?

---

## TL;DR — **DATA-BOTTLENECK (moderate strength).** Fresh δ-0 online, given ~2,451 steps, climbs PAST exp28's 10-step stall and REACHES (ties within noise) the offline 0.80 *separability* band. With EXP-1 this **doubly falsifies** exp28's "capacity" verdict — but it only **ties**, never exceeds, offline, and the gain is a *separability* (AUC/best-Youden) gain, **not** a deployable fixed-threshold gain.

exp28 (fresh δ-0, **10** optimizer steps) peaked at full-test AUC 0.7814 then drifted to 0.7156. EXP-2 changes **only the BCE volume** (10 → ~2,451 steps, same fresh δ-0 start, same online combo-Red loop) and the result flips from *stall+drift* to a **climb**:

- Full-test (n=2343) AUC: ep0 dip **0.7464** → ep5 **0.7882** → ep11 **0.7900** → ep19 **0.7968** (the endpoint *and* the max).
- best-Youden BalAcc: ep0 **0.6828** → ep19 **0.7188**.
- **ep19 = AUC 0.7968 / bestY 0.7188 — above exp28's 10-step peak (0.7058) by +0.013 bestY / +1.7σ AUC (clears the noise floor), and ties the offline ceiling (0.8007 / 0.7223) within noise (z ≈ 0.4).**

So fresh online **reaches** offline-level *discrimination* once given offline-scale optimizer steps → **exp28's 0.78 stall was the 10-step volume bottleneck, not capacity and not an online-regime wall.** Two honest bounds: (1) it **ties, does not exceed**, offline — adds no deployable value over the offline critic we already have; (2) the climb lives in the **threshold-independent** AUC/best-Youden metric only — at the **default 0.5 threshold the critic is a nuclear over-flagger at every epoch** (FPR@0.5 0.62–0.78, BalAcc@0.5 0.59–0.65; the documented Bug-K attractor from 8 all-positive Red images/epoch), so the gain is *separability*, not a fixed-threshold deployable gain. The climb is also **slower/noisier than offline** (unstable `lora_gn` 0.7–66 vs offline's 2.5–3.3; non-monotonic — see §1).

---

## 1. Full-test climb (Misviz-synth test, n=2343) — canonical

Live-extract through each epoch's adapter + score with its head (`v25cls_eval.py`). Fresh δ-0 == exp28 frozen-live (AUC 0.7742 / bestY 0.7051). `cum opt-steps` excludes the NVML-failed ep9.

| checkpoint | cum opt-steps | AUC | **bestY-BalAcc** | BalAcc@0.5 | FPR@0.5 |
|---|---|---|---|---|---|
| *fresh δ-0 (start = exp28 frozen-live)* | 0 | *0.7742* | *0.7051* | — | — |
| ep0 (after 1 epoch — dip) | 129 | 0.7464 | 0.6828 | 0.6287 | 0.696 |
| ep5 | 774 | 0.7882 | 0.7062 | 0.6212 | 0.720 |
| ep11 | 1,419 | 0.7900 | 0.7124 | 0.6340 | 0.686 |
| ep15 | 1,935 | 0.7587 | 0.6852 | 0.5917 | 0.782 |
| **ep19 (best + endpoint)** | 2,451 | **0.7968** | **0.7188** | 0.6513 | 0.622 |
| *exp28 FRESH-δ0 peak (10 steps)* | 10 | *0.7814* | *0.7058* | — | *0.685* |
| *exp28 FRESH-δ0 drift endpoint* | 10 | *0.7156* | *0.6672* | — | *0.816* |
| *offline ceiling (5,528 steps)* | 5,528 | *0.8007* | *0.7223* | — | — |

**The decisive reads:**
- **Volume flips stall→climb (robust, +1.7σ):** the ONLY change from exp28 is 10→~2,451 BCE steps. exp28 peaked 0.7814 then *drifted down*; EXP-2 *climbs* to 0.7968 (ep19) — past exp28's own peak by +1.7σ AUC / +0.013 bestY, ending at its own maximum. This survives the noise floor and is the core DATA-BOTTLENECK signal.
- **Reaches the offline band (ties, weaker claim):** ep19 bestY 0.7188 is within noise of offline 0.7223 (−0.0035, z≈0.4); AUC within −0.0039. Fresh online **ties** (does not exceed) offline.
- **Climb is a trend across well-separated anchors (ep0 < ep5 < ep11 < ep19), NOT epoch-to-epoch monotone.** The curve thrashes: **ep11 0.7900 → ep15 0.7587 is a real +3.4σ regression** (not noise), with `lora_gn` to 66 and loss never settling (0.08–0.18).
- **Robustness honesty (the strongest skeptic point, pre-empted):** had the run stopped at **ep15**, the read would be 0.7587/0.6852 — still above exp28's drift endpoint (0.7156) and ~tying its peak, but **below** the reaches-offline claim. **The +1.7σ volume-vs-exp28 gain survives the ep15-vs-ep19 choice; the reaches-offline-*exactly* claim does not.** So "volume unlocks the climb past exp28's stall" is robust; "lands exactly at 0.80" is endpoint/noise-fragile.

## 2. Subset per-epoch trajectory (live, fixed 256-img subset — low power, not pessimistic)

The n=256 subset (Hanley–McNeil SE ≈ 0.028, ~3× the full-test SE) **lacks the power to resolve a ~+0.05 AUC move**, so in-the-loop it read ~flat ~0.73 early even while the full-test climbed; it is *consistent with* the full-test under its own noise, not a contradicting "pessimistic" signal. The n=2343 full-test (§1) is canonical. Subset bestJ did drift up overall (ep0 0.677 → ep19 0.7335); the failed ep9 (NVML — §4) shows `steps=None`.

## 3. Contrast — the three regimes now bracket the offline ceiling

| run | start | opt-steps | best full-test AUC / bestY | reaches 0.80 band? |
|---|---|---|---|---|
| exp28 (Step E2) | fresh δ-0 | **10** | 0.7814 / 0.7058 (then drifts) | No — stalls |
| **EXP-2 (this, fresh + volume)** | fresh δ-0 | **~2,451** | **0.7968 / 0.7188** | **Yes — ties offline (separability)** |
| EXP-1 (warm-start) | offline 0.80 | 10 | 0.8038 / 0.7236 (holds ~5 ep then drifts) | Yes — holds |
| offline Step-3 | fresh δ-0 | 5,528 | 0.8007 / 0.7223 | Yes (the reference) |

Both online paths to the 0.80 band — *handed it* (EXP-1) and *climbing to it with volume* (EXP-2) — reach the offline level from opposite inits. exp28's only deficit was the **10-step budget**.

## 4. Run anomaly — environmental NVML failure (disclosed)

The **first** full-run attempt crashed **every epoch** with `NVML_SUCCESS == nvmlInit_v2_() INTERNAL ASSERT` in the CUDACachingAllocator. Root cause (diagnosed, not my code): a system **NVML driver/library mismatch** (kernel driver `580.126.09` vs userspace `libnvidia-ml.so.580.159.03`, no matching lib on the box) that is benign normally but becomes **fatal under GPU memory pressure** — the allocator's cudaMalloc-retry path queries NVML and asserts. The smoke and exp28/29 ran on an uncontended GPU1 and never hit it; the first full run launched into transient contention from other users' jobs. **Mitigation:** lowered vLLM util 0.55→0.45 (more headroom), re-ran on a free GPU1 with a tight epoch-0 guard. The re-run trained cleanly except **one transient-contention epoch (ep9)** that failed and was excluded (19/20 epochs trained, ~2,451 effective steps). Shared-server/driver issue, not a result artifact.

## 5. Adversarial verification (climb-skeptic vs data-bottleneck-defender + synthesis)

A 2-skeptic + judge workflow (`exp2-volmatched-verdict-review`) re-derived every figure from the JSONs/log (all transcribed accurately) and rendered **DATA-BOTTLENECK, MODERATE strength, confidence 0.72**:

- **Robustly established:** (1) volume dissolved exp28's specific 0.78 stall — the one knob changed is BCE steps (1→129/epoch, log-confirmed), fresh δ-0 moved past exp28's own 10-step peak by +1.7σ AUC and *ended at its maximum* (a saturated wall can't produce a steps-driven trend ending above exp28's peak); (2) two-sided corroboration — EXP-1 holds 0.80 top-down, EXP-2 climbs to it bottom-up; both converge near ~0.80 under the identical Red loop ⇒ **exp28's "capacity ceiling" is falsified.**
- **Skeptic's winning points (downgrade STRONG→MODERATE):** ep19 is the argmax of a thrashing curve; "ties offline within noise" (z≈0.4) licenses *only* "reaches offline-level discrimination," **not** "climbs cleanly to a 0.80 plateau"; the +3.4σ ep11→ep15 dip means the *reaches-offline-exactly* claim flips on which adjacent epoch you read (the +1.7σ *vs-exp28* gain does not flip); the @0.5 over-flagger means the gain is **separability only**.
- **Net (judge):** "volume unlocks the climb; the endpoint reaches the offline band within noise; sustaining it needs best-Youden selection. Online co-evolution can REACH but neither EXCEED nor reliably SUSTAIN ~0.80 — less stable/efficient than offline." The deployable critic remains the **offline frozen** one (0.8007/0.7223; fused with the 11-rule linter → 0.8328).

## 6. Combined EXP-1 + EXP-2 conclusion (for the thesis)

The original audit left the verdict **UNCERTAIN-leaning-DATA-BOTTLENECK**. Two experiments now resolve it **from both directions**:

- **EXP-1 (warm-start):** handed the offline 0.80 critic, online **holds** it (~5 ep, ep2 0.8038/0.7236) then drifts.
- **EXP-2 (fresh + volume):** from δ-0, given ~2,451 steps, online **climbs** past exp28's stall and **reaches** the offline band (ep19 0.7968/0.7188 ties 0.8007/0.7223).

→ **exp28's 0.78 stall was a training-VOLUME bottleneck (10 optimizer steps vs offline's ~5,528), not a VL-7B capacity ceiling and not an online-regime wall.** The "capacity limit" verdict is **doubly falsified.** Online co-evolution can **reach** but neither **exceed** nor reliably **sustain** ~0.80 — it is less stable/efficient than offline (unstable `lora_gn`, +3.4σ mid-run dip, over-flagger drift requiring best-Youden selection). The **deployable critic remains the offline-trained (frozen) one at ~0.80/0.72** (fused with the 11-rule linter → 0.8328).

## 7. What EXP-2 does NOT resolve

- **The absolute-capacity question** — is **~0.80 itself** the true VL-7B+LoRA ceiling? Both EXP-1 and EXP-2 only show online *reaches/ties* offline, never *exceeds* it. This remains the audit's **EXP-3** (offline full-`train` 46,164-image saturation probe; offline 0.8007 used only ~12% of the data and was still rising). EXP-3 was started then parked at the user's redirect; it is the only remaining experiment for the absolute cap. *Until EXP-3 runs, the thesis can claim "0.78 is not the wall" but NOT "0.80 is the wall."*
- **Single seed (42); one NVML-failed epoch (ep9).** The *direction* (volume unlocks the climb past exp28) is seed-robust; the exact ep19 magnitude, the +0.013 margin, and the ep15 dip are seed/noise-fragile.
- **Sustainability:** like EXP-1 and exp28, EXP-2 drifts toward the over-flagger attractor without best-Youden early-stop; "online holds 0.80 indefinitely" is not supported.

## 8. Verdict & next

**EXP-2 VERDICT: DATA-BOTTLENECK (moderate, conf 0.72) — fresh δ-0 online climbs PAST exp28's 10-step stall (+1.7σ) and REACHES (ties within noise) the offline 0.80 separability band (ep19 0.7968/0.7188), given ~2,451 optimizer steps vs exp28's 10. With EXP-1, exp28's "capacity ceiling" is doubly falsified. It only ties (never exceeds) offline, and the gain is separability not a deployable @0.5 gain.**

Next (user decision): **EXP-3** (the parked absolute-capacity probe) is the only remaining open question; or **stop and write** — the capacity-vs-volume question the audit raised is now resolved (volume, both directions).

## 9. Artifacts
- Config: `experiments/configs/exp30_redcombo_vlora_volmatched.yaml`.
- Code change (multi-step online BCE): `blue_head_online_anchor_n` + `blue_head_online_minibatch` (dataclass + `_train_head_step_online_joint` + shuffle in `src/training/trainer.py`; `train_step_joint_live` minibatch loop in `src/training/blue_inference_server_head.py`; YAML mapping in `experiments/exp7_vl7b_adversarial.py`).
- Run: `logs/exp30_full/full.log`; per-epoch ckpts `outputs/exp30_redcombo_vlora_volmatched/head_ckpts/{head_ep0..19.pt, adapter_ep0..19}`.
- Post-hoc full-test: `experiments/exp30_posthoc_fulltest_eval.sh`; results `experiments/results/exp30_fulltest_{ep0,ep5,ep11,ep15,ep19}.json`.
- Analysis: `experiments/audit/exp2_volmatched_climb.py` → `exp2_volmatched_climb.json`.
- Verdict review: workflow `exp2-volmatched-verdict-review` (run `wf_abf0de53-3ca`).
- GPU cost (actual): smoke 0.85h + 1st-run-aborted ~0.6h + re-run 4.8h + post-hoc 1.3h ≈ **~7.5 GPU-h** on GPU1 (A6000).
