# LUFFY precondition FALSIFIED — the non-cartesian collapse is Blue over-flagging, not Red exploration

**Date:** 2026-06-01
**Verdict: do NOT build LUFFY (M1/M2). Its load-bearing precondition — "a
high-reward off-policy demo exists" — is empirically FALSE on the chart types
where Red collapses. The cross-input collapse is a Blue-side reward-saturation
problem, not a Red-side exploration/advantage problem.**

Found while building the M0 demo generator + checking the M1 SFT-injection
assumption against the GATE-2 rollout data. This contradicts the earlier
"advantage degeneracy / never-sampled action" framing and supersedes the build
plan in `2026-06-01-luffy-offpolicy-injection-scope.md`.

## The diagnostic (from `outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl`, no new GPU)

LUFFY injects a demo that must have HIGH reward to get a positive advantage. Our
reward is `r_learnability_eff = r_learnability × r_vuln` with the **tent** shape
(`r_learnability = 4c(1−c)`, peak at Blue-confidence c=0.5 → reward making Blue
*unsure*). So a useful demo must be BOTH applicable (oracle r_vuln high) AND
fool Blue (drive c toward 0.5). We asked: does such an attack exist?

**On pie (the clearest collapsed type):**
- Of 16 *applicable* pie attacks Red emitted, **0 fooled Blue** — mean
  `blue_conf = 0.918`, mean `r_learnability = 0.027`.
- Across all 32 pie rollouts, only 1 had `blue_conf < 0.6`, and that one has
  `r_learnability = 0.00` (a render failure, not a real fool).
- **Even near-clean pie attacks (`r_vuln = 0.00`) get `blue_conf` 0.99–1.00.**
  Blue flags pie charts as confidently "misleading" *regardless of the attack* —
  the signature of **over-flagging**, not detection.

**Blue-dominance gradient by chart type** (mean blue_conf on attacked charts):

| chart type | mean blue_conf | regime |
|---|---|---|
| scatter | 0.53 | live arms race (Red fools Blue ~29%) |
| box | 0.63 | competitive |
| bar | 0.71 | Blue winning |
| **pie** | **~0.95** | **Blue saturated — no Red attack works** |

Cartesian aggregate: blue_conf 0.51, 29% of applicable attacks make Blue unsure
→ those get reward → reinforced → Red works there. Non-cartesian: Blue saturated
→ every attack ~0 reward → Red rationally abandons → "collapse."

## What this means

1. **The cross-input "collapse" is rational, not a bug.** Red specializes to
   cartesian charts because that is where it can actually fool Blue and earn
   reward. On pie/box, the frozen Blue critic over-flags everything (conf ~1.0
   even on negligible-distortion charts), so no attack — applicable or subtle,
   sampled or injected — earns reward. Red correctly gives up there.

2. **The earlier "advantage degeneracy on collapsed groups" was a *symptom*, not
   the cause.** The groups collapse to zero reward not because Red fails to
   *sample* applicable attacks (it samples 16 on pie), but because Blue
   confidently catches *all* of them → all rewards ~0 → zero-variance group. The
   degeneracy is downstream of Blue's saturation.

3. **LUFFY cannot fix this.** LUFFY supplies a never-sampled rewarding action.
   But on pie there is NO rewarding action (Blue catches everything), so there is
   no high-reward demo to inject. An injected applicable-but-caught pie demo
   scores ~0 → zero/negative advantage → no reinforcement. The precondition fails.

4. **This loops the cross-input collapse back into the project's central
   finding: Blue capacity / calibration is the ceiling.** The frozen Step-3
   critic (trained on Misviz-synth, which is pie-scarce: ~2k pie vs ~19k line)
   over-flags pie/box. It provides a usable training gradient for Red only on the
   chart types it discriminates well (scatter/bar/line). The "cross-input
   collapse" is Red faithfully reporting where Blue is and isn't a useful
   adversary. This is consistent with B-online CONFIRM-CLOSE (online Blue can't
   exceed the frozen critic) and the whole v17–v24 over-flagger history.

## The Red-vs-Blue reframing of the whole oracle line

- **GATE 1** proved the oracle makes the *reward* input-relative (eta²(input)
  0.013→0.33). ✓
- **GATE 2** proved Red doesn't branch — which we now know is because **Blue
  doesn't give a branchable signal**: on non-cartesian charts every attack is
  caught, so there is nothing for the input-relative reward to reinforce.
- So the oracle line is complete as a *Red-side* intervention: it is correct and
  sufficient at the reward layer, but the bottleneck is **Blue's per-chart-type
  calibration**, which is a Blue-side / capacity problem no Red-side method
  (oracle gate, LUFFY, RL-ZVP, NGRPO) can move.

## One cheap confirmation that would make this airtight (optional, ~10 min GPU)

Score a handful of **CLEAN** pie / scatter charts with the frozen Step-3 critic.
Prediction (hypothesis A, over-flagging): clean pie → high blue_conf (~0.9+),
clean scatter → low/calibrated blue_conf. The existing data already supports this
(near-clean `r_vuln=0` pie attacks already score conf ~1.0), but a clean-input
control removes the last ambiguity vs hypothesis B (pie attacks inherently
obvious). If A holds, the fix is unambiguously Blue-side.

## Recommendation (honest)

1. **Do NOT build LUFFY / M1 / M2.** Precondition falsified for the collapsed
   chart types.
2. If continuing: the lever is **Blue-side** — re-calibrate / retrain the critic
   so it does not over-flag pie/box (e.g. balance Misviz pie/box, or a per-type
   threshold), OR accept that at VL-7B+LoRA the critic cannot discriminate
   non-cartesian charts well enough to support an arms race there.
3. **Thesis framing:** this is a strong, clean result — the cross-input collapse
   is mechanistically explained as Red rationally abandoning chart types where
   the (frozen, pie-scarce-trained) critic over-flags, localizing the ceiling to
   Blue's per-chart-type calibration rather than any Red-side RL mechanism.
