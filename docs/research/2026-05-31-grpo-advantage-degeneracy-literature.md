# Literature scan — breaking GRPO advantage degeneracy on collapsed groups

**Date:** 2026-05-31
**Trigger:** v25-oracle GATE 2 closed with "no cross-input branching"; root cause
localized to **GRPO advantage degeneracy on collapsed (zero-variance) groups**
(69% of non-cartesian groups had every rollout at r_vuln=0 → zero advantage →
no gradient). This scan finds methods that attack that bottleneck so a Red/Blue
adversarial co-evolution can resume, at VL-3B/7B + LoRA cold-start scale.

**Method:** deep-research workflow — 6 angles, 28 sources fetched, 137 claims
extracted, 25 adversarially verified (3-vote). **⚠️ Verification reliability
caveat:** a large fraction of verifier sub-agents failed to return a structured
vote this round (tooling failure), so MANY relevant claims landed in the
"unconfirmed" bucket as `0-0 (abstain)` — that means *not verified*, NOT
*refuted*. The "refuted/unverified" list below is therefore unreliable; several
of those claims are probably true and important (esp. arXiv:2605.07689). Treat
confidence labels accordingly.

---

## TL;DR

Two mechanistically distinct families directly attack zero-variance-group
degeneracy:

- **Family A — RESTORE a gradient on the collapsed group** (pure algorithmic):
  **RL-ZVP**. Cheap, self-contained advantage-layer patch.
- **Family B — INJECT the rewarding action the policy never samples**
  (off-policy): **LUFFY**. The most direct counter to our exact failure (Red
  never samples a pie-applicable attack).

Our cross-input collapse is fundamentally a Family-B problem. Best combined bet:
**RL-ZVP (restore gradient) + LUFFY (supply the never-sampled action).**

---

## 1. RL-ZVP — entropy-scaled advantage on zero-variance prompts ✅ high-conf

- **Source:** arXiv:2509.21880 ("RL with Zero-Variance Prompts", 2025-09 / ICLR 2026)
- **Mechanism:** when group std=0 (all-correct or all-incorrect), replace GRPO's
  zeroed advantage with an entropy-scaled, token-level, *signed* advantage
  (verbatim Eq. 5):
  - all-correct group: `A = +α·H_{i,t}`
  - all-incorrect group (our pie case): `A = −α·(max_k H_{i,k} − H_{i,t})`
- **Effect:** Qwen3-1.7B/8B-Base, **+4.00 Acc@8 / +4.28 Pass@8** avg over GRPO
  across 6 math benchmarks (peaks 8.66 AIME25, 7.77 OlympiadBench). Beats
  GRPO-DS/GRESO even when those get 3–5× more rollouts. Reports zero-variance
  prompts = **30–99%** of each batch (parallels our 69%).
- **vs our failed list:** ✅ NOT reward-shaping/entropy-bonus — entropy here
  *scales an otherwise-zero advantage* inside the advantage-normalization layer
  (the true bottleneck). Categorically different from the failed entropy-bonus /
  DIVER / temperature.
- **⚠️ Directionality limit:** on an all-INCORRECT group it only pushes high-
  entropy tokens DOWN — relieves zero-gradient stagnation but does NOT point Red
  toward an unseen correct attack. Needs pairing with off-policy injection.
- **Feasibility:** validated at the target model SIZE (1.7–8B) but only on
  dense text + full-FT + math. LoRA cold-start + VL + self-play = untested.

## 2. DAPO / GRESO dynamic sampling ✅ high-conf — but efficiency only

- **Sources:** DAPO arXiv:2503.14476 (ByteDance); GRESO arXiv:2506.02177
- **Mechanism:** filter out zero-variance groups (acc exactly 0 or 1) so gradient
  budget goes only to mixed-reward groups. DAPO filters after rollout +
  resamples to fill the batch (Eq. 11: `0 < |correct| < G`). GRESO predicts +
  filters *before* rollout from reward dynamics (2.4× rollout / 2.0× train speedup).
- **vs our setting:** ❌ do NOT use standalone. (a) We already proved DAPO-alone
  fails at VL-7B+LoRA (exp19a/exp19d). (b) If EVERY pie group is all-zero,
  filtering just deletes pie prompts → Red never gets a pie gradient. Filtering
  saves compute; it cannot CREATE the never-sampled action. Use only as a
  complementary efficiency layer on top of A/B.

## 3. LUFFY — off-policy demonstration injection ✅ high-conf (★ most on-target)

- **Source:** arXiv:2504.14945 (NeurIPS 2025; repo ElliottYan/LUFFY)
- **Mechanism:** Mixed-Policy GRPO — mix **off-policy demonstration traces**
  (external examples of rewarding actions) with on-policy rollouts; regularized
  importance sampling ("policy shaping") amplifies low-probability-but-crucial
  actions and avoids superficial imitation; theoretically-guaranteed convergence
  rate. Stated motivation: on-policy RLVR "is limited to a model's own outputs
  and fails to acquire reasoning abilities beyond initial capabilities" — our
  exact failure.
- **Why it dodges zero-variance groups:** when Red's pie group is all-zero, an
  off-policy demo of a correct pie-applicable attack supplies a rewarding
  sequence the group would never contain → breaks the all-identical-reward
  condition at its source (not a reshaping of a zero gradient).
- **🔑 Connection to our project:** the demo traces can be our **Option B-offline
  blue blind-spot harvest** (already built) — harvested/authored chart-type-
  applicable attacks become the off-policy demos.
- **vs our failed list:** ✅ not on it.
- **Feasibility:** dense reasoning + full-FT only; VL+LoRA+adversarial demos
  (non-stationary "expert") untested — importance-sampling stability with
  adversarial demos is an open question.

## Ranked recommendation

1. **#1 most on-target — LUFFY off-policy injection** (supplies the never-sampled
   action; the only verified method that can).
2. **#1 cheapest algorithmic — RL-ZVP** (advantage-layer patch; bolt onto
   NGRPOTrainer; directly hits the 69% zero-gradient).
3. **DAPO/GRESO** — complementary efficiency only (proven to fail standalone here).
- **Best combined:** RL-ZVP + LUFFY (RL-ZVP alone can only push down on all-zero
  groups; LUFFY supplies the unseen correct attack).

## The ceiling debate (RLVR sharpens vs. acquires new ability) — UNRESOLVED

Both directions' strong claims fell below verification this round:
- "only sharpens": limit-of-rlvr.github.io; "Rewarding the Unlikely" rank-bias —
  unconfirmed.
- "acquires new ability": arXiv:2506.13923 (capability gain via self-distillation)
  — unconfirmed.
- **Operational takeaway:** if Red NEVER samples an applicable attack, pure
  on-policy methods (incl. RL-ZVP) face a real ceiling risk — they redistribute
  probability over existing actions but have weak verified support for inventing
  a never-sampled one. → Prefer off-policy/demonstration injection (LUFFY), which
  supplies the new action from outside the policy's support and side-steps the
  open question.

## ⚠️ Critical caveats

1. **Scale/regime gap (biggest):** every confirmed method was validated on
   math-reasoning RLVR with FULL-parameter FT on dense text models. NONE on
   (a) VL models, (b) LoRA cold-start, (c) adversarial self-play. Model-size axis
   (1.7–8B) covered; LoRA + self-play axes are untested extrapolation. Our own
   DAPO-alone failure already demonstrates this scale dependency → pilot before
   trusting.
2. **arXiv:2605.07689 "Gradient Starvation in Binary-Reward GRPO" — READ THIS
   DIRECTLY (missed by verifier tooling):** proposes **Sign advantage `A = 2r−1`**
   giving full-strength gradient on every group incl. all-zero; logs **69%
   zero-gradient groups at G=4 — matching our 69% exactly**; BUT reports it FAILS
   on the smallest model (Qwen3.5-2B, 17.4% base acc) because it never samples a
   correct action, and Sign improves pass@1 +11.9pp but pass@100 only +2.2pp
   (search compression, not capacity expansion). Speaks directly to BOTH our
   bottleneck and our ceiling risk. Conceptually a simpler cousin of RL-ZVP.

## ⭐ Project-specific finding (discovered while scoping RL-ZVP — changes the plan)

**Our GATE-2 run ALREADY had NGRPO active (`use_ngrpo: true`), so the
advantage-layer "restore gradient on collapsed groups" class of fix was ALREADY
in effect — and it did not produce branching.** Verified directly on an all-zero
8-rollout group (`src/training/ngrpo_advantage.py`):

| advantage scheme | all-zero group advantage | within-group spread |
|---|---|---|
| plain GRPO | `[0, 0, …]` | 0 (literally zero gradient) |
| **NGRPO (GATE-2 used this)** | `[−0.353, −0.353, …]` | **0 — UNIFORM suppression, non-discriminative** |
| GOPO (failed at v22) | `[−1, −0.71, …, +1]` | 0.70 but **arbitrary direction** (input order) |
| **mixed group (1 applicable attack present)** | applicable = **+1.19**, rest −0.68 | **0.81 — correctly reinforces the applicable attack** |

**Implications:**
1. Advantage-layer patches that "lift collapsed groups off zero" (NGRPO ✓ tried;
   GOPO ✓ tried/failed; **RL-ZVP and Sign are the SAME class**) give only a
   *uniform* or *arbitrary* within-group signal on all-incorrect groups — they
   suppress but do not REDIRECT toward an unseen applicable attack. **So
   implementing RL-ZVP is likely to repeat the NGRPO/GOPO outcome.** (RL-ZVP's
   token-entropy weighting gives slightly more spread than NGRPO's uniform, but
   the direction is "down-weight low-confidence tokens," still not "toward a
   pie-applicable attack.")
2. **The existing machinery ALREADY reinforces applicable attacks correctly the
   moment one APPEARS in a group** (mixed-group NGRPO gives it +1.19). The entire
   problem is that applicable attacks never *appear* in collapsed groups
   (exploration coverage), NOT that the advantage math is broken.
3. **Therefore LUFFY/off-policy injection is not just "preferred" — it is the
   layer that matches our actual bottleneck.** Injecting one harvested
   pie-applicable attack into a collapsed pie group turns it into a *mixed*
   group, where the project's CURRENT NGRPO advantage already reinforces it
   (+1.19). No new advantage estimator needed — just supply the missing action.

**Net pivot:** skip RL-ZVP (same class as already-tried NGRPO). Go straight to
**off-policy injection (LUFFY-style) seeded from the Option B-offline blind-spot
harvest.** This is the minimal change that actually addresses the bottleneck.

## Concrete next steps for this project

1. Read 3 primaries: **2605.07689** (Sign/Gradient-Starvation), **2509.21880**
   (RL-ZVP), **2504.14945** (LUFFY).
2. **Cheapest pilot — RL-ZVP**: in the GRPO advantage path, when group std=0,
   replace the zero advantage with the entropy-scaled signed advantage. Offline-
   verify it restores a non-zero gradient on a synthetic all-zero group before
   any GPU.
3. **Real fix — LUFFY route**: feed Option B-offline harvested chart-type-
   applicable attacks as off-policy demos into Red GRPO.
4. **Always pilot scale first** — nothing here is validated on VL+LoRA+self-play.

## All sources (28 fetched; primaries unless noted)

**GRPO zero-variance / advantage fixes:** arXiv:2509.21880 (RL-ZVP),
2503.14476 (DAPO), 2506.02177 (GRESO).
**Exploration / never-sampled actions:** 2504.14945 (LUFFY), 2605.07689
(Gradient Starvation / Sign advantage — unverified, read directly),
397423092 ResearchGate (Rewarding the Unlikely / unlikeliness reward — rank-based,
note: close to our failed GOPO), 2510.03222 (Lp-Reg / low-prob token preservation),
2506.13923 (capability-gain-via-self-distillation).
**Ceiling debate:** limit-of-rlvr.github.io, 2506.14245, 2508.00222, 2505.24864.
**Self-play / co-evolution:** 2509.21947, 2504.19162, 2506.07468, 2506.07121
(PSRO / population / open-ended — sources fetched but no findings cleared
synthesis this round; revisit if pursuing the game-theoretic route).
**RL red-teaming / diverse attacks:** 2405.18540, 2412.18693, 2402.19464,
2509.21947v1, hf/2605.00553.
**Small-model / LoRA feasibility:** distillabs.ai blog, 2504.13837, 2602.24110,
2505.18917, 2508.16677.

(stats: 28 fetched, 137 claims, 25 verified, 8 confirmed, 17 killed/abstained,
5 after synthesis. Confirmed claims are mechanistic + multi-source; the ceiling
debate is low-confidence/open.)
