---
name: exp5b dual-seed (N=2) analysis report
description: Paper-ready analysis of exp5b seed 42 + seed 123 — per-change verdicts, combo collapse mechanism, learnability reinterpretation
type: project
---

# exp5b 雙 seed (N=2) 分析報告

**Seeds covered**: 42, 123
**Results files**:
- [experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json](../../experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json)
- [experiments/results/exp5b_vl7b_adversarial_seed123_20260421_185516.json](../../experiments/results/exp5b_vl7b_adversarial_seed123_20260421_185516.json)

**Reference documents**:
- [exp5b_seed42_analysis.md](exp5b_seed42_analysis.md) — seed 42 single-seed detail
- [exp5_combo_concentration_check.md](exp5_combo_concentration_check.md) — exp5 baseline for combo concentration
- [learnability_investigation.md](learnability_investigation.md) — learnability metric definition and decomposition

**Analysis date**: 2026-04-22

---

## 1. Executive Summary

Two independent seeds (42, 123) of exp5b were run with identical configuration. Both seeds advance from curriculum L1 to L2 at approximately the same epoch (seed 42 at epoch 16, seed 123 at epoch 17), confirming that **Change 1** (curriculum threshold relaxation from 0.15 to 0.10 + removal of trend requirement) reliably unblocks the L1 plateau observed in exp5. **Change 3** (1:1 SUCCESS/FAILURE cap in the Red LoRA training corpus) holds exactly on both seeds across all six Red LoRA retraining rounds, verifying the implementation-level correctness of the intervention. **Change 2** (strategy-pivot / DIVERSIFY hint) is more nuanced: in the L1 phase both seeds exhibit markedly higher combo diversity than the three exp5 seeds (L1 top-1 combo share 7.4% / 9.8% vs. exp5's 36–46%), but after the curriculum advances to L2 both seeds independently converge on the same dominant combination `baseline_manipulation + color_manipulation + truncated_axis` at above-exp5 concentration (seed 42 58.0%, seed 123 50.7%). Concurrently, Blue LoRA loss converges to near-identical asymptotes on both seeds (~0.61), Blue high-confidence detection share (`confidence > 0.9`) rises sharply L1→L2 (seed 42 14% → 55%, seed 123 18% → 65%), and the Red-attack learnability metric declines in both seeds (seed 42 0.299 → 0.213, seed 123 0.283 → 0.190). We interpret this as a Blue-dominant equilibrium in which the 2× severity jump on curriculum advance (0.3 → 0.6) amplifies the reward of the single strategy combination already favoured during L1, before Red has time to re-explore.

---

## 2. Three Changes — N=2 Verification

### 2.1 Change 1 — Curriculum threshold relaxation

**Design target**: lower win-rate threshold so that the stuck-at-L1 failure mode of exp5 (0/3 seeds advanced over 46–79 epochs) is broken within the first ~20 epochs.

| Metric | Seed 42 | Seed 123 |
|---|---:|---:|
| First epoch with `curriculum_transition == "advance"` | ep 16 | ep 17 |
| First L2 epoch (`curriculum_level == 2`) | ep 17 | ep 18 |
| L2 stability through last epoch | yes (ep 17–67) | yes (ep 18–66) |
| Reversions to L1 | 0 | 0 |

**Verdict**: **Confirmed reproducible.** Both seeds advance within a 1-epoch spread. L2 is held to the end of training with no reversions. This is the most cleanly validated of the three changes.

### 2.2 Change 2 — Strategy-pivot + DIVERSIFY hint

**Design target**: when an attack fails, the prompt should steer Red toward **trying a different misleader type** rather than **softening the current attack** (the `_construct_subtler_version` path in exp5, which was hypothesised to cause `severity collapse`).

#### 2.2.1 L1 phase — diversity signal clearly improved

| L1 metric | exp5 seed 42 (46 ep) | exp5 seed 123 (47 ep) | exp5b seed 42 (17 ep) | exp5b seed 123 (17 ep) |
|---|---:|---:|---:|---:|
| Top-1 combo share | 45.9% | 36.3% | **7.4%** | **9.8%** |
| Top-1 type share | 47.7% | 54.0% | **38.5%** | **34.9%** |
| Normalized combo entropy | 44.0% | 64.4% | **80.3%** | **79.7%** |
| Normalized type entropy | 51.3% | 55.9% | **61.5%** | **61.1%** |
| Distinct combos used | 463 | 470 | 218 | 240 |

Both exp5b seeds exhibit substantially higher combo-level diversity during L1 than any of the three exp5 seeds. This replicates on N=2 and is consistent with the hypothesised mechanism of the DIVERSIFY hint.

**Caveat**: exp5b L1 phases are only 17 epochs each, vs. exp5 runs of 46–79 epochs. Some of the observed diversity gap may be attributable to shorter exposure — Red LoRA has had fewer rounds to converge. We cannot fully disentangle the Change 2 effect from the Change 1 effect, because Change 1 shortens the L1 window on which the comparison is made.

#### 2.2.2 L2 phase — diversity signal overwhelmed

| L2 metric | exp5b seed 42 (51 ep) | exp5b seed 123 (49 ep) | Notable |
|---|---:|---:|---|
| Top-1 combo | `baseline+color+truncated` | `baseline+color+truncated` | Same combo, independently selected |
| Top-1 combo share | **58.0%** | **50.7%** | Both > any exp5 seed (36–46%) |
| Top-1 type share | 79.2% | 73.8% | `baseline_manipulation` in both |
| Normalized combo entropy | 46.3% | 52.4% | Both below exp5 baseline |
| Normalized type entropy | 34.3% | 40.7% | Both below exp5 baseline |

Both exp5b seeds converge to the **same** top-1 combo at above-exp5 concentration once the curriculum advances. This is not a seed-42 anomaly.

**Verdict**: **L1 improvement confirmed; L2 collapse is an unintended side effect**, replicated N=2. The DIVERSIFY hint alone is insufficient to resist the L2 reward gradient that favours a single high-yield combination (see Section 3).

### 2.3 Change 3 — 1:1 SUCCESS / FAILURE cap in Red LoRA training

**Design target**: balance the Red LoRA training corpus so that FAILURE examples (`[FAILED_ATTEMPT]`-prefixed, the majority class) do not swamp SUCCESS examples, which was hypothesised to explain why exp5 Red LoRA learned to replicate failed attacks verbatim.

The cap is implemented as `min(len(SUCCESS), len(FAILURE))` per training round. Each sample contributes 2 lines to `training_data.jsonl` (system-prompted generation pair), so `n_lines / 2` equals the cap.

| Round | Seed 42 cap (= n_lines/2) | Seed 123 cap (= n_lines/2) |
|---|---:|---:|
| finetune_v2 (ep 14) | 116 | 99 |
| finetune_v3 (ep 24) | 183 | 187 |
| finetune_v4 (ep 34) | 242 | 275 |
| finetune_v5 (ep 44) | 293 | 353 |
| finetune_v6 (ep 54) | 372 | 432 |
| finetune_v7 (ep 64) | 432 | 500 |

For both seeds, across all six rounds: cap was applied, no cold-start fallback triggered (which would have kicked in at `len(SUCCESS) == 0`).

**Verdict**: **Mechanism confirmed on both seeds**. Effect on the underlying degradation is unclear — because combo collapse is present with the 1:1 cap, we cannot argue from these runs that the cap prevented a worse degradation, nor that it helped at all. An ablation (Change 3 removed, Changes 1+2 kept) is required to isolate its effect.

---

## 3. New Finding — Curriculum Reward Gap Amplifies Combo Exploit

### 3.1 Observation

Both seeds show an L1→L2 phase transition in which (a) `baseline_manipulation` becomes the dominant misleader type, (b) the 3-component combo `baseline+color+truncated` dominates within that type, and (c) Blue-confidence mass shifts upward:

| Phase | Metric | Seed 42 | Seed 123 |
|---|---|---:|---:|
| L1 | `baseline_manipulation` type share | 16.6% | 19.4% (estimated from top-1 = color 34.9%) |
| L2 | `baseline_manipulation` type share | **79.2%** | **73.8%** |
| L1 | Top-1 combo share | 7.4% | 9.8% |
| L2 | Top-1 combo share | **58.0%** | **50.7%** |
| L1 | Blue confidence mean | 0.847 | 0.855 |
| L2 | Blue confidence mean | 0.893 | 0.905 |
| L1 | Blue `confidence > 0.9` share | 14% | 18% |
| L2 | Blue `confidence > 0.9` share | **55%** | **65%** |

### 3.2 Mechanism — why the L2 severity doubling amplifies the exploit

The curriculum assigns **discrete** severity values per level: L1 → 0.3 for every attack, L2 → 0.6 for every attack (verified in [exp5b_seed42_analysis.md](exp5b_seed42_analysis.md) Table 1, where `stdev(severity)` is exactly 0 within each level). The Red reward function multiplies severity into the attack quality term, so a successful L2 attack carries 2× the reward of the same successful L1 attack. Any combination that was **marginally favoured** in L1 receives a 2× gradient boost on advance, before the DIVERSIFY hint has a chance to steer Red away.

The top-3 L1 combos of both seeds already include `baseline+color+truncated` (seed 42 L1 rank 3, seed 123 L1 rank 1 at 9.8%). It is the only combo that is common to the L1 top-5 of **both** seeds **and** the L2 top-1 of **both** seeds. This suggests the L2 collapse target is **predictable from L1 ranking**: whichever combo was most-frequently successful at L1 becomes the L2 basin of attraction, because severity doubling over a fixed success probability still dominates the DIVERSIFY-induced exploration cost.

**Status**: this is a **hypothesis**. The clean test is to modify the curriculum to keep severity continuous (e.g. linear ramp L1=0.3 → L2=0.6 over several epochs rather than step-change), and observe whether combo collapse shows up at the inflection point or not at all.

### 3.3 Relation to exp5

Three exp5 seeds (42, 123, 456) also developed their top-1 combos at 36–46% concentration while stuck in L1, and seeds 123 and 456 had `baseline+color+truncated` as their top-1 combo already (at 36.3% and 38.5% respectively — see [exp5_combo_concentration_check.md](exp5_combo_concentration_check.md)). So combo concentration on this combination is **not new to exp5b** — exp5b adds **the step-reward amplification** that pushes it from "concentrated" (36–46%) to "collapsed" (>50%).

---

## 4. Learnability Reinterpretation

### 4.1 Metric

`learnability(episode) = max(0, 1 - |blue_confidence - 0.5| × 2)`, ∈ [0, 1], peaks at 1.0 when Blue is exactly at its decision boundary, drops to 0 when Blue is fully certain in either direction ([learnability_investigation.md](learnability_investigation.md) derives this from [src/training/trainer.py:2151-2155](../../src/training/trainer.py#L2151-L2155)).

### 4.2 L1→L2 decline on both seeds

| Seed | L1 mean (n=attacks) | L2 mean (n=attacks) | Δ | Welch t | SE |
|---|---:|---:|---:|---:|---:|
| 42 | 0.299 (n=1,246) | 0.213 (n=3,954) | −0.086 | 17.58 | 0.0049 |
| 123 | 0.283 (n=1,342) | 0.190 (n=3,803) | −0.094 | 19.87 | 0.0047 |

Both declines are highly statistically significant (p ≪ 10⁻¹⁵). The magnitude of the drop is remarkably consistent across seeds (within 0.01).

### 4.3 Is this Red retrogression?

No. Three pieces of evidence argue against a "Red weakening" interpretation:

1. **Red LoRA loss is monotonically decreasing** on both seeds: seed 42 v2→v7 = 6.23 → 3.00 (−52%); seed 123 v2→v7 = 6.50 → 2.76 (−57%). Red is fitting its training corpus better, not worse.
2. **Blue LoRA loss converges to similar asymptotes**: seed 42 v1→v6 = 1.25 → 0.611; seed 123 v1→v6 = 1.29 → 0.610. On both seeds Blue converges to ~0.61 — evidence that Blue extracts all available signal from 1000 samples, independent of seed.
3. **Blue's high-confidence share increases far more than Red's baseline detection rate would suggest**: on both seeds the `confidence > 0.9` share more than triples L1→L2 (42: 14%→55% = 3.9×; 123: 18%→65% = 3.6×). If Red were merely stagnating, Blue confidence should stay roughly stable; that it rises steeply indicates Blue is actively improving.

### 4.4 Reinterpretation

`learnability` is a **joint** quantity of Red and Blue. The observed decline is best read as **Blue winning the arms race**: Red is improving, Blue is improving faster, Red's attacks land systematically further from Blue's decision boundary because Blue's decision boundary has moved toward certainty. This is consistent with the combo-collapse mechanism in §3 — once Red's attacks concentrate on a single combo, Blue has essentially one pattern to learn.

**For paper interpretation**: learnability should be reported as **an indicator of adversarial balance**, not as a Red-capability proxy. To isolate Red capability cleanly a decomposition is needed (decomposed indices: share of attacks at Blue's decision boundary, mean Blue certainty, critic_score — currently unpopulated — see §5).

---

## 5. Next-Step Experiment (exp5c motivation)

Based on the N=2 findings, exp5c should test the hypothesis that **the L1→L2 severity step is the proximate cause of combo collapse**.

### Hypotheses to test in exp5c

| # | Hypothesis | Proposed manipulation | Expected observation if hypothesis is correct |
|---|---|---|---|
| H1 | Continuous severity ramp prevents the combo-collapse basin of attraction | Replace discrete L1=0.3 / L2=0.6 with a linear ramp over epochs 17–27 | Top-1 combo share stays below 40% through L2; type entropy remains above L1 level of ~2.3 bits |
| H2 | Explicit combo-entropy penalty in reward function overrides the single-combo reward gradient | Add `R_entropy = −α × combo_frequency_in_window` to Red reward | Top-1 combo share stays below exp5 baseline (36–46%); distinct combo count in L2 > 500 |
| H3 | Change 2 (DIVERSIFY hint) is **necessary but not sufficient** — removing it would produce outright exp5-style severity collapse | Ablation: Changes 1+3 only, revert Change 2 to `_construct_subtler_version` | L1 top-1 combo returns to exp5-level 36–46%; L2 may or may not show collapse (will clarify causal role) |

Only H1 directly tests the §3 hypothesis. H2 is a treatment regardless of cause. H3 is a clean causal probe for Change 2's contribution.

### Recommended execution order

1. **H3 first** (cheapest, one seed): directly decomposes the Change 2 contribution.
2. **H1** (moderate cost, one seed): tests the §3 causal claim.
3. **H2** (most invasive — requires reward redesign; defer unless H1 fails).

All three should be run with the same seed 42 and seed 123 pair to enable direct comparison with the current N=2 baseline.

### Additional monitoring for future runs

The existing per-epoch logs already contain combo and type information. Two derived metrics should be computed at training time (not post-hoc):

- **Attack-at-boundary rate**: share of attack episodes with `0.4 ≤ confidence ≤ 0.6` (decomposes learnability from Blue certainty).
- **Top-1 combo rolling share**: over the last 100 attacks (early-warning for combo collapse).

`critic_score` in episode JSONs is currently `None` on both seeds. Enabling the critic would provide a third independent signal (attack quality by a non-Blue judge). Enabling this is an implementation task, not an experimental one.

---

## 6. Limitations

1. **N=2 is small for variance claims.** All numbers reported here are point estimates from two seeds. Quantities that look "consistent" (e.g. learnability drop magnitude within 0.01) may be coincidence. Seed 456 was run on exp5 but not on exp5b; an exp5b seed 456 run is needed before any variance claim is written in the paper.

2. **L1 phases are short (17 epochs each).** Change 2's L1 diversity advantage over exp5 (7.4% / 9.8% top-1 combo vs. 36–46%) may partly reflect insufficient convergence time, not a true behavioural difference. A controlled comparison would hold epoch count constant across exp5 and exp5b L1.

3. **Change 1 and Change 2 are not separately observable in this data.** Change 1 controls *when* the phase transition occurs; Change 2 controls *what* Red does during L1. Ablation is required to decompose their contributions.

4. **No causal claim for §3.** The "severity doubling amplifies the exploit" account is consistent with the data but is not tested — exp5c H1 is the direct test.

5. **Learnability decomposition is post-hoc.** The §4.4 reinterpretation uses evidence from LoRA loss and Blue confidence distribution to argue Red is improving; it does not rule out the alternative that Red improvements and Blue improvements happen to cancel. A critic_score signal would disambiguate, but it is unavailable in these runs.

6. **Red LoRA and Blue LoRA trigger at fixed epochs, not adaptive.** The 10-epoch retraining cadence means the L2 phase contains 5 Red LoRA retrainings and 5 Blue LoRA retrainings, but their relative ordering (Blue finetunes at ep 19, 29, 39, 49, 59; Red at ep 24, 34, 44, 54, 64 — Red offset = 5) means Blue always has the newer adapter by 5 epochs when fighting the current Red. This may systematically favour Blue in the learnability metric and is not controlled for.

7. **Seed 42 and seed 123 replicate the same Red/Blue models.** No claim of generality beyond VL-7B Red + VL-7B Blue adversarial setup is made.

---

## 附錄：Data provenance

- Episode JSONs — seed 42: [logs/exp5b_vl7b_adversarial_seed42/episodes/](../../logs/exp5b_vl7b_adversarial_seed42/episodes/) (68 files, ep 0–67)
- Episode JSONs — seed 123: [logs/exp5b_vl7b_adversarial_seed123/episodes/](../../logs/exp5b_vl7b_adversarial_seed123/episodes/) (67 files, ep 0–66)
- LoRA subprocess results — seed 42 Red: [outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/](../../outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/)
- LoRA subprocess results — seed 123 Red: [outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed123/](../../outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed123/)
- Corresponding Blue LoRA directories (same path pattern with `blue-agent-evolved`)
- Reward computation: [src/training/trainer.py:2123-2183](../../src/training/trainer.py#L2123-L2183)
- Curriculum-level assignment: confirmed via `results.curriculum_level` / `results.curriculum_transition` arrays in both results JSONs
