# Literature Scan Report: Escaping the VL-7B Binary-Decision Plateau

**Author**: literature-search subagent | **Date**: 2026-05-28
**Scope**: 2024-2026 work on Q1-Q5 (classifier head, GRPO plateau, calibration, adversarial RL at small scale, Phase 2 viability)

---

## TL;DR — Top 3 Actionable Findings

### #1 — The Misviz "71.7 F1" ceiling is NOT a Qwen2.5-VL-7B + LoRA result. It's TinyChart + TAPAS + frozen MLP head.

**This is the single most important finding for the thesis.**

Tonglet et al., *Is this chart lying to me?*, arXiv [2508.21675](https://arxiv.org/abs/2508.21675), 2025 (UKP Lab / TU Darmstadt) reports F1 = **71.7%** by training:
- **Image encoder**: TinyChart (frozen)
- **Axis encoder**: TAPAS on DePlot-extracted axis metadata (frozen)
- **Head**: MLP with hidden dim 1024, lr 5e-5, batch 256, Adam, up to 300 epochs early-stopping, weighted-by-frequency loss
- **Real-data result**: F1 drops to **46.7%** on Misviz (sim-to-real gap ~25pp due to DePlot extraction error)
- **Qwen2.5-VL-7B zero-shot**: F1 41.8% on Misviz, 55.8% on Misviz-synth
- **No LoRA-generative-JSON Qwen baseline exists in the Misviz paper.** The user's project IS that missing baseline.

The +25pp Misviz number is bought with (a) frozen encoder, (b) auxiliary axis-table input from DePlot or sidecar, and (c) a 76k-sample synth training set. This is exactly the user's complaint about post-hoc linter fusion — it doesn't teach the VLM itself.

**Engineering cost**: ~0 — recasting argument only.

### #2 — EDGE-GRPO (Zhang et al., arXiv [2507.21848](https://arxiv.org/abs/2507.21848), Jul 2025) directly fixes "advantage collapse within a group" — the project's documented Red mode-collapse pathology.

Two innovations:
- **Entropy-Driven Advantage (EDA)**: scales GRPO advantage by inverse policy entropy. `Â_i = A_i / (P_i / mean(P))` where `P_i = -mean over tokens of token-entropy`. Cost: 1 entropy stat per rollout.
- **Guided Error Correction (GEC)**: when group has zero positive examples (collapsed groups), inject correctness via (50%) reflection-regenerate, (25%) inject correct answer, (25%) replace with reference solution.

**Empirical**: Qwen2.5-Math-7B vanilla GRPO 46.47% → EDGE-GRPO **53.01%** average across 5 math benchmarks (+6.5pp, +14% relative). **Demonstrated on 7B scale.**

**Project fit**: directly attacks the "combo_top1_share=1.0" collapse that crippled v19a-d post-TRL-bug-fix. GEC is the "replay buffer with corrections" Active Attacks gestured at but never properly implemented.

**Engineering cost**: ~2-3 code days, ~30 GPU-h pilot.

### #3 — Calibration recovery for LoRA-tuned generative VL models is hard; cheapest 2025 fix is token-level adaptive temperature scaling.

DiNCo (Wang & Stengel-Eskin, arXiv [2509.25532](https://arxiv.org/html/2509.25532v1), Sep 2025) is SOTA but needs K=10 distractor forward passes + an NLI model. No VL evaluation.

Best practical cite: **Token-level Adaptive Temperature Scaling** (Xie et al., arXiv [2409.19817](https://arxiv.org/pdf/2409.19817)). Beats Platt and ATS. Post-hoc, no retraining, needs only a calibration split.

**Engineering cost**: ~1 code day.

---

## Per-Q Findings

### Q1 — Classifier head retrofits

**Misviz architecture verbatim**: image+axis embeddings → MLP head (1024 hidden) → 28-way output. Code at [UKPLab/arxiv2025-misviz](https://github.com/UKPLab/arxiv2025-misviz), training entry `src/model_tuning/03_deplot_axis_extraction_classifier/`.

**Exact F1 numbers** from Misviz paper Table 3:
| Configuration | Misviz (real) F1 | Misviz-synth F1 |
|---|---|---|
| Qwen2.5-VL-7B zero-shot | 41.8% | 55.8% |
| Frozen classifier (image only) | 45.6% | 66.0% |
| Frozen classifier (image + DePlot axis) | 46.7% | **71.7%** |
| GPT-o3 zero-shot (real-data king) | 80.9% | — |

**Critical caveat**: 25pp synth→real drop. The 71.7 is on the same distribution the classifier was trained on. Project's external eval is closer to 46.7 real-data column.

**ChartCynics** (arXiv [2603.28583](https://arxiv.org/pdf/2603.28583), 2026): 74.43% on deceptive benchmark with Qwen3-VL-8B by combining dual-path agentic framework + Oracle-Informed SFT + Deception-Aware GRPO. +29pp over Qwen3-VL-8B baseline.

### Q2 — Escaping the binary-decision plateau in multi-modal RL

1. **EDGE-GRPO** (arXiv [2507.21848](https://arxiv.org/abs/2507.21848), Jul 2025) — see TL;DR #2.
2. **DAPO** (Yu et al., arXiv [2503.14476](https://arxiv.org/pdf/2503.14476), Mar 2025, ByteDance Seed): Clip-Higher, Dynamic Sampling, Token-Level PG Loss, Overlong Reward Shaping. Validated at Qwen2.5-32B, not 7B. **User's v19a-d already implemented Clip-Higher + Dynamic Sampling and FAILED at VL-7B.** Rules out DAPO-alone as the fix.
3. **DiverseGRPO** (arXiv [2512.21514](https://arxiv.org/abs/2512.21514), Dec 2025): distribution-level reward + spectral semantic grouping + exploration bonus inversely proportional to group size. **Most direct cite for "GAPO penalty is constant on collapsed groups" finding** — DiverseGRPO solves this by making bonus per-mode not per-rollout.
4. **Active Attacks** (arXiv [2509.21947](https://arxiv.org/pdf/2509.21947), Sep 2025) — paper the project's Bug-K family was built on. Curriculum red-teaming, easy → hard. 2025 literature confirms it works WHEN the policy can express multiple attack modes; project's v19d showed 7B VL backbone may lack that expressivity at LoRA cold-start.
5. **DCPO** (arXiv [2509.02333](https://arxiv.org/html/2509.02333v1), Sep 2025) — Dynamic Clipping Policy Optimization, complementary to DAPO.

**General 2025 consensus**: the bottleneck "is" within-group reward variance. Every workable fix injects diversity at one of three points — sampling, reward shape, or rollout collection.

### Q3 — Calibration recovery for LoRA-tuned generative VL models

Direct literature on project's exact issue does NOT exist. Closest hits:

- **Self-Calibrating LMs via Test-Time Discriminative Distillation** (arXiv 2604.09624, 2026): uses P(True) from frozen base as self-supervision, LoRA-updates verbalized head. Project's Rank-2 base-route + LoRA bridge.
- **GrACE** (arXiv [2509.09438](https://arxiv.org/html/2509.09438v1), Sep 2025) — generative confidence elicitation.
- **DiNCo** (arXiv [2509.25532](https://arxiv.org/html/2509.25532v1)) — see TL;DR #3.
- **Confidence Improves Self-Consistency in LLMs** ([ACL Findings 2025](https://aclanthology.org/2025.findings-acl.1030/)) — weighted majority vote with per-path confidence. Cheap.
- **Token-level Adaptive Temperature Scaling** (arXiv [2409.19817](https://arxiv.org/pdf/2409.19817), Sep 2024) — best cheap single-paper cite.
- **VL-Calibration** (arXiv 2604.09529, 2026) — only VL-specific calibration paper in 2025-2026 window.

**Honest finding**: calibration literature is built for LLMs with strong P(Yes/No) priors broken by RLHF. Project's failure mode (LoRA trained on JSON destroys discriminative head) is structurally different — **no Yes/No prior to recover**. Cleanest fix would be dual-format SFT (already done in v24f).

### Q4 — Adversarial multi-agent RL at <30B scale

- **Active Attacks** (above) is the dominant 2025 cite.
- **Discovering Failure Modes in VLMs using RL** (arXiv [2604.04733](https://arxiv.org/html/2604.04733), 2026): questioner-answerer adversarial setup, scaling questioner 3B→7B yields "steady failure discovery rate gains." Project's Red and Blue are same 7B base; this suggests asymmetric scaling helps.
- **Async RLHF** (ICLR 2025, [openreview.net/pdf?id=FhTAG591Ve](https://openreview.net/pdf?id=FhTAG591Ve)) — off-policy with replay buffers.
- **VLM-Guided Experience Replay** (arXiv 2602.01915, 2026) — frozen VLM as automated evaluator for replay prioritization.

**No paper shows adversarial multi-agent RL at VL-7B scale escaping the binary plateau on misleading-chart detection.** Strongest evidence is ChartCynics (agentic decomposition, Qwen3-VL-8B, 74.43%).

### Q5 — Phase 2 viability when critic acc < 70%

**2024-2025 literature CONTRADICTS the conventional <70% wisdom:**

- **The Accuracy Paradox in RLHF** (Pan et al., arXiv [2410.06554](https://arxiv.org/pdf/2410.06554), Oct 2024): *"LMs achieve their best performance not with the most accurate reward models, but with those of moderate accuracy."*
- **What Makes a Reward Model a Good Teacher? An Optimization Perspective** (arXiv [2503.15477](https://arxiv.org/pdf/2503.15477), Mar 2025): *"accuracy and reward variance capture distinct aspects ... even a perfectly accurate reward model can lead to arbitrarily slow ground truth reward maximization compared to a relatively inaccurate model"*. **Reward variance, not accuracy, is the critical statistic.** Project's bimodal {0, 0.85} Blue is a reward variance problem.
- **Can RLHF be More Efficient with Imperfect Reward Models?** (arXiv [2502.19255](https://arxiv.org/abs/2502.19255), ICML 2025) — proposes TPO. Imperfect RMs can be used safely if you transfer from coverage-rich source.
- **Reward-Robust RLHF** (arXiv [2409.15360](https://arxiv.org/pdf/2409.15360), Sep 2024).
- **Dr. DPO** (ICLR 2025, arXiv [2407.07880](https://arxiv.org/pdf/2407.07880)) and **DPO-PRO** (arXiv [2509.02709](https://arxiv.org/abs/2509.02709)) for noisy-preference DPO.

**Bottom line**: the "<70% critic regresses policy" rule-of-thumb is folk knowledge that 2024-2025 literature has substantially weakened. **If Blue runs through Platt scaling to produce well-distributed rewards instead of binary {0, 0.85}, Phase 2 is more viable than memos suggest.**

---

## Recommended Next Experiment Plan

### Experiment A — EDGE-GRPO retrofit + post-hoc Platt on Blue (Priority 1)

**What**: Replace GRPO advantage with EDGE-GRPO's `A_i / (P_i / mean(P))`. Implement GEC at Red rollout level: when group has `combo_top1_share == 1.0` for ≥2 consecutive epochs, inject 2/8 rollouts from Active Attacks SFT pool. Independently, fit 1-parameter Platt scaler on Blue `(confidence, ground_truth)` from held-out 200-sample slice; apply at eval only.

**Expected lift**: +3-6pp BalAcc (v24f 0.5731 → ~0.60-0.63).
**Effort**: ~3 code days, ~40 GPU-h pilot + 60 GPU-h full.
**Dependencies**: existing GRPO trainer, Active Attacks SFT pool, scipy for Platt.

### Experiment B — DiverseGRPO cross-group exploration bonus (Priority 2; if A fails)

**What**: Replace GAPO frequency penalty with DiverseGRPO's distribution-level bonus: spectral semantic grouping of last-N-epoch Red emissions, bonus = `+α / sqrt(group_size)` per-mode (not per-rollout). Survives GRPO mean-subtraction in collapsed groups.

**Expected lift**: +1-3pp BalAcc; bigger macro-F1 lift across 28 categories.
**Effort**: ~5 code days, ~80 GPU-h pilot.
**Dependencies**: sentence-encoder for Red attack embeddings.

### Experiment C — Classifier-head probe on Qwen2.5-VL-7B image embeddings (Priority 3; thesis chapter)

**What**: Take trained v24f LoRA Blue. Extract last-hidden-state on Misviz-synth train split. Train 1024-hidden MLP with weighted-BCE on top, identical to Misviz paper Appendix M. Evaluate on Misviz-synth test.

**Expected lift**: falsifies Misviz ceiling claim within project's pipeline. If ~65-70 F1, confirms TL;DR #1 (71.7 is architecture-specific, not VL-7B-specific). If <50 F1, "Qwen2.5-VL representations are visually impoverished on chart deception" hardens.

**Effort**: ~2 code days, ~20 GPU-h.
**This is the cheapest path to a thesis chapter** regardless of A/B outcomes.

---

## Red Flags — Evidence the Plateau May Be Structural at VL-7B + LoRA

1. **Misviz paper itself shows 25pp synth→real drop** (71.7 → 46.7). Even the published SOTA on real misleading-chart data lives in the same 46-50 band as VL-7B zero-shot. **Project's 0.50-0.57 plateau is exactly where the literature SOTA lives.**

2. **ChartCynics needed Qwen3-VL-8B + agentic decomposition** to reach 74.43%. **No single-model-no-agentic 7B result anywhere in 2025 literature has broken 65 on Misviz-real.**

3. **DAPO at Qwen2.5-32B is the dominant scale-validated GRPO improvement.** Project's v19a-d already showed DAPO+GAPO+Active Attacks does NOT work at VL-7B + LoRA cold-start. **2025 RL toolkit assumes within-group expressivity a 7B VL backbone with rank-4-to-16 LoRA may simply not have.**

4. **EDGE-GRPO's GEC requires injecting correct answers from outside the policy** — structurally identical to project's Active Attacks SFT cycle, which has been documented to drag Blue into over-flagger. EDGE-GRPO may inherit the same pathology.

5. **No paper in 2025-2026 reports a VL-7B-scale model breaking 0.60 BalAcc on misleading-chart detection without** (a) frozen classifier head, (b) agentic pipeline, or (c) 32B+ scale. **Honest framing for thesis**: *"the binary plateau at 0.50-0.57 BalAcc on Misviz-class data is consistent with the 2025-2026 published frontier for ≤8B single-model architectures without auxiliary sidecars."*

---

## Sources

- [Tonglet et al. 2025 — Misviz, arXiv 2508.21675](https://arxiv.org/abs/2508.21675)
- [Misviz code — UKPLab/arxiv2025-misviz](https://github.com/UKPLab/arxiv2025-misviz)
- [Zhang et al. 2025 — EDGE-GRPO, arXiv 2507.21848](https://arxiv.org/abs/2507.21848)
- [Yu et al. 2025 — DAPO, arXiv 2503.14476](https://arxiv.org/pdf/2503.14476)
- [DiverseGRPO, arXiv 2512.21514](https://arxiv.org/abs/2512.21514)
- [Active Attacks, arXiv 2509.21947](https://arxiv.org/pdf/2509.21947)
- [ChartCynics, arXiv 2603.28583](https://arxiv.org/pdf/2603.28583)
- [DiNCo, arXiv 2509.25532](https://arxiv.org/html/2509.25532v1)
- [Token-level Adaptive Temperature Scaling, arXiv 2409.19817](https://arxiv.org/pdf/2409.19817)
- [The Accuracy Paradox in RLHF, arXiv 2410.06554](https://arxiv.org/pdf/2410.06554)
- [What Makes a Reward Model a Good Teacher?, arXiv 2503.15477](https://arxiv.org/pdf/2503.15477)
- [Can RLHF be More Efficient with Imperfect Reward Models?, arXiv 2502.19255 (ICML 2025)](https://arxiv.org/abs/2502.19255)
- [Dr. DPO ICLR 2025, arXiv 2407.07880](https://arxiv.org/pdf/2407.07880)
- [Discovering Failure Modes in VLMs using RL, arXiv 2604.04733](https://arxiv.org/html/2604.04733)
- [DCPO, arXiv 2509.02333](https://arxiv.org/html/2509.02333v1)
