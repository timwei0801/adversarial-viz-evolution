# Root-Cause Audit Report: Why Blue's Binary BalAcc Doesn't Improve Through RL Training

**Auditor**: read-only static analysis subagent
**Scope**: Phase 1 dual-GRPO training loop, Blue critic stack, Red attack policy
**State as of**: 2026-05-28, v24m commit `72b569c`

---

## 1. TL;DR — top 5 structural reasons RL training cannot push Blue past 0.57

1. **AND-gate pipeline blocks reasoner-stage gradient flow.** `BlueAgent._aggregate_results` in `src/agents/blue_agent/agent.py:1546` calls the reasoner ONLY when `unique_issues` (from vision_analyzer) is non-empty. If vision_analyzer returns empty `issues_found`, the eval pipeline returns `is_misleading=False, confidence=0.0` and the reasoner is never consulted. The Blue GRPO step trains BOTH stages independently (`dual_format=True`, `lora_subprocess_worker_grpo_blue.py:639`) on the SAME image with the SAME label — but the reward does not model the AND-gate, so there is no gradient teaching Blue "even when vision sees nothing, reason about it." Training therefore optimises two stages that are evaluated as a serial AND, and the dominant failure mode at eval (vision returns empty) is unaddressed at training time.

2. **Bimodal SFT confidences pre-bake the binary collapse.** `experiments/build_blue_misviz_sft_v3.py:291-293` clamps Format B confidence to `[0.85, 0.95]` for misleading and `[0.05, 0.15]` for valid. The gap `(0.15, 0.85)` is **never trained**. v24f's SFT cold-start is the parent of every adapter since; the resulting LoRA cannot emit calibrated mid-range confidences, so the calibration term `r_cal = 1 − Brier` collapses to a 2-mode distribution and the binary decision at confidence_threshold=0.5 is determined by which mode the LoRA picks, not by image content.

3. **Red has zero per-type incentive — it converges to the easiest-to-evade attack.** `_compute_5dim_red_reward` (`lora_subprocess_worker_grpo_red.py:986-994`) rewards Red maximally for ANY attack with `blue_conf < detection_threshold=0.4`, regardless of attack type. There is no per-type weighting, no Misviz-coverage objective, no incentive to attack the specific categories Blue still mis-detects. Combined with GRPO's group-relative advantage collapsing on identical-reward groups (documented in `project_exp19d_pilot_result.md`), Red mode-collapses to a small attack pattern set, and Blue then over-fits to that synthetic surface. The eval task uses 21+ Misviz categories Red never explored.

4. **Reward signal does not match the binary decision rule.** Blue reward (`src/training/blue_reward.py:382-387`) is `w_cal·r_cal + w_bin·r_class + w_asym·r_asym + w_aux·r_aux` with locked weights 0.30/0.30/0.25/0.15. Yet eval BalAcc is computed from `is_misleading = max(confidences) ≥ 0.5` over `issues_found`. The `r_aux = main_issues_hit_rate` term rewards Blue for hitting GT misleader types — but eval doesn't care about hit-rate, only the binary `is_misleading` flag. So 60% of the reward (`w_cal + w_aux + w_asym/2 = 0.575` excluding strictly-binary correctness) is spent on proxies that the eval metric throws away.

5. **Active Attacks SFT was the load-bearing piece keeping Blue from drifting to {0,0} or {1,1}.** With it disabled (v24l→v24m), pure-GRPO walks Blue to the under-flagger attractor: recall 0.064 → 0.000 over 10 additional epochs (`docs/analysis/2026-05-28-v24m-full-eval-result.md:36-39`). Active Attacks injected hard labels every 2 epochs as cross-entropy supervision; without it the GRPO advantage signal is ALL gradient, and GRPO + asymmetric class weight + 50/50 forced batch is structurally insufficient to maintain Blue's calibration. The user's "can the loop keep evolving?" intuition is correct: it cannot — Active Attacks was a per-2-epoch retraining hand-on-the-wheel, not a self-evolving signal.

---

## 2. Per-Focus Findings

### Focus A — Dual-GRPO loop mechanics

**Loop**: `src/training/trainer.py:4669` `_run_dual_grpo_epoch` runs strictly sequential 5 steps (Red phase → BlueServer stop → Blue phase → BlueServer start → metric aggregation).

**Red → Blue signal flow**: Red worker emits `per_completion_attacks`. `_build_blue_training_data` (`trainer.py:3769`) re-classifies via `NoveltyClassifier._classify_single` from the field signatures Red used — NOT from visual ground-truth. Render mismatches go undetected at the gradient level.

**Blue gradient signal**: GRPO advantage normalisation `(r − μ_group) / σ_group` collapses when 8/8 rollouts emit the same prediction (σ → 0 → gradient → 0). This is the v19d pathology. v18.1 NGRPO + RAE flags exist (`worker_grpo_blue.py:725-757`) but disabled in v24l/m configs.

**v24l→v24m trajectory**: recall 0.064 → 0.000. Forced 50/50 batch + v24f cold-start that over-emits "valid" + collapsed-group near-zero updates = gradient vacuum.

**Active Attacks structural purpose**: every 2 epochs runs SFT (cross-entropy) on Red attacks + Misviz valid pool. **Supervised, not RL** — bypasses advantage-collapse. Disabling it removes the only signal that survives GRPO collapse. **No replacement mechanism exists.**

### Focus B — AND-gate pipeline as a learning blocker

**The AND-gate** (`agent.py:329-376`):
1. Vision → fills `all_issues`
2. Reasoner invoked ONLY IF `unique_issues` non-empty (`agent.py:1546`)
3. If vision returns empty → `is_misleading = (0.0 ≥ 0.5) = False`

**GRPO training signal**: `build_blue_dataset(dual_format=True)` emits TWO records per attack — Format A (vision prompt) and Format B (reasoner prompt). Both trained independently against the same marginal `gt_label`. Format B is fed a SYNTHESISED `visual_findings` text (`worker_grpo_blue.py:316-346`) that ALWAYS lists the gt misleader types — i.e. Format B is trained on the optimistic case where vision already saw the issues. **At eval, when vision is wrong (empty), the reasoner — trained on gt-leaked visual_findings — never gets to compensate.**

The training pipeline does NOT model `is_misleading = (vision_analyzer_nonempty) AND (reasoner_says_yes)`. This is the structural blocker for "evolve through training."

### Focus C — Red attack diversity / saturation

`_compute_5dim_red_reward` (`worker_grpo_red.py:890`) gives Red **1.0** whenever `blue_conf < detection_threshold=0.4`. **No per-type weighting, no coverage bonus.** `r_diversity` gates on a single Red-emitted `novelty_claim` field.

v17 DIVER and v19b GAPO provide weak diversity pressure; all pilots failed. Red converges to ~2-3 attack signatures per epoch, but eval has 21+ Misviz categories. OOD gap is inherent.

### Focus D — LoRA rank / capacity ceiling

**Verdict**: NOT the ceiling for v24l/m. `lora_subprocess_worker_grpo_common.py:159-170` uses `PeftModel.from_pretrained`, which preserves the prior adapter's rank — `lora_r/alpha` params are IGNORED when warm-starting. v24l/m run GRPO with r=16 (inherited from v24f SFT). Capacity is there; gradient signal is what's missing.

### Focus E — Reward shaping bugs that suppress learning

**Bug M asymmetric penalty**: wrong predictions get `r_asymmetric = −0.5 × class_weight`. For misleading samples (class_weight=2.0), spread is 3.0; for valid (class_weight=1.0), spread is 1.5. **Asymmetric 2:1 misleading-vs-valid penalty bias.** Combined with v24f SFT starting point (over-emits valid), Active Attacks counter-balanced; disabling AA → under-flagger drift.

**Forced batch gate** (`trainer.py:3939-3987`): bypasses balancing when `total < 4`. With degenerate-filter dropping Red attacks, this can trigger.

**No other Bug I/J/L prompt-mismatch instances found**.

### Focus F — Phase 2 viability

Phase 2 code exists (`trainer.py:6085 _train_phase2`, `phase2_*.py`). **But every v24 yaml has `phase2_epochs: 0`. Phase 2 never run in v24.**

Per `project_v22_pivot_plan.md`: RM accuracy <65% will REGRESS the policy. Blue's best is 0.5731 → below threshold by 8pp. **Phase 2 with current Blue would actively harm the Generator.**

Additional blocker: AND-gate means Phase 2 inherits the same vision-blind-spot — Generator gets no useful gradient when vision returns empty.

### Focus G — SFT cold-start data quality

`build_blue_misviz_sft_v3.py:291-293`:
- Format B: confidence ∈ U(0.85, 0.95) if misleading, U(0.05, 0.15) if valid
- Format A: issues_found.confidence ∈ U(0.75, 0.9)

**The (0.15, 0.75) confidence range is never represented in training data.** Blue's LoRA learns to emit only those two narrow modes. The binary decision at 0.5 threshold is determined by which mode the LoRA picks, not by image-conditioned probability. This is **mechanistically why fused calibration requires an external rescore** — Blue's raw confidence cannot do calibrated ranking.

**What would unlock continuous confidences**: SFT records with borderline-case examples at `confidence ∈ U(0.3, 0.7)` and ambiguity-aware explanations.

---

## 3. Architecture verdict

**The current code path is NOT capable, in principle, of evolving Blue past ~0.57 binary BalAcc through RL training alone.** Five layered blockers stack:

1. **AND-gate** at inference means policy that matters is `vision_∧_reasoner`, but training trains them as independent marginals.
2. **SFT confidences are bimodal** — the policy class GRPO can reach from this initialisation cannot emit calibrated mid-range probabilities.
3. **Red has no per-type coverage incentive** → ~3 attack patterns → Blue trained on OOD-narrow distribution.
4. **GRPO advantage degenerates on collapsed groups** at VL-7B scale; Active Attacks SFT was the only signal that survived, and it isn't part of the GRPO gradient.
5. **Reward weights mismatch the eval metric**: 57.5% of mass on calibration/aux/asymmetric proxies; only 30% directly trains the binary boundary.

The 0.50-0.57 plateau is the equilibrium of these five forces. Adding RL epochs walks Blue between over-flagger and under-flagger attractors — exactly what 13 adapters show.

**Phase 2 with current Blue is structurally unsafe.** The user's two stated goals — (a) Blue evolves through training, (b) loop keeps evolving — are both blocked by the same defect: the eval pipeline is a non-differentiable AND of two LoRAs trained as independent marginals.

---

## 4. Brief for literature-searching agent

The Blue critic for misleading-chart detection plateaus at binary BalAcc 0.50-0.57 across 13 RL-trained LoRA adapters (Qwen2.5-VL-7B base, r=16 LoRA, GRPO + Active Attacks SFT). The bottleneck is NOT the GRPO algorithm — it is that:

1. **Eval pipeline is a serial AND of two LLM stages trained as independent marginals.** Find literature on training composite/pipelined policies where eval is non-differentiable AND/OR composition. Keywords: pipeline RL, hierarchical credit assignment, composite reward, deferred-decision MDPs.

2. **SFT cold-start uses bimodal hard-label confidences** ∈ {[0.05,0.15], [0.85,0.95]}; LoRA cannot emit mid-range probabilities even with continuous reward at GRPO time. Find literature on de-biasing bimodal LoRA toward continuous outputs — temperature at SFT? Mixup soft labels? Iterative confidence broadening?

3. **Red's reward has no per-type coverage incentive** → ~3 attack signatures → OOD-narrow training distribution. Find literature on attacker-side coverage objectives in adversarial training — count-based exploration, set-cover objectives, type-aware reward shaping.

Each finding should ideally come with a code-level intervention achievable in <2 weeks at VL-7B scale.
