# v24f + v24g final synthesis — Bug I/J/K narrative

**Date**: 2026-05-27
**Status**: Stage A complete; Stage B FAILED its 0.60 gate; project best = **v24f, BalAcc 0.5731**.

## TL;DR — three-bug cascade

| Bug | Found in | Mechanism | Result |
|---|---|---|---|
| **I** | v24e collapse | SFT trains on `BLUE_USER_PROMPT` (single-stage); eval uses `VISUAL_ANALYSIS_PROMPT` + `REASONING_PROMPT` (two-stage). LoRA never sees eval prompts → under-flagger collapse | v24f's dual-format SFT fixes; **BalAcc 0.5010 → 0.5731** (full n=2343) |
| **J** | v24g epoch 2 trajectory | `_active_attacks_refresh_blue` in trainer.py used the SAME single-stage `BLUE_USER_PROMPT` schema, re-introducing Bug I every 2 epochs | Fixed via dual-format Active Attacks SFT (a136b12) — schema preserved |
| **K** | v24g-ep0 quick eval | Even with Bug I+J fixed, Red's GRPO attacks are **all misleading** by construction. Blue GRPO's reward on this all-positive distribution + Active Attacks' all-misleading SFT labels pull Blue into the over-flagger attractor | **Architectural** — not patchable without changing the training-data distribution or the policy head |

## Adapter table (Misviz-synth eval)

| Adapter | n | BalAcc | Youden J | Recall | FPR | Mode | Notes |
|---|---:|---:|---:|---:|---:|---|---|
| **blue-v24f** | 2343 | **0.5731** | **0.1461** | 0.4367 | 0.2906 | conservative | Pure SFT, dual-format. Bug I fix. **Project best.** |
| blue-v24a | 2343 | 0.5599 | 0.1198 | ~0.66 | ~0.54 | over-flagger | Previous best, broken pipeline. |
| blue-v19d-s42 | 2343 | 0.5563 | 0.1126 | ~0.65 | ~0.54 | over-flagger | W1 best. |
| blue-v24e | 2343 | 0.5010 | 0.0020 | 0.0013 | ~0.0 | under-flagger | Bug I discovered. |
| blue-v24g-ep0 | 200 | 0.3844 | -0.2312 | 0.6438 | 0.8750 | over-flagger | After 1 ep Blue GRPO. |
| blue-v24g-ep7 | 200 | 0.4906 | -0.019 | 0.9812 | 1.0000 | over-flagger | After 7 ep + 3 Active Attacks. |
| blue-v24g-final | 200 | 0.4969 | -0.006 | 0.9938 | 1.0000 | over-flagger | 10 ep + 4 Active Attacks. Full eval running. |

Quick (n=200) → Full (n=2343) calibration: v24f's quick was 0.6219 / full 0.5731 (-5pp from positive sample skew in quick subset). v24g full eval expected similar 0.46-0.50 range.

## Stage outcomes vs handoff success criteria

| Criterion | Target | Result | Status |
|---|---|---|---|
| A. Stage B GRPO BalAcc ≥ 0.60 | 0.60 | v24g best ≤ 0.50 | ❌ FAIL |
| B. Stage C linter ≥ 0.65 | 0.65 | N/A — Misviz extraction has no ChartConfig | ❌ blocked |
| C. Stage E classifier ≥ 0.65 + F1 ≥ 0.25 | 0.65 / 0.25 | Not attempted (2-3 wk scope) | ⏸ deferred |
| D. Document negative result | clean story | Three-bug cascade narrative ready | ✅ DONE |

## What worked (committed)

1. **Bug I dual-format SFT** (commit f86e21c)
   * `experiments/build_blue_misviz_sft_v3.py` — each Misviz record emitted twice (vision_analyzer + reasoner schemas)
   * `data/blue_misviz_synth_sft_v3.jsonl` — 5000 records
   * `experiments/run_blue_sft_coldstart.py` — already supported the format
   * Result: **BalAcc 0.5010 → 0.5731 on n=2343** — first adapter to escape the 0.50-0.56 ceiling

2. **Tier 2 reward fixes** (commit f86e21c)
   * Empty/malformed Red mods → r_validity 0.5 → 0.3 (strict ordering vs 1-of-many rejected)
   * r_diversity now gated on render_success (no farming on unrenderable completions)
   * 68 reward tests still pass

3. **ChartConfig linter** (commit f86e21c)
   * `src/agents/blue_agent/chartconfig_linter.py` — Misviz 6-rule port
   * 17 unit tests pass
   * Useful for: Red-side training gates + Phase 2 generator critic
   * NOT useful for Misviz-eval-direct (no ChartConfig in our extraction)

4. **LoRA subprocess timeout 7200 → 14400** (commit d9980f6)
   * 5000-record × 2-epoch SFT exceeded 2h; bumped to 4h.

5. **Bug J dual-format Active Attacks SFT** (commit a136b12)
   * `_active_attacks_refresh_blue` now emits two records per attack (Format A + Format B)
   * Mirrors v24f's v3 builder logic
   * Schema fidelity preserved through Active Attacks refreshes
   * BUT: Bug K (label imbalance) still drives over-flagger collapse independently.

## What failed (negative result)

**Stage B (exp24g) GRPO on top of v24f SFT** — well-instrumented failure:

* Blue accuracy trajectory: 1.000 (ep0) → 0.875 (ep1) → [GRPO failed] → 0.875 (ep3) → 0.750 (ep4) → ... → 0.750 (ep6) → 0.875 (ep7) → [GRPO failed] (ep8-9). On TRAINING distribution looked fine.
* Misviz eval trajectory: v24f 0.5731 → v24g-ep0 0.3844 → v24g-ep7 0.4906 → v24g-final 0.4969. All variants collapsed to over-flagger (TN=0).
* Root cause **Bug K** (label imbalance): Red's attacks are all misleading. Blue's GRPO reward + Active Attacks SFT both train Blue on this all-positive distribution. Even with `blue_mix_chartqa_ratio=0.25 + htp_ratio=0.15` (40% real samples mixed in), the bias toward "predict misleading" wins.
* This is consistent with the v22 final synthesis memo's "two-attractor structural ceiling" finding: pure SFT can sit at conservative TPR/FPR; pure RL drags into over-flagger. The combination didn't escape either attractor.

## Engineering side-effects (worth keeping)

* NVML driver mismatch causes intermittent Blue GRPO subprocess failures (memory documented). 4 of 10 epochs failed; Active Attacks SFT was the calibration anchor for those epochs. The TRAINER's resilience to these failures is good code health.
* exp24h yaml prepared (Active Attacks disabled variant) but NOT executed — given ep0 already showed collapse after 1 epoch of GRPO-only, exp24h would just confirm the same failure pattern.

## Path forward (handoff for next session if user wants to continue)

### If goal is hitting BalAcc ≥ 0.60-0.65

* **Stage E (multi-label classifier head)** — 2-3 weeks, architectural change. Per Misviz paper Qwen2.5-VL-7B with 28-way sigmoid head: F1 41.8 → 71.7 (+30pp).
* Add **valid charts** to Red's training rollouts (require Red to emit `is_misleading=False` half the time, render them, train Blue on the mix). This addresses Bug K at the data layer.
* Lower Blue GRPO `learning_rate` from 1e-4 to 5e-6 — minimize drift per epoch. Untested.

### If accepting v24f as project final

* v24f is a defensible thesis result: BalAcc 0.5731 / J 0.1461 with bug-forensics narrative (Bug I → fix → improvement; Bug J → fix → schema preserved; Bug K → architectural limit identified).
* Write Phase 2 generator using v24f as the critic.
* Phase 2 with v24f's J=0.146 critic is borderline per the RLHF RM literature minimum (J ≥ 0); proceed cautiously and treat critic confidence as soft signal.

## Files touched in this session

```
NEW   experiments/build_blue_misviz_sft_v3.py
NEW   experiments/configs/exp24g_grpo_on_sft.yaml
NEW   experiments/configs/exp24h_no_active_attacks.yaml          (unused — kept for future ref)
NEW   data/blue_misviz_synth_sft_v3.jsonl
NEW   src/agents/blue_agent/chartconfig_linter.py
NEW   tests/agents/test_chartconfig_linter.py                    (17 tests)
NEW   docs/analysis/2026-05-27-stages-a-c-progress.md
NEW   docs/analysis/2026-05-27-v24f-quick-eval-breakthrough.md
NEW   docs/analysis/2026-05-27-v24f-v24g-final-synthesis.md      (this file)

MOD   src/training/trainer.py                                    (blue_coldstart_adapter_path + Bug J dual-format Active Attacks)
MOD   src/training/lora_subprocess_worker_grpo_red.py            (A4a validity floor + A4b diversity gate)
MOD   src/training/lora_finetuner.py                             (timeout 7200 → 14400)
MOD   experiments/exp7_vl7b_adversarial.py                       (blue_coldstart_adapter_path yaml bridge)

Commits: f86e21c (Stage A+C) + d9980f6 (timeout) + a136b12 (Bug J fix)
```
