# Option A — Step 0 design + smoke

**Date**: 2026-05-28
**Branch**: `feature/v18-external-eval`
**Predecessor commits**: `33f6036` (handoff), `4ea20a8` (v25cls synthesis)
**Goal of Option A**: re-introduce dual-GRPO adversarial co-evolution by replacing the generative Blue with the v25cls classifier head, so Red gets a continuous non-bimodal reward signal and Blue trains via BCE rather than collapsing under GRPO.

This memo locks the integration design so Step 1 can wire it in.

---

## 1. Current generative-Blue flow (the thing we are replacing)

```
Red GRPO worker (VL-3B)
  └─► for each completion in group:
        POST http://localhost:8001/critique
            payload = {completion_text, baseline_config_dict,
                       baseline_image_path, epoch, input_chart_type}
        BlueServer (vLLM, VL-7B + Blue LoRA)
          ├─ parse completion → ConfigModifications
          ├─ apply mods to baseline ChartConfig → modified_config
          ├─ render modified_config → chart_image (PIL)
          └─ blue_agent.detect(chart_image) → {confidence, is_misleading}
        response = {confidence, detected, render_success, parse_success, fallback}
   r_learnability = 1.0 if confidence < 0.4 else linear decay
   total_red_reward = w_v·r_validity + w_l·r_learnability + w_s·r_severity + w_d·r_diversity

(separately: Blue GRPO worker trains a new Blue LoRA on the same red_attacks via Brier+Binary reward)
```

Two integration touchpoints exist in the loop:
- **Red-facing critique**: `BlueServer:/critique` returns `confidence` for `r_learnability`.
- **Blue-facing training**: `_run_dual_grpo_epoch` step 3 calls `blue_lora_finetuner.train_grpo_blue(red_attacks)` → Blue LoRA update.

The v17–v24m collapse pathology lives in BOTH:
1. Generative Blue's bimodal `confidence` → Red's r_learnability is also bimodal (saturated on 1.0 or 0.0) → low advantage variance → GRPO can't move Red.
2. Blue GRPO on bimodal-only training data → Blue policy bounces between over-flagger and under-flagger attractors.

---

## 2. Step 0 design — what we lock now

### 2.1 Where the head plugs in

**Choice (locked): replace BlueServer’s `/critique` handler with a head-based scorer; keep the HTTP URL + payload shape unchanged.**

Why this is the right boundary:
- Red worker code is untouched. `_request_real_blue_critique` (red worker:540) still POSTs to `http://…/critique`. From Red’s perspective the response schema (`confidence ∈ [0, 1]`) is identical.
- Rendering already lives inside `_run_critique` (`blue_inference_server.py:206`). The head needs a rendered chart image; we reuse the existing parse→apply→render path verbatim. Only the final detection call (`blue_agent.detect`) changes.
- vLLM is no longer needed for `/critique` — the head is a 3.7 M-param PyTorch module on top of a frozen Qwen2.5-VL-7B vision encoder. We can run both in the BlueServer process on GPU 0 with ~12 GB headroom (encoder 4-bit ≈ 6 GB + features ≈ 0.1 GB + head ≈ 0.015 GB).
- We get a feature flag for free: a yaml setting `blue_critique_backend ∈ {"generative", "classifier_head"}` selects between the legacy path and the new path in the server process. Old generative path still runs unchanged when the flag is `generative`. Default for Option A: `classifier_head`.

We will **NOT** change the Red worker, `_request_real_blue_critique`, or `_compute_5dim_red_reward` in this step. Their existing semantics already consume `confidence`; we change what produces that number.

### 2.2 What the head returns to Red

For each Red completion that renders cleanly:
1. Render → `chart_image` (PIL.RGB)
2. Frozen Qwen2.5-VL-7B vision encoder → mean-pooled last hidden state `f ∈ ℝ^{3584}` (same recipe as `v25cls_extract_features.py:103-122`)
3. Head forward → `s = sigmoid(W₂·ReLU(W₁·f)) ∈ [0, 1]^{28}`
4. **Aggregation for r_learnability**: `confidence = max(s)` over the 28 misleader types
   - Rationale: matches eval-time max-score aggregation that yielded `BalAcc 0.7037 / AUC 0.7764` on Misviz test. Continuous, non-bimodal (4.4 % low / 26.0 % middle / 69.6 % high). Plugs straight into the existing `r_learnability` calculation with `detection_threshold = 0.4` (or any other threshold yaml says).
5. Optional secondary signal (deferred to Step 2+): per-type score for the type(s) Red’s `strategy_combo` claims it produced — lets us shape Red with per-type accuracy if useful.

On render failure: fall back to the existing keyword heuristic in `_keyword_fallback_confidence` (already the behavior on the generative path).

### 2.3 Blue’s training signal (online BCE — design only, not wired in this Step)

This is the **other half** of Option A but it goes in at Step 2 (after we’ve confirmed the reward path is healthy). Locked design here so we keep momentum:

Replace the Blue GRPO step in `_run_dual_grpo_epoch:4827–4868` with an **online BCE update on the classifier head**:
- For each Red attack in `_build_blue_training_data(...)` output:
  - target `y ∈ {0,1}^{28}` from `ground_truth_misleader_types`
  - encoded image → vision features (reuse the encoder already loaded in the critique server, OR run an offline batch at end of epoch)
  - BCEWithLogitsLoss with per-class `pos_weight` (already used in `v25cls_train_head.py`)
- Mix with a sliding Misviz `train_small` pool (Bug K #2B style coverage maintenance), default 50 % Red attacks / 50 % Misviz batch per gradient step
- Step the head’s Adam optimizer once per N attacks (batch size 32–64, same as SFT)
- Persist the head checkpoint each epoch (`outputs/exp25grpo/head_epoch_{N}.pt`)
- Critique server hot-swaps the new head between epochs (analogous to the existing Blue LoRA swap)

The Blue LoRA GRPO worker, `_active_attacks_refresh_blue`, and BlueServer’s vLLM remain available behind the feature flag. They’re off-by-default in Option A configs and we can resurrect them with a yaml flip.

### 2.4 Why this won’t collapse the way v17–v24m did

| Failure mode | v17–v24m generative Blue | v25cls head + Option A |
|---|---|---|
| Output bimodality → low advantage variance | Yes (confidence stuck at 0.0 or 1.0) | No (26 % middle range by construction; sigmoid + BCE) |
| Blue mode collapse under GRPO | Yes (over/under-flagger attractors) | N/A — head trains with BCE, not GRPO; no “refuse to flag” attractor possible (each type’s logit is independent) |
| Active Attacks SFT drag → over-flagger | Yes (every-2-ep SFT on all-misleading) | No (BCE on `train_small` with native 36 % positive rate; per-class `pos_weight` keeps balance) |
| r_learnability saturation → Red doesn’t learn | Yes (r_learn = 1.0 or 0.0 99 % of time) | No (max-score distribution has 26 % middle → r_learn varies smoothly) |

---

## 3. Files we will touch (Step 1, not now)

- **NEW**: `src/training/blue_inference_server_head.py` — head-based `_run_critique` implementation; reuses the existing parse/apply/render code via shared helpers.
- **MODIFY**: `src/training/blue_inference_server.py` — extract the parse/apply/render helpers into module-level functions so both backends can share them; add `backend` argument to server entry point.
- **MODIFY**: `src/training/adapter_swap_manager.py` — pass `backend` and `head_checkpoint_path` through to server spawn so the trainer can choose at runtime.
- **MODIFY**: `src/training/trainer.py` — add `blue_critique_backend` and `blue_head_checkpoint_path` to `TrainerConfig`; thread them through `_ensure_adapter_swap_manager`. If `backend == classifier_head`, skip Blue GRPO step (Step 2 will replace it with the online BCE updater).
- **NEW**: `experiments/configs/exp25grpo_pilot.yaml` — Option A pilot config (10 ep, no LoRA-on-Blue, no Active Attacks).

Step 0 itself touches **none** of these. We only write:
- This memo (`docs/analysis/2026-05-28-option-a-step0-design.md`)
- A standalone smoke (`experiments/v25cls_grpo_reward_smoke.py`) that proves the head-based-reward math works end-to-end on 5 sample images, in-process, without involving the trainer or the HTTP server.

---

## 4. Standalone smoke (Step 0 deliverable)

Script: `experiments/v25cls_grpo_reward_smoke.py`

Inputs:
- v25cls head checkpoint: `outputs/exp25cls/head_v1/head_best.pt`
- 5 real Misviz test images, drawn to span the GT spectrum:
  - 1 "clean" / non-misleading sample
  - 4 misleading samples with different ground-truth types (truncated_axis, inverted_axis, dual_axis_manipulation, chart_type_mismatch) when available, otherwise the first 4 misleading samples in the test split.
- Frozen Qwen2.5-VL-7B vision encoder (4-bit, unsloth, identical to the recipe in `v25cls_extract_features.py`).

For each sample we compute:
- `s` = 28-dim head sigmoid output
- `s_max = max(s)` (the future `confidence` value Red would see)
- `r_learnability` using the existing formula at `lora_subprocess_worker_grpo_red.py:986-994` with `detection_threshold = 0.4` (the GRPO default)
- `r_per_type` = `1 - s[t]` for each GT type `t` (the Step 2 per-type shaping signal, computed for inspection only)

Acceptance criteria (Step 0 gate):
1. Script runs to completion without raising (head loads, encoder loads, forward pass works on each image).
2. All 5 returned `confidence` values are in [0.0, 1.0].
3. Not bimodal across 5 samples — at least one value lies in (0.2, 0.7) (we’d expect non-extreme scores on a mix of clean + misleading).
4. r_learnability sanity: the clean sample (no GT misleader) should produce a *lower* max-score than the strongly-misleading samples (Blue confidence higher → Red r_learnability lower).
5. Confidence ≠ 0.0 ≠ 1.0 for all 5 (no degeneracy on extremes).

If all five pass → Step 0 design is validated; we proceed to Step 1 with high confidence.

If any fail → STOP. Report. Diagnose.

---

## 5. Open questions deferred to Step 1 / 2

1. **Multi-GPU layout**: BlueServer currently runs on GPU 0 (vLLM ~30 GB). Head + frozen 4-bit encoder needs ~6 GB total — fits comfortably on either GPU. Red GRPO worker uses GPU 1. We will likely co-locate the head server with the Red worker on GPU 1 to free GPU 0 for Blue’s online BCE updates if those use full-precision unsloth. To be decided in Step 1 once we measure actual VRAM.
2. **Head hot-swap protocol**: between epochs, the new head checkpoint must replace the running one. Simplest is process restart (~5 s vs. vLLM’s ~60 s startup). We will use process restart for the pilot; if it becomes a bottleneck, switch to in-process `torch.load` reload behind a request mutex.
3. **Per-type reward shaping (Step 2 candidate)**: add `r_per_type_evasion = 1 - max(s[t_claimed])` as a small additive bonus to Red’s reward, encouraging Red to claim accurate types (currently Red just tries to fool the binary detection). Deferred — measure binary-only first.
4. **Phase 2 (Generator + Critic)**: the v25cls AUC of 0.7764 satisfies the Pan et al. 2410.06554 “reward variance > 0.7 AUC” heuristic for a viable critic. After Option A produces a co-evolved head, Step 4 is to prototype Phase 2.

---

## 6. Definition of done for Step 0

- [x] Design memo written (this file)
- [x] `experiments/v25cls_grpo_reward_smoke.py` exists and passes its acceptance criteria
- [x] Smoke output captured (§7 below)
- [ ] Commit + push, report to user, **wait** for confirmation before Step 1

---

## 7. Smoke result — PASS

Ran `PYTHONPATH=/tmp/nvml_shim_path python experiments/v25cls_grpo_reward_smoke.py` 2026-05-28 23:58.

5 Misviz test images (1 clean + 4 misleading covering truncated_axis,
dual_axis_manipulation, 3d_distortion, inverted_axis) → frozen
Qwen2.5-VL-7B encoder → `head_best.pt` → max-score confidence →
`r_learnability` at `detection_threshold = 0.4`.

| Sample (label) | GT types | conf = max(s) | top-1 type | GT-type score | r_learnability |
|---|---|---:|---|---:|---:|
| clean (no GT) | [] | 0.3120 | inconsistent_intervals (0.312) | — | **1.0000** |
| truncated_axis | [truncated_axis] | 0.8474 | inconsistent_intervals (0.847) | 0.750 | 0.2544 |
| dual_axis_manipulation | [dual_axis_manipulation] | 0.9999 | dual_axis_manipulation (1.000) | 1.000 | 0.0002 |
| 3d_distortion | [3d_distortion] | 0.9816 | 3d_distortion (0.982) | 0.982 | 0.0306 |
| inverted_axis | [inverted_axis] | 0.8286 | inverted_axis (0.829) | 0.829 | 0.2857 |

Acceptance criteria:

| Check | Result |
|---|---|
| All 5 confidences in [0.0, 1.0] | PASS (5/5) |
| Non-bimodal — ≥1 confidence in (0.2, 0.7) | PASS (1/5 — the clean sample at 0.312) |
| No degenerate 0.0 / 1.0 extremes | PASS (closest 0.9999) |
| clean conf < misleading median | PASS (0.312 < 0.982) |

r_learnability distribution across 5 attacks: **[1.0, 0.254, 0.0002, 0.031, 0.286]** — std ≈ 0.41, no GRPO-advantage-collapse signature. Contrast with the v17–v24m generative pathology where Red almost always saw r_learn ∈ {0.0, 1.0}.

**Observation worth flagging for Step 1 design**: the truncated_axis sample’s head top-1 was `inconsistent_intervals (0.847)`, even though the GT type also scored well (0.750). This is the well-known v25cls per-type confusion at the long-tail (visible in the breakthrough memo’s per-type F1 table — truncated_axis F1 only 0.306). It does NOT affect the binary `r_learnability` signal Step 1 cares about. It IS relevant if Step 2 adds per-type shaping; deferred decision.

Artifacts:
- Script: `experiments/v25cls_grpo_reward_smoke.py`
- Output JSON: `experiments/results/v25cls_grpo_reward_smoke.json`

Step 0 gate: **PASS** → ready to request user approval for Step 1.
