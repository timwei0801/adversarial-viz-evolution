# Option B-online Step 1 — design: open Blue online learning, Red frozen

**Date**: 2026-05-30
**Branch**: `feature/v18-external-eval`
**Predecessor**: Option B frozen-critic (healthy co-evolution,
[2026-05-29-option-b-vloracritic-result.md](2026-05-29-option-b-vloracritic-result.md));
Step 3 vision-LoRA STRONG PASS (model-only best-Youden 0.7223 / AUC 0.8007).

Goal: the first rung of staged two-sided co-evolution — **only Blue learns online,
Red is frozen** — to test whether Blue can learn against a fixed adversary
*without regressing, relapsing to bimodal, or forgetting*. Direct successor to the
Step 2/2-B failures; difference = full guards + this time the **vision-LoRA updates
online too** (Step 3 proved the encoder is the effective lever).

---

## 1. What updates, what's frozen

- **Blue (critic) — ONLINE**: each dual-GRPO epoch, after the Red phase, run one
  BCE step that updates **head + vision-LoRA jointly** on (Red attacks + Misviz
  anchor), live-forward through the encoder, then hot-swap in place.
- **Red — FROZEN**: cold-start Red from SFT (`red_coldstart_sft_path`) on epoch 0,
  then keep generating attacks from that fixed adapter every epoch — never chain to
  the GRPO-updated adapter (the "等效" freeze; see §4).

## 2. The joint online step (key difference vs Step 2)

Step 2 extracted Red features in `no_grad` (head-only) and anchored with **cached
frozen-encoder** features. To move the vision-LoRA, the step must forward Red AND
Misviz **images live, with grad** (no gradient-checkpointing + bf16 autocast — the
Step-3 fix: under Unsloth grad-ckpt `output_hidden_states` is detached →
`lora_gn=0`). Cached Misviz features are stale once the encoder moves, so the
anchor must be live **images**.

New `HeadInferenceServer.train_step_joint_live(image_records, vision_lr, head_lr,
weight_decay)`:
1. `FastVisionModel.for_training(model, use_gradient_checkpointing=False)`; set
   LoRA params `requires_grad=True` (they're frozen after inference-load).
2. Lazily build a persistent AdamW over [LoRA @ vision_lr, head @ head_lr].
3. For each image (batch 1, autocast bf16): encoder forward
   (`output_hidden_states`) → masked-mean of `hidden_states[-1]` →
   `head.forward_logits` → accumulate `BCEWithLogitsLoss(pos_weight)`.
4. backward → clip → `optim.step()` → zero. Record loss, `lora_grad_norm`,
   `head_grad_norm`.
5. `FastVisionModel.for_inference(model)` so the next epoch's `/critique` is clean.
   The in-place LoRA+head update is live for the next Red phase (hot-swap, no
   server restart).

One BCE step per epoch (faithful to Step 2's contract → clean comparison).
**Caveat (documented honestly):** 10 epochs × 1 step = ~10 LoRA gradient steps —
a tiny budget; the most likely outcome is **STALL** (stable, guards hold, little
movement). That is an accepted result per the gate (§6).

Trainer side (`_train_head_step_online`, new `train_vision_lora` branch):
- Red records via `_build_head_red_targets` (image_path + gt_types).
- Misviz anchor: sample `ceil(ratio × n_red)` **image** records from a
  manifest-built `train_small` image pool (new `_load_head_train_image_pool`,
  reuses `v25cls_extract_features` manifest + `EXTERNAL_MISLEADER_MAP`). ratio ≥ 1.
- Build per-image 28-d targets via `MisleaderClassifierHead.build_targets`.
- `pos_weight` from the Misviz pool labels (clamp(neg/pos,1,50)), as Step 3.
- Call `train_step_joint_live`; save LoRA adapter + head per epoch.

## 3. The three guards (non-negotiable)

| Guard | Rule | Abort/stop condition |
|---|---|---|
| 1 — anti-forget | Misviz anchor ratio **≥ 1.0** (enforced; config < 1.0 → error). vision LoRA lr **1e-5**, head lr **≤ 1e-4** (NOT Step 2-B's 5e-4). | n/a (preventive) |
| 2 — anti-bimodal | per-epoch live quick-eval `mid_frac` | any epoch `mid_frac < 0.15` → **abort**, report |
| 3 — anti-regress | per-epoch live quick-eval AUC / BalAcc / best-Youden | AUC < 0.8007 (Step-3 baseline) **and** still falling for **3 consecutive** epochs → **abort**, report |

Guard wiring: the online step's live quick-eval (Misviz `test` subset, ~256, live
forward) returns `{balacc, auc, best_balacc, mid_frac}`. These attach to
`epoch_results`; `_train_phase1` keeps an AUC history and, right after
`_run_dual_grpo_epoch` (trainer.py:1535), checks the guards and `break`s on abort.
Fallback: the frozen Step-3 ep8 checkpoint is retained — if online never beats it,
the clean conclusion is "online still unviable, frozen is the ceiling."

## 4. Red-freeze mechanism (the "等效")

dual_grpo asserts `enable_red_lora_finetune=True` and runs a Red GRPO step every
epoch (no per-epoch gate); cold-start and GRPO share `red_lora.learning_rate`, so
lr=0 can't separate them, and there's no config to load a pre-trained Red adapter.
Clean low-risk freeze: a new `red_freeze: true` flag that **gates the
`_red_grpo_last_adapter_path` chain** — after the Red phase's `train_grpo`, when
frozen, do NOT advance the prior-adapter pointer, so `_resolve_prior_adapter("red")`
keeps returning the cold-start adapter. Red therefore generates every epoch from
the same fixed, SFT-cold-started adapter. (The GRPO subprocess still runs and its
output adapter is simply ignored — wasteful by ~30s/epoch but zero mutation risk;
a micro-pilot asserts Red adapter delta = 0 across epochs.)

The SFT-cold-started Red is a competent fixed opponent (Option B showed high combo
diversity from epoch 0). Using it (rather than hacking in the Option-B GRPO'd
adapter, which has no load path) keeps the wiring clean and is a faithful "fixed
Red opponent."

## 5. Config (`exp25grpo_bonline_step1_pilot.yaml`, from the frozen-critic yaml)

- `blue_head_train_online: true`; new `blue_head_train_vision_lora_online: true`.
- `blue_head_checkpoint_path` → `outputs/exp25cls_vlora/epoch_best/head.pt`;
  `blue_head_encoder_adapter_path` → `…/epoch_best/lora_adapter`.
- `blue_head_lr: 1.0e-4` (head); new `blue_head_vision_lora_lr: 1.0e-5`.
- `blue_head_misviz_mix_ratio: 1.0` (anchor; **< 1.0 rejected**).
- `blue_skip_training: true` (no generative Blue GRPO; head path).
- `red_freeze: true`; `red_coldstart_sft_path` kept (competent fixed Red).
- Guards: `blue_head_mid_frac_abort: 0.15`, `blue_head_auc_baseline: 0.8007`,
  `blue_head_auc_regress_patience: 3`.
- Active Attacks OFF. 10 epochs, seed 42.

## 6. Gates

- **PASS**: best-Youden ≥ 0.7223 AND AUC ≥ 0.8007, mid_frac ≥ 0.15 throughout →
  online Blue works (first time). Report; user decides Step 2 (release Red).
- **STALL**: no regression but no gain (≈ Step-3 baseline) → online stabilises but
  can't add. Acceptable; report.
- **FAIL/REGRESS**: AUC below baseline + falling, or mid_frac < 0.15 → confirms
  Step 2/2-B "online Blue unviable, frozen is the ceiling" (a clean thesis result).
  Stop, report, **do not hand-tune to rescue**.

## 7. Pre-flight + micro-pilot gates (before the full run)

pytest (test_v14_grpo / test_v15_phase2 / test_classifier_head); runtime
`create_trainer_config` assert of `blue_head_train_online`,
`blue_head_train_vision_lora_online`, `blue_head_misviz_mix_ratio ≥ 1.0`,
`red_freeze`. 2-3 epoch micro-pilot asserting ① joint online step runs ②
`lora_gn > 0` (eyes really update — no grad-ckpt-detach repeat) ③ Red adapter
delta = 0 (frozen) ④ mid_frac not collapsed. Any fail → stop + diagnose.

## 8. Constraints

Anchor ≥ 1:1, lr 1e-5, mid_frac<0.15 → stop; Red must be frozen; micro-pilot gate
fail → stop; FAIL → do not hand-tune (online-unviable is a valid result).
