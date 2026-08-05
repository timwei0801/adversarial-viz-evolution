# Option A — Step 3 design: LoRA-finetune the vision encoder top layers

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Predecessor**: Step 2-B regression
([2026-05-29-option-a-step2b-result.md](2026-05-29-option-a-step2b-result.md))
proved the bottleneck is the **frozen 4-bit Qwen2.5-VL-7B encoder's
representation**, not the optimisation budget. User authorised Option A
(encoder unfreezing), gradual variant: **做法1 = LoRA on the vision tower top
(low-risk, reversible)** first. This memo locks the design for 做法1 only.

---

## 1. Hypothesis

Unfreezing the vision encoder top (via LoRA) lets the "eyes" adapt *how they
look at charts* to the deception-detection task, yielding more discriminative
features than the frozen encoder — pushing **model-only BalAcc past 0.65 / AUC
past 0.78 without re-triggering bimodality**.

## 2. The engineering pivot: cache → live forward

v25cls is currently **feature-cache** mode: `v25cls_extract_features.py` runs the
frozen encoder once per image (`Describe this chart.` →
`model(..., output_hidden_states=True)` → `hidden_states[-1].mean(dim=1)`,
hidden_dim=3584 = the **LM decoder's last hidden state**, not a pure ViT output),
caches to `data/v25cls_features_*.pt`; `v25cls_train_head.py` then trains the head
on the cache (seconds/epoch).

**Touching the encoder invalidates the cache.** Step 3 moves training to **live
forward + joint backprop**:

```
image → processor("Describe this chart.", img)            # SAME recipe as extract
      → (4-bit encoder + vision LoRA)                      # base frozen, LoRA trainable
      → model(..., output_hidden_states=True)
      → hidden_states[-1]               (B, seq, 3584)
      → masked-mean over real tokens    (B, 3584) float32  # = batch-1 naive mean
      → MisleaderClassifierHead.forward_logits             # warm-started from head_best.pt
      → (B, 28) logits
      → BCEWithLogitsLoss(pos_weight)
      → backward  →  updates vision-LoRA AND head on one graph
```

Gradients flow head → pooled feature → **through the frozen LM decoder** → vision
LoRA → vision tower. (The decoder weights stay frozen but still pass gradient.)
The comment "language decoder discarded" in the handoff is imprecise — the
feature *is* the decoder's last hidden state — but the LoRA placement
(`finetune_language_layers=False`) is correct: we only *train* the vision tower.

### 2.1 Input-space compatibility (critical for warm-start)

The head warm-start (`head_best.pt`) is only valid if live features live in the
same space as the cached ones. Therefore the live path must replicate the
extraction recipe **exactly**:
- Same model: `unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit`, 4-bit,
  `use_gradient_checkpointing="unsloth"`.
- Same prompt + chat template (`add_generation_prompt=True`).
- **Full-resolution images, no thumbnail/resize** (extract did NOT cap; the SFT
  vision worker's 1024 cap is irrelevant here).
- `hidden_states[-1]`, mean over the sequence.
- **Masked mean** = `(h*mask).sum(1)/mask.sum(1)`. For batch=1 (how extract ran)
  this equals the naive `.mean(dim=1)`; the mask only matters for batched
  training and excludes padding, so per-sample features are identical.
- A fresh PEFT LoRA has `lora_B` zero-init → **at epoch 0 the LoRA delta is 0 →
  live features == frozen cache** → epoch-0 val BalAcc must reproduce the
  head_best val BalAcc (0.6293). This is micro-pilot gate ④ and the recipe check.

## 3. LoRA + head hyper-parameters

Reuse `lora_subprocess_worker_vision.py`'s loader
(`FastVisionModel.from_pretrained` → `get_peft_model` → `for_training`); do NOT
hand-craft `target_modules` (Unsloth's regex handles it). Replace its SFT/LM
objective with the custom BCE-on-head loop above.

| knob | value | rationale |
|---|---|---|
| `finetune_vision_layers` | **True** | this is the whole point |
| `finetune_language_layers` | **False** | only train the eyes; decoder frozen |
| `finetune_attention_modules` | True | Unsloth default coverage |
| `finetune_mlp_modules` | True | Unsloth default coverage |
| LoRA `r` / `alpha` / `dropout` | **8 / 16 / 0.0** | conservative start (anti-bimodal rule 4) |
| **vision LoRA lr** | **1e-5** | one order below head lr — gentle on the eyes (anti-bimodal rule 1) |
| head lr | 1e-4 | head was trained at 1e-3; lower it for joint stability |
| weight_decay | 1e-4 | same as head training |
| optimizer | AdamW, 2 param groups (LoRA @1e-5, head @1e-4) | |
| grad clip | 1.0 | stability |
| batch / grad-accum | 2 / 4 (effective 8) | live 7B fwd+bwd, full-res → small batch |

## 4. Data recipe (pure Misviz, variable isolated)

- **Train**: Misviz-synth `train_small` (5522, 61.5% positive), full set. Same
  manifest read + `EXTERNAL_MISLEADER_MAP` + dedupe as extract.
- **No Red attacks / no dual-GRPO this step** — isolate "does moving the eyes
  help model-only BalAcc?" before adding adversarial signal (anti-bimodal rule 2:
  the Misviz anchor is not cut — it is the *only* training signal here).
- **pos_weight**: `clamp(neg/pos, 1, 50)` per class, computed from train_small
  labels (identical to `v25cls_train_head.compute_pos_weights`).
- **Val (model selection)**: live forward on a deterministic `val`-split subset
  (default 512 of 1858) each epoch — must be live (cached val is frozen-encoder,
  stale once LoRA moves).
- **Test (final)**: re-extract all 2343 `test` features with the trained LoRA
  encoder, then run the **unchanged** `v25cls_eval.py` → keeps the canonical
  metric code + comparability with the 0.6249/0.7037/0.7764 baseline.

## 5. Anti-bimodal monitoring + abort (lessons from Step 2-B)

Per-epoch, on the val subset, log: **BalAcc@0.5, AUC, Youden J, recall, FPR, and
`mid_frac`** (= fraction of max-scores in [0.2, 0.7)). v25cls baseline mid_frac ≈
0.26–0.34.

**Hard abort conditions** (stop the run, keep checkpoints, diagnose):
- any epoch `mid_frac < 0.10` → bimodality relapsing.
- val BalAcc drops materially below baseline (< 0.60) for ≥2 consecutive epochs.

Best checkpoint = max val BalAcc **among epochs with mid_frac ≥ 0.15**.

## 6. Expected cost

- VRAM: 4-bit 7B + vision LoRA + grad-checkpointing + small batch, full-res charts
  → estimate 20–40 GB. GPU0 (Blackwell, 97 GB, 47 free) is the safer default for
  full-res; GPU1 (48 GB) is the fallback. **Micro-pilot measures actual.**
- Time: was seconds/epoch (cache). Live 7B fwd+bwd over 5522 images → expect tens
  of minutes/epoch. **Micro-pilot (500 imgs, 2–3 ep) calibrates steps/s**; if a
  full epoch would exceed ~45 min I will subsample train_small and/or cap epochs,
  and document.

## 7. Deliverables + gates

- Script: `experiments/v25cls_train_vlora.py` (`--mode train` / `--mode extract`).
- Micro-pilot gates (all must pass before full run): ① live fwd + joint backprop
  runs ② VRAM fits ③ vision-LoRA grad_norm > 0 ④ epoch-0 val BalAcc ≈ 0.629
  (warm-start + recipe correct) ⑤ mid_frac not collapsed.
- **PASS**: model-only BalAcc@best-Youden ≥ 0.65 **and** AUC ≥ 0.78 **and**
  mid_frac ≥ 0.15.
- **PARTIAL**: BalAcc/AUC improved over baseline but gate missed, mid_frac healthy
  → report, let user decide whether to try 做法2 (raw top-layer unfreeze).
- **FAIL**: mid_frac < 0.10 (bimodal relapse) or BalAcc below baseline → stop,
  recommend abandoning A and going to Phase 2 (B). **Do NOT auto-escalate to
  做法2** — that is riskier and needs explicit user authorisation.

## 8. Constraints (from handoff)

Only encoder-LoRA + head; pure Misviz; no Red/dual-GRPO. Head warm-started from
`head_best.pt`. vision LoRA lr 1e-5, Misviz anchor uncut, per-epoch mid_frac
watch — the three anti-bimodal rules are non-negotiable. Reuse the worker's LoRA
loader. Stop on any micro-pilot gate fail; stop + report on bimodal relapse or
regression — never auto-jump to 做法2.
