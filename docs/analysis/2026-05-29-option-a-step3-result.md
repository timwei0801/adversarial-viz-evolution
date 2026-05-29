# Option A — Step 3 result: vision-encoder LoRA (做法1) — **STRONG PASS**

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Design**: [2026-05-29-option-a-step3-design.md](2026-05-29-option-a-step3-design.md)
**Script**: [experiments/v25cls_train_vlora.py](../../experiments/v25cls_train_vlora.py) (commit `4c52f39`)

---

## TL;DR

**PASS on all three gate conditions. Unfreezing the vision encoder via LoRA
breaks the frozen-encoder representational ceiling that Step 2 / Step 2-B were
stuck at.**

Canonical Misviz test (n=2343), model-only, epoch-8 best checkpoint:

| gate | required | result | |
|---|---|---|---|
| best-Youden BalAcc | ≥ 0.65 | **0.7223** | ✓ (+1.9pp over prior model-only ceiling 0.7037) |
| AUC | ≥ 0.78 | **0.8007** | ✓ (+2.6pp over baseline 0.7764) |
| mid_frac | ≥ 0.15 | **0.264** | ✓ (no bimodal relapse) |

This is the **mirror image of Step 2-B**: there, pushing the *head* harder
(frozen encoder) collapsed AUC 0.767→0.668 and forgot 6/10 types. Here, moving
the *encoder* gently (vision LoRA, lr 1e-5) *raised* AUC 0.775→0.801, raised
best-Youden BalAcc, and improved per-type F1 broadly with **no type collapsing**.
Confirms the Step 2-B diagnosis: the bottleneck was the frozen encoder's
representation, and LoRA-finetuning the eyes addresses it.

**做法1 succeeded → 做法2 (raw top-layer unfreeze) is NOT needed.** Pausing for
user decision on the next step (fusion / dual-GRPO re-attach / Phase 2).

---

## 1. Setup

Moved v25cls off the feature-cache path to **live encoder forward + vision-tower
LoRA + warm-started head, trained jointly** (image → 4-bit Qwen2.5-VL-7B encoder +
vision LoRA → `hidden_states[-1]` masked-mean → head → BCEWithLogitsLoss →
backprop updates LoRA **and** head). See design memo §2.

- LoRA: r=8, alpha=16, dropout=0, `finetune_vision_layers=True`,
  `finetune_language_layers=False` (5.58M trainable params, 320 tensors).
- vision LoRA lr **1e-5**, head lr 1e-4, AdamW wd 1e-4, grad-clip 1.0.
- Data: **pure Misviz-synth train_small (5522)**, no Red / no dual-GRPO (variable
  isolated). pos_weight `clamp(neg/pos,1,50)` (== `v25cls_train_head`).
- Head warm-started from `head_best.pt` (the v25cls B2 head).
- 8 epochs, seed 42, batch 1 × grad-accum 8, **gradient checkpointing OFF**
  (required — see §2), bf16 autocast. ~44 min/epoch (ep8 94 min from GPU0
  contention), ~6.5h total. No abort, mid_frac healthy throughout.

## 2. Three bugs found+fixed in the micro-pilot (engineering contributions)

The micro-pilot was decisive — it caught three issues *before* the full run; each
would have silently wasted hours or corrupted the result:

1. **Manifest is class-ordered → first-N subset is all-positive.** `val[:512]`
   was 100% positive (FPR=0, BalAcc 0.975 — meaningless for selection). Fixed:
   train/val capping uses a deterministic **random** sample
   (`random.Random(seed).sample`), preserving class balance. (The adversarial
   code-review missed this; the cached-baseline computation surfaced it.)
2. **bf16 dtype mismatch** (`mat1 float != mat2 BFloat16` at the vision merger).
   The vision-LoRA adapters compute in fp32 and promote intermediate vision
   activations to fp32, colliding with the bf16 base merger weights. Fixed by
   running the encoder forward under **bf16 autocast** — which is also how
   Unsloth's SFTTrainer runs it (the custom loop had dropped the trainer's
   autocast).
3. **Gradient checkpointing detaches `output_hidden_states` → `lora_gn=0`.**
   THE critical one. Under Unsloth grad-checkpointing the decoder forward runs in
   `no_grad`, so the hidden states returned by `output_hidden_states=True` are
   **detached**. The head still trained (its weights only need the input as a
   constant → `head_gn>0`) but **no gradient reached the vision LoRA** — i.e. it
   silently degenerated to Step 2 (head-only). Disabling checkpointing
   (`--no-grad-ckpt`) restored `lora_gn=2.92`. (A forward hook would NOT help —
   the module forward itself runs in no_grad under checkpointing.)

**Warm-start parity validated**: at epoch 0 (LoRA delta=0, lora_B zero-init) the
live path reproduced the cached baseline on the seed-42 val-512 subset almost
exactly — BalAcc 0.6270 vs cached 0.6285, **recall 0.951 vs 0.954, FPR 0.697 vs
0.697 (exact)**, mid_frac 0.246 vs 0.248 — proving the masked-mean recipe ==
cached batch-1 plain-mean and the head warm-start is in the right feature space.

## 3. Per-epoch trajectory (val-512 subset, for model selection)

| ep | BalAcc@0.5 | AUC | bestJ BalAcc | mid_frac | recall | FPR | lora_gn |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (warm) | 0.6270 | 0.7645 | — | 0.246 | 0.951 | 0.697 | — |
| 1 | 0.6231 | 0.7411 | 0.6663 | 0.236 | 0.925 | 0.679 | 2.84 |
| 2 | 0.6578 | 0.7872 | 0.7147 | 0.242 | 0.934 | 0.618 | 3.06 |
| 3 | 0.6592 | 0.7793 | 0.7110 | 0.246 | 0.937 | 0.618 | 3.32 |
| 4 | 0.6322 | 0.7879 | 0.7099 | 0.215 | 0.925 | 0.661 | 2.82 |
| 5 | 0.6684 | 0.7776 | 0.6999 | 0.234 | 0.931 | 0.594 | 2.66 |
| 6 | 0.6587 | 0.7982 | 0.7266 | 0.260 | 0.899 | 0.582 | 2.62 |
| 7 | 0.6412 | 0.7878 | 0.7106 | 0.193 | 0.931 | 0.648 | 2.55 |
| **8** | **0.7031** | **0.8031** | 0.7185 | **0.264** | 0.879 | **0.473** | 2.95 |

ep1 dipped (the encoder perturbing), then climbed and held. AUC rose above the
warm-start baseline from ep2 onward. FPR fell 0.697→0.473 while recall stayed
high → more discriminating, not just shifted. mid_frac never approached the 0.10
abort line. Best = ep8 (selected by val BalAcc among mid_frac≥0.15 epochs). Val
AUC (0.8031) and test AUC (0.8007, §4) agree closely → the val-based selection
was sound.

## 4. Canonical test eval (n=2343) — three-way

The **frozen-autocast control** (original `head_best` on test features re-extracted
through the *frozen* base under the same autocast path) isolates the LoRA effect
from autocast numerics: it reproduces the cached baseline to within 0.3pp, so the
LoRA model's gains are real, not an artefact of the live pipeline.

| metric | cached baseline | frozen-autocast control | **LoRA ep8** | Δ (LoRA − control) |
|---|---:|---:|---:|---:|
| BalAcc @ thr 0.5 | 0.6249 | 0.6225 | **0.6820** | **+0.0595** |
| Youden J @ 0.5 | +0.2498 | +0.2451 | +0.3640 | +0.1189 |
| **best-Youden BalAcc** | 0.7037 | 0.7017 | **0.7223** | **+0.0206** |
| best-Youden J | +0.4075 | +0.4034 | +0.4446 | +0.0412 |
| best-Youden thr | 0.8234 | 0.8117 | 0.8283 | — |
| **AUC** | 0.7764 | 0.7746 | **0.8007** | **+0.0261** |
| recall @0.5 | 0.947 | 0.950 | 0.878 | −0.072 |
| FPR @0.5 | ~0.70 | 0.705 | **0.514** | −0.191 |
| mid_frac | 0.260 | 0.263 | 0.264 | +0.001 |

Control ≈ cached baseline on every metric (Δ ≤ 0.3pp) → autocast is negligible.
The LoRA model improves AUC, best-Youden BalAcc, and the @0.5 operating point
(FPR down 19pp at similar-or-better discrimination). mid_frac stable (no bimodal
relapse).

### 4.1 Per-type F1 (test, thr 0.5) — broad improvement, none collapsed

| type | control | **LoRA ep8** | Δ |
|---|---:|---:|---:|
| 3d_distortion | 0.983 | **1.000** | +0.017 |
| dual_axis_manipulation | 0.952 | 0.952 | 0.000 |
| non_linear_scale | 0.735 | **0.797** | +0.062 |
| chart_type_mismatch | 0.738 | 0.729 | −0.009 |
| inverted_axis | 0.632 | **0.714** | +0.082 |
| binning_manipulation | 0.624 | **0.668** | +0.044 |
| misrepresentation | 0.574 | **0.648** | +0.074 |
| aggregation_deception | 0.584 | **0.608** | +0.024 |
| inconsistent_intervals | 0.537 | 0.520 | −0.017 |
| truncated_axis | 0.339 | **0.444** | +0.105 |

8/10 types improved (several substantially), 2 essentially flat/−1pp, **none
collapsed** — the structural opposite of Step 2-B (which forgot 6/10 types to
recall ≈ 0). The encoder learned genuinely more discriminative chart features.

## 5. Verdict

**STRONG PASS** (做法1). All three gate conditions met:
best-Youden BalAcc 0.7223 ≥ 0.65, AUC 0.8007 ≥ 0.78, mid_frac 0.264 ≥ 0.15.
New model-only ceiling: best-Youden BalAcc 0.7037 → **0.7223**, AUC 0.776 → 0.801.

## 6. Next steps (for user decision — NOT auto-executed)

做法2 (raw top-layer unfreeze) is **off the table** — 做法1 already cleared the
gate. Options to discuss:

- **A. Re-fuse with the 11-rule linter.** The prior fusion ceiling (BalAcc
  **0.8120**) used the *frozen* head. The improved LoRA head (AUC 0.776→0.801,
  per-type F1 broadly up) may raise the fused ceiling further. Cheap to test
  (the eval JSON is phase_d-compatible). *Likely highest-value next step.*
- **B. Re-attach to dual-GRPO** (Option A Step 1/2 path) with this LoRA encoder +
  head as the now-stronger critic, and let Red co-evolve against it.
- **C. Proceed to Phase 2** with the improved critic.

## 6a. Option A executed — fusion with the 11-rule linter (NEW PROJECT CEILING)

Per the user's choice (A), re-ran the post-hoc fusion
([run_full_fusion_ablation.py](../../experiments/run_full_fusion_ablation.py):
`norm(calib_conf) + norm(n_detected) + 11-rule linter_flag`, threshold-swept for
best Youden) on the improved LoRA head, vs the frozen v25cls head (autocast
control), vs the historic cached `head_best`:

| head (n=2343) | Base | Linter alone | B∪L | Calib-RS | **Fused (Calib+Linter)** |
|---|---:|---:|---:|---:|---:|
| head_best (cached — historic) | 0.6249 | 0.8091 | 0.6343 | 0.7242 | 0.8255 / +0.651 |
| frozen head (autocast control) | 0.6225 | 0.8091 | 0.6320 | 0.7221 | 0.8238 / +0.648 |
| **LoRA ep8** | 0.6820 | 0.8091 | **0.7051** | 0.7394 | **0.8328 / +0.666** |

- Historic ceiling (0.8255) reproduced **exactly**; autocast control matches within
  0.17pp → the comparison is clean.
- **LoRA head fused = 0.8328 BalAcc / Youden J +0.666 — new project ceiling
  (+0.73pp over the prior 0.8255).**
- The lift is modest because the fused score is **linter-dominated** (linter alone
  = 0.8091, deterministic + adapter-independent). But the better head adds genuine,
  consistent value at *every* fusion stage: **B∪L +7.1pp** (0.6343→0.7051),
  Calib-RS +1.5pp, fused +0.73pp. The big B∪L jump shows the LoRA head's binary
  predictions are now much more complementary to the linter (it catches semantic
  misleaders the metadata linter can't see).
- Net Step-3 story: the vision-LoRA improves **both** the standalone critic
  (best-Youden 0.7037→0.7223, AUC 0.776→0.801) **and** the fused ceiling
  (0.8255→0.8328) — well above the project's 0.65 target and the Misviz paper's
  0.749 standalone-linter baseline.

## 7. Artifacts

- LoRA adapter + head: `outputs/exp25cls_vlora/epoch_best/` (→ epoch_8;
  `lora_adapter/`, `head.pt`), per-epoch dirs `epoch_1..8`, `history.json`.
- LoRA test features: `data/v25cls_features_test_vlora_ep8.pt`.
- Canonical eval (phase_d-compatible): `experiments/results/phase_d_v25cls_vlora/eval_lora_ep8.json`.
- Frozen-autocast control eval: `/tmp/eval_frozenautocast.json`.
- Training log: `/tmp/vlora_full.log`.

## 8. Status

**STRONG PASS — frozen-encoder ceiling broken (model-only) AND fused ceiling
raised.** Step 3: model-only best-Youden BalAcc 0.7037→0.7223, AUC 0.776→0.801,
mid_frac healthy. Option A (fusion, §6a): fused ceiling 0.8255→**0.8328** / J
+0.666. 做法2 not needed. Pausing for user decision on §6 B (dual-GRPO re-attach)
/ C (Phase 2) — or stop and write up, since the 0.65 target is exceeded by 18pp.
