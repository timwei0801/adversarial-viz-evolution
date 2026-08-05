# Handoff — Option A: GRPO retrofit on top of v25cls classifier head

**For**: Next Claude Code session (continuing from v25cls breakthrough)
**Branch**: `feature/v18-external-eval`
**Latest commit**: `4ea20a8` (synthesis memo)
**Working dir**: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
**Python**: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`
**NVML shim**: `PYTHONPATH=/tmp/nvml_shim_path` required for all vLLM / training launches
**Date prepared**: 2026-05-28

---

## 0. Identity and constraint (READ FIRST)

You are continuing a thesis project on **adversarial chart-misleader detection**. The project trains a Red agent (generates misleading charts) and a Blue agent (detects them) in a dual-GRPO loop. After 26 ablation adapters (v17–v24m) Blue was stuck at binary BalAcc 0.50–0.57 on Misviz-synth test. Today (2026-05-28) we identified the root cause as a *generative-JSON pipeline* limit and replaced Blue with a **classifier head on a frozen vision encoder** — that broke the ceiling.

The user has decided to proceed with **Option A**: integrate the new classifier-head Blue back into the dual-GRPO training loop so adversarial co-evolution actually works through training (not just post-hoc fusion).

Constraints:
1. Do NOT touch git `main`. Work on `feature/v18-external-eval`.
2. Commit at every Step boundary. Push after each commit.
3. STOP and report at each gate. Do not self-progress without user confirmation when a Step says "report and wait".
4. NVML/PyTorch C++ crashes in Blue GRPO subprocess happen 10-40% of epochs at this scale — the trainer is resilient but expect them.
5. If you discover an architectural blocker (something you genuinely cannot fix without redesigning), STOP and report. Do not silently patch.
6. The user explicitly said earlier: "**不用管時間、token，做到最好最完整**" — favor thoroughness over speed.

---

## 1. The story so far (essential context)

### Pre-2026-05-28 state

13 generative LoRA adapters from v17 through v24m all clustered at binary BalAcc 0.50–0.57 on Misviz-synth test (n=2343). Best model-only result was v24f at 0.5731 / Youden J +0.146. Best fused result (Blue + 11-rule axis_data linter post-hoc) was 0.8120 / J +0.624.

Two parallel diagnosis agents (audit + literature) converged on the same root cause:
- Blue's eval is an AND-gate (`vision_analyzer` finds issues → `reasoner` confirms). The two stages are trained as independent marginals, but at eval the AND-gate kills any "vision says nothing" case before the reasoner can correct it.
- SFT data uses hard-coded confidences ∈ {[0.05, 0.15], [0.85, 0.95]}. The middle (0.15, 0.75) is never trained. The LoRA cannot emit calibrated mid-range probabilities → GRPO advantage degenerates on the bimodal output → gradient vacuum → policy walks between over-flagger and under-flagger attractors.
- Literature finding (Agent 2): the published Misviz-paper "ceiling" of F1 0.717 is NOT a Qwen2.5-VL-7B + LoRA result. It's TinyChart + TAPAS + **frozen MLP classifier head**. On real-data it drops to 0.467 (sim-to-real). No 2025-2026 paper has broken 0.60 on real Misviz with a 7B single-model generative architecture.

### What we tried first (failed)

**Plan B** (v25f): generative 28-dim dense score prompt. Built SFT data with 30% borderline cases, trained 2 epochs. Still bimodal at inference — the model learned `{0.093 default, occasional 0.7}`. Same structural problem, different peak positions. Validation: see `docs/analysis/2026-05-28-v25cls-breakthrough.md` and the `experiments/v25_verify_confidence_dist.py` run output. **Pivoted away.**

### What worked (Plan B2 — v25cls classifier head)

Replaced the generative head entirely with:
```
Qwen2.5-VL-7B Vision Encoder (frozen, 4-bit)
  → mean-pooled last hidden state (B, 3584)
  → Linear(3584 → 1024) → ReLU → Dropout(0.1)
  → Linear(1024 → 28) → Sigmoid (per-class independent)
```

Training: BCEWithLogitsLoss with per-class pos_weight (handles class imbalance), AdamW 1e-3 cosine-annealed over 15 epochs, batch 64. Vision encoder NOT trained — only the 3.7M head params. Trains in ~7 seconds on cached features.

Feature extraction (one-time): Misviz-synth `train_small` (5522), `val` (1858), `test` (2343). Total ~70 min on GPU0.

### v25cls results (Misviz test n=2343, 63.7% positive ratio)

| Mode | v24f best generative | v25cls (NEW) |
|---|---:|---:|
| Binary @ threshold 0.5 | 0.5731 / J +0.146 | **0.6249 / J +0.250** |
| Binary @ best Youden threshold | — | **0.7037 / J +0.408** |
| Calib-rescore (no linter) | 0.5994 / J +0.199 | **0.7242 / J +0.448** |
| Calib + 11-rule linter fusion | 0.8120 / J +0.624 | **🏆 0.8255 / J +0.651** |

Per-type F1 (n_pos ≥ 50 in test):
- 3d_distortion: **0.991**
- dual_axis_manipulation: **0.952**
- non_linear_scale: 0.739
- chart_type_mismatch: 0.738
- inverted_axis: 0.645
- binning_manipulation: 0.624
- aggregation_deception: 0.589
- misrepresentation: 0.574
- inconsistent_intervals: 0.542
- truncated_axis: 0.306

**9/28 categories now F1 > 0.5**. v24f had ~0 on all of them.

Confidence distribution (max-score per sample):
- low (<0.2): 4.4% — middle [0.2, 0.7): **26.0%** — high (≥0.7): 69.6%
- mean 0.759, std 0.231, AUC 0.7764
- **Not bimodal.** v24f and v25f were.

This is the first project version where the **model itself** reaches above 0.60 binary BalAcc on canonical test — without any linter, fusion, or post-hoc trick.

---

## 2. Your task — Option A: GRPO retrofit

### The high-level question

Plan B2 trained the head supervised on Misviz-synth ground-truth labels. The Red agent was not involved. The user's original project goal was adversarial **co-evolution**: Red attacks → Blue catches → both improve through training. Option A reconnects the dual-GRPO Phase 1 loop using v25cls Blue.

### Critical architectural question to design carefully

GRPO is a policy-gradient method for language-model rollouts. **The classifier head is deterministic** (forward pass, no sampling). You cannot run GRPO on it directly. So the integration design has options:

**Design 1 — Red-side GRPO only**: Red still does GRPO (it's an LM generating attack JSON configs). Blue is the classifier head, trained via supervised BCE on Red's attack images + their GT misleader-type labels. Blue's per-type scores serve as Red's reward (continuous signal, non-bimodal → no advantage collapse).
- Pros: clean, no advantage collapse on Blue side; Red gets high-variance reward.
- Cons: Blue's improvement is bound by what Red shows it (no Misviz GT outside Red's distribution).

**Design 2 — Hybrid**: same as 1 but Blue also continues to see Misviz-synth labeled data each "active attacks" cycle (preserves coverage of misleader types Red doesn't explore).
- Pros: solves Design 1's coverage gap.
- Cons: mixes RL+SFT signals; need to balance.

**Design 3 — Blue full unfreezing (not B2)**: unfreeze vision encoder, LoRA-tune it via Blue GRPO. Re-introduces the bimodal-collapse risk. Probably wrong choice.

**Recommended starting point: Design 1.** It's the minimal change that delivers the co-evolution goal. Design 2 is a fallback if Red's distribution proves too narrow.

### What "Blue's reward to Red" should be

For each Red-generated attack image with claimed misleader type `t`:
1. Extract vision features (frozen encoder forward).
2. Forward through v25cls head → 28-dim per-type score vector `s`.
3. Red's reward: 1 − `s[t]` (the head's probability that this attack is the type Red claims). Higher when Blue fails to detect.
4. Optional shaping: also penalize Red for off-target detections (other types fire above 0.5), per the existing 5-dim Red reward (`r_validity`, `r_diversity`, etc.) in `lora_subprocess_worker_grpo_red.py:890`.

Continuous head output → Red rollouts get continuous reward → GRPO advantage variance > 0 → gradient flows (the v19a–d collapse pathology should disappear).

### What "Red's data to Blue" should be

Every Red attack image comes with (a) a claimed/intended misleader type from Red's strategy combo, (b) the resulting rendered image. Use this as a streaming (image, target_label) pair for online BCE training of the head, mixed with an Active Attacks pool of recent Misviz-synth labeled samples (for type-coverage maintenance).

### Why this might actually work this time

Earlier dual-GRPO (v9–v24m) failed because:
1. Blue's generative output was bimodal → no reward variance → no learning.
2. Active Attacks was the only thing keeping Blue from collapsing.
3. Once Active Attacks was disabled (v24l/m), Blue collapsed to under-flagger.

With classifier head:
- (1) is gone: head output is continuous and non-bimodal by construction.
- (2) is no longer load-bearing: head trains directly with BCE gradients, doesn't rely on rare diverse rollouts.
- (3) cannot happen: head doesn't have a "say no" attractor; it scores each type independently.

---

## 3. Steps to follow (gates at each)

Each Step ends with a report. Wait for user confirmation before the next Step.

### Step 0 — design lock + smoke (≤ 2 hours)

1. Read the existing dual-GRPO loop: `src/training/trainer.py` (`_run_dual_grpo_epoch` around line 4669, `_build_blue_training_data` line 3769, `_active_attacks_refresh_blue` line 4117).
2. Decide which integration point the classifier head replaces. The natural location: `lora_subprocess_worker_grpo_blue.py`'s reward path (`reward_fn` at line ~410). Instead of the generative Blue scoring Red's attacks via JSON, the worker invokes the head on the attack image's vision features.
3. Write a **standalone smoke test**: feed 5 dummy "Red attack" images through the v25cls head and produce a reward number per attack. Confirm the math works.
4. **Do NOT modify trainer.py yet.** The smoke is just to validate the reward computation in isolation.
5. Report: design doc (3–5 paragraphs) + smoke result. **Stop. Wait for user.**

### Step 1 — single-epoch integration smoke (≤ 4 hours)

1. Implement the head-based reward in the Blue GRPO worker. Keep a feature flag (e.g. `--blue-mode classifier_head`) so the old generative path is still selectable.
2. Run **one** dual-GRPO epoch with: Red GRPO + head-based Blue reward.
3. Confirm: trainer didn't crash, NVML behaved (might have transient crashes — that's expected), Red rollout reward distribution is non-degenerate.
4. Do NOT train Blue head in this Step. Just measure that Red gets a non-collapsed reward signal.
5. Report: epoch log + Red reward stats. **Stop. Wait.**

### Step 2 — 10-epoch pilot (≤ 6 hours)

1. Enable head training (online BCE on Red attacks + Misviz Active Attacks pool).
2. Run 10 epochs of the full loop.
3. After each epoch, evaluate the **current head** on a small Misviz test subset (n=200 quick) to track BalAcc trajectory.
4. Save head checkpoint each epoch.
5. Report: BalAcc curve + per-type F1 deltas + Red attack-mode-collapse check. **Stop. Wait.**

Gates for Step 2:
- If pilot crashes at epoch ≤ 3 with a non-NVML error: stop, report.
- If pilot final epoch BalAcc < v25cls SFT baseline (0.6249 @ thr 0.5): GRPO is hurting — stop, report, discuss.
- If pilot final epoch BalAcc ≥ 0.65 model-only: PASS, proceed.

### Step 3 — full 30-epoch eval (if Step 2 passes)

1. Run 30 epochs with the best-perfomring config from Step 2.
2. Full Misviz test eval (n=2343) at end.
3. Apply fusion ablation (`experiments/run_full_fusion_ablation.py`) to compare against v24f and v25cls SFT-only.
4. Report: final BalAcc + fusion table + per-type F1 + Red attack diversity (combo top-1 share, etc.).

### Step 4 — Phase 2 viability check (stretch)

If Step 3 model-only BalAcc ≥ 0.70 stably for ≥ 5 epochs: the head is now Phase-2-viable per Pan et al. arXiv 2410.06554 (reward variance > accuracy). Optional: prototype a tiny Phase 2 run with the head as critic.

---

## 4. File inventory

### v25cls infrastructure (already exists, don't recreate)

| Path | Purpose |
|---|---|
| `src/agents/blue_agent/classifier_head.py` | 28-way sigmoid head module (3.7M params) |
| `src/agents/blue_agent/v25_prompts.py` | V25 prompt module (used by Plan B, not B2 directly; keep for reference) |
| `tests/agents/test_classifier_head.py` | 18 unit tests, all passing |
| `experiments/v25cls_extract_features.py` | Feature cache builder |
| `experiments/v25cls_train_head.py` | SFT-only head training |
| `experiments/v25cls_eval.py` | Misviz test eval, outputs phase_d-compatible JSON |
| `outputs/exp25cls/head_v1/head_best.pt` | Best head checkpoint (epoch 9, val BalAcc 0.6293) |
| `outputs/exp25cls/head_v1/head_final.pt` | Final head checkpoint |
| `outputs/exp25cls/head_v1/history.json` | Training curve |
| `experiments/results/phase_d_v25cls/eval.json` | Test eval JSON (compatible with fusion tools) |

### Feature caches (NOT in git, but on disk; regenerable via the extraction script)

| Path | Size | Records |
|---|---:|---:|
| `data/v25cls_features_train.pt` | 76 MB | 5522 (train_small) |
| `data/v25cls_features_val.pt` | 26 MB | 1858 (val) |
| `data/v25cls_features_test.pt` | 33 MB | 2343 (test) |

If you need them and they're missing, regenerate:
```bash
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/v25cls_extract_features.py --split <split> --out data/v25cls_features_<split>.pt
```

### Old (generative) training stack — read-only for reference

| Path | Purpose |
|---|---|
| `src/training/trainer.py` | Dual-GRPO main loop (do NOT rewrite, integrate carefully) |
| `src/training/lora_subprocess_worker_grpo_blue.py` | Generative Blue GRPO worker (the file you'll need to add a head-mode branch into, or write a new sibling worker) |
| `src/training/lora_subprocess_worker_grpo_red.py` | Red GRPO worker (mostly unchanged) |
| `src/training/blue_reward.py` | OLD Blue reward function (4-component); will need a v25-multi-label variant |
| `experiments/configs/exp24l_no_aa_with_fixes.yaml` | Last "clean" config — start from this for v25-grpo |

### Existing analysis / memory

| Path | What it contains |
|---|---|
| `docs/analysis/2026-05-28-v25cls-breakthrough.md` | The complete v25cls synthesis (READ THIS FIRST) |
| `docs/research/2026-05-28-root-cause-audit.md` | Agent 1's audit of why pure RL plateaued |
| `docs/research/2026-05-28-literature-scan.md` | Agent 2's literature scan (EDGE-GRPO, accuracy paradox, etc.) |
| `docs/analysis/2026-05-28-final-synthesis-0.81-ceiling.md` | Pre-v25cls state (linter ceiling) |
| `docs/handoff/2026-05-28-target-met-handoff.md` | Pre-v25cls handoff (now superseded by this doc) |
| `/mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/MEMORY.md` | Persistent memory index — read for ongoing context |

### Recent commit chain (chronological)

- `a241139` — v25cls Step 0: head module + smoke + 18 unit tests
- `1bdbad4` — v25cls Step 1: head trained, val BalAcc 0.6293, bimodality solved
- `e66fa12` — v25cls Step 2: Misviz test eval, BalAcc 0.6249 @ thr 0.5 / 0.7037 best
- `4ea20a8` — v25cls Step 3: synthesis memo, fusion 0.8255 (new ceiling)

---

## 5. Server / environment

- **Working dir**: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
- **Python**: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`
- **NVML shim**: `PYTHONPATH=/tmp/nvml_shim_path` for all training/vLLM launches
- **GPUs**: 2 GPUs available
  - GPU0: NVIDIA RTX PRO 6000 Blackwell Max-Q (~95 GB) — usually for vLLM
  - GPU1: NVIDIA RTX A6000 (~50 GB) — usually for training subprocesses
- **vLLM**: spawned per-task on port 8001. Kill stale instances before starting new ones (`lsof -ti:8001 | xargs -r kill`).
- **Base model**: `unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit` for unsloth training, `Qwen/Qwen2.5-VL-7B-Instruct` for vLLM serving.

---

## 6. Known gotchas (will save you hours)

1. **Bug I/J/L family**: training-time prompts must match eval-time prompts exactly. Schema mismatches are the #1 cause of LoRA-trained-but-eval-broken adapters in this project's history. With the classifier head this is less risky (no prompts), but if you keep ANY generative path active, audit it.
2. **NVML transient crash in Blue subprocess**: 10-40% of training epochs fail with `nvmlInit_v2_ INTERNAL ASSERT FAILED`. Trainer is resilient (continues with prior adapter). Expect it.
3. **Misviz duplicate sample_ids**: 918 distinct sids span 2343 test predictions. To match predictions to manifest records, key by `(sid, gt_misleader_tuple)` via `EXTERNAL_MISLEADER_MAP` reverse-lookup. See `experiments/run_full_fusion_ablation.py:match()` for the canonical pattern.
4. **Checkpoint resume traps**: `trainer.py:_resume_dual_grpo_from_checkpoint` will skip epoch 0 if a checkpoint exists. Always `rm -rf checkpoints/<exp>_seed42 outputs/<exp>` before launching a fresh run.
5. **train_small != train**: Misviz manifest has separate `train` (46k records) and `train_small` (5522 records). v25cls used `train_small`. For Active Attacks pooling, you probably want `train_small` too (matches what the head saw).
6. **Quick eval bias**: Misviz quick (n=200) eval is 80% positive ratio. Full (n=2343) is 63.7%. Quick BalAcc is systematically higher for conservative adapters. ALWAYS confirm with full before declaring success.
7. **Active Attacks SFT collapse**: in v24g/i/j/k, Active Attacks SFT every-2-epochs dragged Blue into over-flagger. With the classifier head this risk should be gone (no over-flagger attractor exists in the head's output space), but if you re-introduce a similar mechanism, watch for it.
8. **Vision encoder is 4-bit quantized**: feature extraction uses `unsloth.FastVisionModel.from_pretrained(load_in_4bit=True)`. The cached features were extracted from the 4-bit model. If you later need to retrain the head with different features, use the same model variant (or accept a small distribution shift).
9. **Don't pipe `git add -A`**: this project has 100+ MB of cached `.pt` files in `data/`. `git add -A` will try to track them and slow down. Use explicit `git add <file>` lists.
10. **The 0.5731 → 0.6249 → 0.7037 progression on v25cls SFT alone**: don't expect GRPO to add another +5pp easily. The head is already close to its SFT-only ceiling. The realistic win for Option A is co-evolution: the head improves on Red's diverse attacks AND Red learns better attacks because Blue's reward signal is now informative.

---

## 7. Common commands (cheat sheet)

```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution

# Run v25cls eval (re-produces the 0.6249 / 0.7037 numbers)
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/v25cls_eval.py \
  --head outputs/exp25cls/head_v1/head_best.pt \
  --test-features data/v25cls_features_test.pt \
  --out /tmp/v25cls_eval_check.json --adapter-name v25cls-check

# Run fusion ablation across adapters
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/run_full_fusion_ablation.py \
  experiments/results/phase_d_v24f/exp18_external_eval_misviz_blue-v24f_full_*.json \
  experiments/results/phase_d_v25cls/eval.json

# Run unit tests for the head
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  -m pytest tests/agents/test_classifier_head.py -v

# vLLM launcher template (for any Phase 1 GRPO run that needs Red rollouts)
# (the Blue side won't need vLLM if you use the head — head is direct PyTorch forward)
lsof -ti:8001 | xargs -r kill; sleep 5
```

---

## 8. Why this task matters

The user explicitly said the original project goal is **adversarial co-evolution**: Red attacks and Blue catches, BOTH improving through training. Plan B2 proved the model CAN learn (0.7037 model-only). Option A is the test of whether the adversarial loop CAN evolve — whether Red's rollouts and Blue's BCE updates compound over training epochs to surpass either's static ceiling.

If Option A works at even 0.65 model-only after 30 epochs of co-evolution:
- The project's Phase 2 (Generator + Critic self-evolution) becomes viable for the first time.
- The thesis can claim "the first dual-GRPO loop that genuinely escapes the binary-collapse pathology at VL-7B + LoRA scale."

If Option A doesn't add much (model stays near 0.70 with no climb): also a publishable result — the head is good enough that GRPO can't meaningfully improve it without a different signal source. That's a clean negative result for one direction.

Either way, the project gets a definitive answer.

---

## 9. Pre-flight checklist (before launching anything)

```bash
# 1. On correct branch + commit (or later)
git log --oneline -5
# Expected: HEAD at 4ea20a8 or later

# 2. Reward + linter + head tests still pass
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  -m pytest tests/test_v14_grpo.py tests/test_v15_phase2.py tests/test_v16_asymmetric_reward.py \
  tests/agents/test_chartconfig_linter.py tests/agents/test_misviz_axis_linter.py \
  tests/agents/test_classifier_head.py --timeout 60 -q
# Expected: ~120 passed

# 3. GPU available
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -c \
  "import torch; [print(f'GPU{i} free={torch.cuda.mem_get_info(i)[0]/1e9:.1f}GB') for i in range(torch.cuda.device_count())]"
# Expected: both ≥ 40 GB free (kill any stale vLLM first)

# 4. v25cls eval reproduces
# (run the eval command from §7 — should output BalAcc 0.6249)
```

---

## 10. First message to the user when you start

Something like:

> Read the v25cls handoff and the prior audit/literature memos. Confirmed pre-flight (tests pass, GPU free, v25cls eval reproduces 0.6249 @ thr 0.5). My Step 0 plan: locate the integration point in `trainer.py` / `lora_subprocess_worker_grpo_blue.py`, design the head-based reward, write a standalone smoke (5 dummy Red attacks → head → reward), report design doc + smoke result before touching the trainer. Proceeding.

Then start. Report at Step 0 gate.

Good luck. The hard part (breaking the generative-LoRA binary plateau) is done. This is the part where you find out if the adversarial loop ALSO evolves cleanly with the new architecture.
