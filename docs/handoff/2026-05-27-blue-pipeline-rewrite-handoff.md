# Handoff — Continue Blue Critic Pipeline Optimization

**For**: Next Claude Code session
**Branch**: `feature/v18-external-eval`
**Latest commit**: `699440d`
**Working dir**: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
**Python**: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`
**NVML shim**: `PYTHONPATH=/tmp/nvml_shim_path` required for all vLLM / training launches

**User constraint**: "不用管時間、token，要做到最好最完整。auto mode 啟用，destructive actions 仍需確認。"

---

## 1. Project in 60 seconds

Adversarial AI training where **Red** generates misleading charts, **Blue** detects them. End goal: Blue's Misviz BalAcc ≥ 0.65, breaks the 0.56 ceiling that has held across 13 ablation adapters (v17 → v24e).

Today's session ran 5 rounds of fixes (v24a → v24e). Best aggregate Misviz BalAcc remains **0.5599** (v24a, on a broken pipeline that actually worked by accident). Best macro F1 is **0.0728** (v24d). **2 of 7 target Misviz misleader types broke through** to non-zero F1: `dual_axis_manipulation` 0.66 and `chart_type_mismatch` 0.02.

The session ended with a clean **negative result** (v24e SFT-only Blue collapsed to under-flagger, BalAcc 0.5010) that exposed the real root cause: **Bug I — train/eval prompt schema mismatch**.

---

## 2. Read these first (in order)

1. `docs/analysis/2026-05-27-v24e-blue-sft-result.md` — most recent, explains Bug I + 3 forward paths
2. `docs/analysis/2026-05-26-v24d-tier2-result.md` — Tier 2 fixes (tent + blue_mix) result
3. `docs/analysis/2026-05-26-bug-g-h-v24c-result.md` — Bug G/H fixes + first per-type breakthrough
4. `docs/analysis/2026-05-25-q4-root-cause.md` — original 5 bugs (A/B/C/D/F) findings
5. Memory: `/mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/MEMORY.md` — index of all prior work

---

## 3. The 9 documented bugs (audit findings, all real)

| # | Bug | Where | Status | Fix |
|---|---|---|---|---|
| A | Worker SFT_SYSTEM_PROMPT was v5-only, never told Red about Q4 fields | `src/training/lora_subprocess_worker_grpo_red.py:79` | ✅ FIXED v24c | Rewritten to list 58 fields + Q4 priority |
| B | Red SFT cold-start under-trained (r=4, 1 epoch, 35 steps, loss 3.06) | `experiments/configs/exp24a_q4_schema_pilot.yaml` | ✅ FIXED v24b | r=16, alpha=32, 3 epochs, lr 1e-4, loss → 0.95 |
| D | Red anti-empty penalty too dilute (0.15) | yaml `reward.red_mod_count_weight` | ✅ FIXED v24b | Bumped to 0.35 |
| F | Worker `_ALLOWED_FIELD_PATHS` frozenset missing Q4 entries (penalized Red for new fields) | `lora_subprocess_worker_grpo_red.py:219` | ✅ FIXED v24b | Added 8 Q4 fields |
| G | Blue worker `BLUE_SYSTEM_PROMPT` named only 7/28 misleader types | `lora_subprocess_worker_grpo_blue.py:69` | ✅ FIXED v24c | Rewritten with all 28 + 13 mapping examples |
| H | Eval `VISUAL_ANALYSIS_PROMPT` named only 8/28 misleader types | `src/agents/blue_agent/vision_analyzer.py:155` | ✅ FIXED v24c-full | Rewritten with all 28 |
| **I** | **Train pipeline (single-stage `main_issues` JSON) ≠ eval pipeline (two-stage `issues_found` → `main_issues`)** | All Blue prompts + `blue_agent.detect()` | ❌ **OPEN** — root cause of all SFT-only failures | **Path A below** |
| 2.1 | tent reward block was nested under `metrics:` (exp7 reads `reward.get`) | yaml dormant since v22c-C | ✅ FIXED v24d | Moved to `reward:` |
| 2.3 | blue_mix yaml fields under `training:` block but exp7 reads `reward.get` | yaml `training.blue_mix_chartqa_ratio` | ✅ FIXED v24d | Moved to `reward:` |

**Lesson**: this codebase has a chronic pattern of "yaml field placement vs reader path" mismatches. When adding new yaml keys, verify with `grep -n "reward.get\|training.get\|metrics.get" experiments/exp7_vl7b_adversarial.py` to confirm which block the launcher reads from.

---

## 4. Today's adapter inventory (Misviz-synth eval, n=2343)

| Adapter | best_BalAcc | best_J | macro_F1 | Notes |
|---|---:|---:|---:|---|
| blue-v17 | 0.5461 | 0.0922 | 0.0744 | baseline |
| blue-v18-s42 | 0.5459 | 0.0917 | 0.0680 | |
| blue-v19d-s42 | 0.5563 | 0.1126 | 0.0678 | W1 best |
| blue-v22-sft | 0.5023 | 0.0047 | 0.0068 | under-flagger (other SFT-only Blue) |
| blue-v22a-logloss | 0.5527 | 0.1054 | 0.0749 | |
| blue-v22c-tent-only-c | 0.5445 | 0.0890 | 0.0711 | |
| blue-v22d | 0.5451 | 0.0901 | 0.0668 | W2 |
| blue-v23a | 0.5577 | 0.1155 | 0.0786 | Q1 |
| **blue-v24a** | **0.5599** | **0.1198** | 0.0662 | broken pipeline, best aggregate |
| blue-v24b | 0.5578 | 0.1157 | 0.0678 | clean pipeline |
| blue-v24c | 0.5484 | 0.0967 | 0.0701 | Bug G fix |
| blue-v24c-full | 0.5325 | 0.0650 | 0.0747 | Bug G+H fix, dual_axis F1 0.66 ⭐ |
| blue-v24d | 0.5311 | 0.0621 | 0.0728 | Tier 2 fixes, chart_type_mismatch 0.02 ⭐ |
| blue-v24e | 0.5010 | 0.0020 | 0.0000 | SFT-only, under-flagger collapse |

**Pattern**: GRPO-only Blue → over-flagger (recall ~0.92-1.0, FPR ~0.82-1.0); SFT-only Blue → under-flagger (recall ~0.001-0.02, FPR ~0). Neither achieves calibrated discrimination because of Bug I.

**Best adapters by category** (use these as baselines / for vLLM comparison):
- W1 GRPO-only baseline: `outputs/exp19d_postfix_full/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v44_epoch29/lora_adapter` (BalAcc 0.5563)
- Pipeline-clean: `outputs/exp24b_q4_pipeline_fix/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter` (BalAcc 0.5578)
- Per-type breakthrough: `outputs/exp24c_blue_vocab_fix/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter` (BalAcc 0.5484, dual_axis 0.66)
- SFT cold-start (broken, Bug I): `outputs/exp24e_blue_sft_coldstart/blue-agent-evolved_lora_checkpoints_seed42/coldstart_v1/lora_adapter`

---

## 5. The plan — all 5 audit items, with smart consolidation

Goal: BalAcc > 0.60 OR macro F1 > 0.20 OR 4+ target types broken from F1=0.

### Stage A (3-4 days) — **Fix Bug I + complete Tier 2 + new SFT**

**Audit items addressed**: #2 (Blue SFT cold-start) + #4b/c (reward holes) + Bug I

A1. **Build dual-format SFT v3** (`experiments/build_blue_misviz_sft_v3.py`, new file)
- Source: same Misviz-synth `train_small` split (5522 records)
- Sample 2500 records balanced (1250 misleading + 1250 valid)
- Each record EMITTED TWICE in two formats:
  - **Format A (visual_analyzer)**: system=`BLUE_AGENT_VISION_SYSTEM_PROMPT` from `vision_analyzer.py:92`, user=`VISUAL_ANALYSIS_PROMPT` from `vision_analyzer.py:108`, assistant=`{"issues_found": [{"type": "...", "severity": ..., "confidence": ..., "description": ...}, ...]}`
  - **Format B (reasoner)**: system=`REASONING_SYSTEM_PROMPT` from `reasoner.py:66`, user=`REASONING_PROMPT` (filled with synthetic visual/config/data findings derived from GT labels), assistant=`{"is_misleading": ..., "confidence": ..., "main_issues": [...], "explanation": ...}`
- Output: 2500 × 2 = 5000 dual-format records
- This is the critical Bug I fix — train Blue on the exact prompts eval uses
- Note: keep the existing `build_blue_misviz_sft.py` for backward compat

A2. **Run new Blue SFT cold-start** (`experiments/run_blue_sft_coldstart.py` is reusable as-is)
- 5000 records × 2 epochs = 625 effective steps
- Same r=16, alpha=32, lr 1e-4
- Expected runtime: ~50-70 min (note: timeout was bumped to 7200 in `src/training/lora_finetuner.py:474`)
- Output dir: `outputs/exp24f_blue_sft_dual_format`

A3. **Verify SFT eval lift** — run Misviz eval on v24f
- Decision gate: BalAcc > 0.55 (must beat v24e 0.5010 and not collapse). If yes → Stage B. If no → debug (check Format B prompt structure, prompts may need synthesis-of-findings logic that mimics eval pipeline's input format).

A4. (PARALLEL with A2/A3) **Complete Tier 2 reward leftovers** in trainer.py:
- A4a. Add **empty-modification floor** in `lora_subprocess_worker_grpo_red.py`: when `mods_total == 0`, set `r_validity = 0.3` (not 0.5) so empty list is strictly worse than 1-of-many rejected attempts. Audit confirmed Bug J fix gives gradient on accept/total, but empty vs all-invalid both = 0.5 (review's "field-validity" claim was half-correct).
- A4b. Add **render-failure explicit penalty** in trainer.py around line 2482 and the GRPO worker render path: when actual matplotlib render fails (not just `has_valid_mods=False`), record `r_render_fail = -0.5` and zero out r_severity/r_diversity. Keep r_learnability=0 path intact.
- Cost: 1 day coding, no extra GPU.

### Stage B (1-2 days) — **GRPO on top of v24f SFT**

This is the **proper adversarial training** the user asked about. SFT alone is just a baseline; GRPO is where the Red/Blue adversarial signal happens.

B1. Create `experiments/configs/exp24g_grpo_on_sft.yaml`:
- Inherit exp24d_tier2_fixes.yaml (all Tier 2 fixes preserved)
- Add `blue_prior_adapter_path: outputs/exp24f_blue_sft_dual_format/blue-agent-evolved_lora_checkpoints_seed42/coldstart_v1/lora_adapter` so GRPO starts from SFT base
- May need to modify trainer to honor `blue_prior_adapter_path` — check if `_resolve_prior_adapter("blue")` already supports it

B2. Run mini-pilot (2 ep, ~10 min) to verify Blue starts from SFT distribution (high diversity, calibrated). Audit Blue's label diversity and confidence distribution.

B3. Run full 10 ep (~40 min) + Misviz eval (~3.5h).
- Decision gate: BalAcc > 0.58 (target) OR macro F1 > 0.15. If yes → Stage C. If no → identify whether GRPO is destroying SFT calibration (over-flagger collapse returning) and consider freezing Blue or smaller learning rate.

### Stage C (3-5 days) — **ChartConfig linter (audit item #5, free +20pp)**

This is INDEPENDENT of Stage A/B and can run in parallel with Stage B's GPU jobs.

C1. Port Misviz's 6 rules into a linter module at `src/agents/blue_agent/chartconfig_linter.py`:
- Read Red's emitted `ChartConfig` (already structured)
- Implement: truncated axis, inverted axis, inconsistent tick intervals, inconsistent binning, inappropriate axis range, dual-axis presence
- Each rule returns `(triggered: bool, confidence: float, type: MisleaderType)`
- Reference: arXiv:2508.21675 (Misviz paper) for exact thresholds; F1 0.749, precision 0.997 in their report

C2. Two integration paths:
- C2a. **As eval ensemble**: for Misviz eval, gate Blue's decision with linter (high-precision linter triggers → label trusted; otherwise Blue VLM decides). Likely lifts per-type F1 on the 6 axis-related types.
- C2b. **As Phase 2 generator critic** (out of scope for this Misviz BalAcc goal but valuable for thesis Phase 2 prep).

C3. Evaluate on Misviz test split. Decision gate: linter-only Misviz BalAcc — target 0.65+ (matches Misviz paper). If yes, linter alone covers a significant chunk; ensemble with Blue for the rest.

### Stage D (1 week, optional) — **Replay buffer (audit item #3)**

Only if Stage B's GRPO still over-flags. The fix decouples Red-Blue temporal coupling.

D1. Modify `_build_blue_training_data` in `trainer.py:3726` to:
- Maintain a rolling buffer of past N=300 Red attacks (separate from active_attacks_replay used for SFT refresh)
- At each Blue training epoch, sample 50/50 from current-epoch + buffer
- Test that Blue's distribution shifts from "current Red style" to "stable misleading features"

D2. Run v24h_replay_buffer pilot + full + eval. Same 10 ep + 3.5h eval pattern.

### Stage E (2-3 weeks, optional) — **Multi-label classifier head (audit item #1)**

The architectural nuclear option. Only attempt if Stages A-D all under 0.58.

E1. Replace Blue's generative-JSON output with a classifier head:
- Keep Qwen2.5-VL-7B vision encoder frozen
- Add 28-way sigmoid head on the [IMG] token's last hidden state
- LoRA the vision-text adapter layers
- Training: BCE loss on Misviz-synth labels (5000+ records)
- No JSON parsing at inference — direct 28-way probability vector

E2. This entirely bypasses Bug I (no generative output to mis-format) and the autoregressive single-label bias (EMNLP 2025 arXiv:2505.17510).

E3. Expected literature lift: F1 41.8 → 71.7 (+30pp) per Misviz 2025 paper with same Qwen2.5-VL-7B base.

E4. Trade-off: completely changes Blue's interface; legacy Phase 2 generator integration must be reworked.

---

## 6. Critical commands & file paths

```bash
# Working dir
cd /mnt/nfs/maokao_3/adversarial-viz-evolution

# Python (always with shim)
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python <script>

# Training launcher (always with shim, --config required)
PYTHONPATH=/tmp/nvml_shim_path nohup /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/exp7_vl7b_adversarial.py \
  --config experiments/configs/<your_yaml> --seed 42 \
  > /tmp/<exp>_train.log 2>&1 &

# vLLM launcher template (copy /tmp/start_vllm_v24e_eval.sh and edit adapter paths)
bash /tmp/start_vllm_<your>_eval.sh

# Misviz eval launcher
nohup /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/run_v18_external_eval.py \
  --adapter <your_adapter_name> --dataset misviz \
  --out-dir experiments/results/phase_d_<your> \
  > experiments/results/phase_d_<your>/run.log 2>&1 &

# ROC analyzer (re-run when you add new eval results)
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/analyze_w1_misviz_roc.py \
  --results-dir experiments/results/phase_d \
  --out-dir experiments/results/phase_d/analysis
```

**Key file locations**:
- `src/training/lora_subprocess_worker_grpo_blue.py` — Blue worker (BLUE_SYSTEM_PROMPT, BLUE_USER_PROMPT)
- `src/training/lora_subprocess_worker_grpo_red.py` — Red worker (SFT_SYSTEM_PROMPT, _ALLOWED_FIELD_PATHS, reward computation)
- `src/training/trainer.py` — main training loop; lines 3884 (blue_mix log), 4501 (Blue training data build), 4128-4133 (Active Attacks SFT format)
- `src/agents/blue_agent/vision_analyzer.py` — eval visual_analyzer (VISUAL_ANALYSIS_PROMPT, _parse_misleader_type)
- `src/agents/blue_agent/reasoner.py` — eval reasoner (REASONING_SYSTEM_PROMPT, REASONING_PROMPT)
- `src/evaluation/benchmarks/base.py` — EXTERNAL_MISLEADER_MAP (Misviz → MisleaderType mapping)
- `experiments/exp7_vl7b_adversarial.py:462-464` — create_trainer_config (CHECK every yaml key flows from the right block via `reward.get` vs `training.get`)
- `data/external/Misviz/extracted/data/misviz_synth/misviz_synth.json` — Misviz-synth manifest (57665 records, 5522 in train_small)
- `data/external/Misviz/extracted/png/` — Misviz-synth chart images

**SFT data**:
- `data/red_agent_coldstart_sft_v7.jsonl` — Red SFT (560 records, all v6 prompt)
- `data/blue_misviz_synth_sft_v2.jsonl` — Blue SFT (1500 records, BLUE_SYSTEM_PROMPT format — used in v24e, broken by Bug I)

---

## 7. Common pitfalls (learned the hard way)

1. **Checkpoint resume**: `_resume_dual_grpo_from_checkpoint` will skip Epoch 0 if `checkpoints/<exp>_seed42/phase1_epoch_0/` exists. Always `rm -rf checkpoints/<exp>_seed42 outputs/<exp> outputs/<exp>_seed42` before launching a fresh run.

2. **YAML field placement**: `exp7_vl7b_adversarial.py:462-464` reads many fields via `reward.get(...)` even when they look like `training` fields. Always grep before assuming. Pattern: `grep "<your_key>" experiments/exp7_vl7b_adversarial.py` to find which `.get(...)` call reads it.

3. **vLLM kill**: `ps aux | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | xargs -r kill` before launching new training. Use `nvidia-smi --query-gpu=memory.used --format=csv` via shim wrapper to verify GPU is freed.

4. **Subprocess timeout**: `src/training/lora_finetuner.py:474` is now 7200 (was 3600). If SFT data exceeds 5000 records or epochs > 2, may still hit timeout — bump higher if needed.

5. **Misviz image_root**: Misviz manifest is at `data/external/Misviz/extracted/data/misviz_synth/misviz_synth.json`. Image paths are RELATIVE to `data/external/Misviz/extracted/` (i.e. `png/X.png` resolves to `data/external/Misviz/extracted/png/X.png`).

6. **Monitor tool**: persistent monitors arm with `tail -F <log> | grep --line-buffered -E "<pattern>"`. Always include error tokens (`Traceback|FATAL|Killed|OOM|RuntimeError`) in the alternation — silent crashes are common.

7. **Bug I trap for SFT-only Blue**: if you train Blue on a single-stage prompt format (like v24e did), Misviz eval will UNDER-flag (recall 0.001) because Blue can't fill `issues_found`. To verify your new SFT didn't fall into this trap, run a 5-sample sanity eval first: BalAcc should be near 0.50 ± noise, not 0.50 ± 0.001.

8. **Reasoner explanation overhead**: Misviz eval rate is ~0.16 samples/s normally but dropped to 0.09 in v24e because Blue's SFT output was long-form. Faster eval = shorter explanations. If you want faster eval iteration, can use `--max-samples 500` to debug Stage A quickly.

---

## 8. Success criteria (in order)

You're done when ANY of:
- A. **Stage B GRPO-on-SFT** achieves Misviz BalAcc ≥ 0.60 on test split. This is the "we made adversarial training work" outcome.
- B. **Stage C linter** alone hits Misviz BalAcc ≥ 0.65. Bypasses Blue, but is a valid optimization win.
- C. **Stage E classifier head** hits ≥ 0.65 with macro F1 ≥ 0.25. Architectural breakthrough.
- D. After all stages, write the final memo documenting: which stages worked, which didn't, what the bug forensics taught us. The thesis has enough material either way (10+ ablation adapters, 9 documented bugs, 2 per-type breakthroughs).

Failure mode (acceptable, well-documented): if BalAcc never exceeds 0.60, the project's negative result is now ARCHITECTURALLY pinned — generative-JSON multi-label is fundamentally bounded at this scale, only Stage E or 72B Blue can break it. This is a clean thesis story.

---

## 9. What I did NOT do (for your awareness)

- **Did not** revert the Bug G/H prompt fixes. They are real codebase improvements and still active.
- **Did not** make the multi-label classifier head (Stage E). It's the highest-confidence intervention but also highest-effort.
- **Did not** port the Misviz linter. It's "free +20pp" per the audit but I prioritized the immediate audit items.
- **Did not** unify train/eval pipelines architecturally (Path B from v24e memo). Path A (dual-format SFT) is cheaper to test first.

---

## 10. Hand-off checklist (verify before starting)

```bash
# 1. On correct branch + commit
git status && git log --oneline -5
# Expected: branch feature/v18-external-eval, HEAD at 699440d (or later)

# 2. All bug fixes preserved
grep -c "scale_warp_threshold" data/red_agent_coldstart_sft_v7.jsonl  # should be 200
grep -c "Q4 PRIORITY" src/training/lora_subprocess_worker_grpo_red.py  # should be 1
grep -c "binning_manipulation" src/training/lora_subprocess_worker_grpo_blue.py  # should be 1+
grep -c "BINNING_MANIPULATION" src/agents/blue_agent/vision_analyzer.py  # should be 1+

# 3. GPU free
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -c \
  "import torch; [print(f'GPU{i} free={torch.cuda.mem_get_info(i)[0]/1e9:.1f}GB') for i in range(torch.cuda.device_count())]"
# Expected: both GPUs ≥ 30GB free

# 4. No leftover vLLM
ps aux | grep "vllm.entrypoints" | grep -v grep
# Expected: empty
```

If any of these fail, fix before starting Stage A.

---

End of handoff. Good luck.
