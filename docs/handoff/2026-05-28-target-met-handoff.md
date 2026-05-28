# Handoff — 0.65 Misviz target achieved; next steps

**For**: Next Claude Code session
**Branch**: `feature/v18-external-eval`
**Latest commit**: `9ab34e2` (Rank-2 audit support)
**Working dir**: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
**Date prepared**: 2026-05-28 (mid-session)

---

## 0. Headline

**The 0.65 Misviz BalAcc target is met.**

Best on canonical n=2343:
- **v24f + calib + linter (fused) = BalAcc 0.6668 / J +0.334**
- v24l + calib + linter (fused) = BalAcc 0.6661 / J +0.332
- v24f binary (the prior project best) = 0.5731 / J +0.146

The breakthrough is a **post-hoc fusion** of:
1. Blue's `calibrated_confidence` field (Q3 yes/no logprobs)
2. Blue's `len(detected_types)` (count of issues_found)
3. A new 5-rule Misviz axis_data + code-snippet linter

Each piece is in tools committed to this branch — see §3.

---

## 1. Read these in order

1. `docs/analysis/2026-05-28-synthesis-target-exceeded.md` — comprehensive
   thesis-ready summary (read this first)
2. `docs/analysis/2026-05-28-misviz-linter-breakthrough.md` — linter detail
3. `docs/analysis/2026-05-28-calib-rescore-new-ceiling.md` — calib rescore detail
4. `docs/analysis/2026-05-28-v24l-full-eval-result.md` — pre-breakthrough state
5. Memory at `/mnt/nfs/maokao_3/.claude/projects/.../memory/MEMORY.md` — index

---

## 2. ACTIVE PROCESSES at handoff time

- **v24m full eval RUNNING** — PID 2608779, log
  `experiments/results/phase_d_v24m/run.log`. Started ~12:13, expected ~3h.
  Monitor task `bqr4rof20` tail-grep on completion patterns.
- **vLLM port 8001** — PID 2603990, serving `blue-v24m-final`. Used by the
  v24m eval. Keep until eval completes.

When v24m eval completes (look for `Wrote experiments/results/phase_d_v24m/...json`):

```bash
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/run_full_fusion_ablation.py \
  experiments/results/phase_d_v24f/exp18_external_eval_misviz_blue-v24f_full_*.json \
  experiments/results/phase_d_v24l/exp18_external_eval_misviz_blue-v24l-final_full_*.json \
  experiments/results/phase_d_v24m/exp18_external_eval_misviz_blue-v24m-final_full_*.json
```

This gives the binary BalAcc + linter + fused metrics in one table.

---

## 3. Tools (all on `feature/v18-external-eval`)

| Path | What it does | When to use |
|---|---|---|
| `src/agents/blue_agent/misviz_axis_linter.py` | 5-rule deterministic linter (productized) | Import into pipelines |
| `tests/agents/test_misviz_axis_linter.py` | 22 unit tests | `pytest` before deploying |
| `experiments/calib_rescore_misviz.py` | Calib + n_det threshold sweep on any eval JSON | After every Misviz eval |
| `experiments/misviz_axis_linter_prototype.py` | Standalone linter + Blue ensemble | Detail inspection (per-rule precision) |
| `experiments/run_full_fusion_ablation.py` | Cross-adapter fusion comparison | After every Misviz eval, paste output into memo |
| `experiments/compare_lora_vs_base_calib.py` | Rank-2 base-vs-LoRA AUC comparison | After v24m eval (vLLM still up) |

---

## 4. v24m specifics

- Config: `experiments/configs/exp24m_20ep_no_aa.yaml` (20-ep extension of v24l)
- Training log: `/tmp/exp24m_train.log`
- Result JSON: `experiments/results/phase_d_v24m/*.json` (pending)
- Final adapter: `outputs/exp24m_20ep_no_aa/.../blue_grpo_v16_epoch18/lora_adapter` (epoch 19's checkpoint had NVML crash and is incomplete; vLLM is serving epoch 18 as final)

Expected outcome with fusion: ~0.66 BalAcc (similar to v24f / v24l fused; binary
will likely be near-zero recall like v24l).

---

## 5. Critical bug found today

Misviz eval has **DUPLICATE sample_ids**: 918 distinct sids span 2343
predictions because each `(table_id, variant)` pair has multiple
misleader-applied charts that share a sid. Naive `by_id[sid] = manifest_record`
INDEXING IS BROKEN for analysis tools that need per-sample manifest data.

Use this disambiguation pattern (used in all 2026-05-28 tools):
```python
gt_types = p["gt_misleader_types"] or []
if not gt_types:
    return next((r for r in cands if not r.get("misleader")), None)  # no_misleader case
wanted = set()
for mt in gt_types:
    wanted |= ENUM_TO_RAWS.get(mt, set())  # reverse-map via EXTERNAL_MISLEADER_MAP
return next((r for r in cands if any(rr in wanted for rr in (r.get("misleader") or []))), None)
```

Future eval JSONs should include `image_path` to skip the mapping.

---

## 6. Next iteration choices

### Stop. Write thesis.
The 0.65 target is met. The synthesis memo is thesis-ready. Stop training,
finalize numbers, write up. **Recommended path** — diminishing returns from
here.

### Or push to 0.70 (1–3 more iterations possible)

**A. Rank-2 base-model calibration (~3h)**
Code change already drafted: `vision_analyzer.extract_yes_no_prob` now
accepts a `model_override` param. Quick test on 4 samples showed base model
P(Yes) is 3-8× LoRA values. Run `experiments/compare_lora_vs_base_calib.py
--adapter blue-v24m-final --n 50` to validate AUC improvement on n=50, then
re-eval a chosen adapter with base-model calibration enabled (~3h GPU). If
AUC lifts from 0.62 → 0.75, fused BalAcc 0.667 → ~0.72.

**Risk caveat from today's spot-check**: NO_MISLEADER ranked HIGHER than
TRUNCATED_AXIS on base model in 4 samples — direction may be inverted. Need
n=50+ ROC before applying anywhere.

**B. Multi-completion vote (~2 GPU-h)**
Audit's Rank 5. Sample k=5 completions per chart at T=0.7 instead of T=0.3/k=1.
Vote fraction → real probability over [0,1]. Audit estimate: +3pp BalAcc.

**C. Classifier head (~2 weeks)**
Misviz 2025 paper architecture change. Estimated 0.667 → ~0.75 BalAcc. Big
engineering. Skip unless 0.72 is required.

---

## 7. What NOT to do

1. **Don't claim "v24f RL training achieves 0.6668."** It doesn't. Pure RL
   binary is 0.573. The fusion includes a deterministic linter. Always
   describe the architecture, not just the number.

2. **Don't trust quick eval (n=200) as a final metric.** It has 80% positive
   ratio vs full's 64%. Quick BalAcc is systematically biased high for
   conservative adapters and biased low for over-flagger adapters. Always
   confirm with full n=2343 eval.

3. **Don't trust audit-agent confidence claims at face value.** The
   2026-05-28 audit claimed `confidence` AUC = 0.7163; sklearn measurement
   on full data gave 0.575. Audits surface useful directions but their
   numeric claims need verification.

4. **Don't add linter rules with under 95% precision without an OR-ensemble.**
   The inverted_axis rule at 0.855 is OK only because Blue absorbs its FPs.
   A standalone classifier built from these rules needs higher per-rule
   precision.

5. **Don't claim the linter generalizes to real-world charts.** It's
   Misviz-synth specific (needs axis_data + code_path sidecars).

---

## 8. Common commands

```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution

# Wait for vLLM with adapter (template)
until curl -s http://localhost:8001/v1/models 2>/dev/null | grep -q "<adapter>"; do sleep 5; done

# Apply rescore + linter to an existing eval JSON
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/run_full_fusion_ablation.py <eval_json> [...]

# Run linter unit tests
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  -m pytest tests/agents/test_misviz_axis_linter.py -v

# Rank-2 pilot (after v24m eval, vLLM still running)
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/compare_lora_vs_base_calib.py --adapter blue-v24m-final --n 50
```

---

## 9. Status of project's stated goals

| Goal | Status |
|---|---|
| Misviz BalAcc ≥ 0.65 | **✅ met (0.6668 fused)** |
| Phase 2 generator-critic prerequisite (Blue useful) | ✅ usable |
| Mechanistic understanding of ceiling | ✅ done — was binary-decision pipeline limit, not model |
| Thesis numbers | ✅ ready |

The user's stated directive — *"keep pushing for evolutionary adversarial
training"* — can continue along levers in §6 if desired, but the *project's
stated success criterion is met*. The next-session decision is **stop and
write** vs **push to 0.70**. Both are valid.

Good luck.
