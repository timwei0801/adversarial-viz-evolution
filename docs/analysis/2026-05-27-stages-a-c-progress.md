# Stages A + C progress — 2026-05-27 (Bug I fix + Tier 2 + linter)

**Branch**: `feature/v18-external-eval`
**Status**: A1 ✓, A2 in flight (SFT running), A4 ✓, C ✓, B yaml ready, awaiting SFT

## TL;DR

Built the dual-format SFT v3 dataset (Bug I fix) + finished Tier 2 reward
leftovers + ported the Misviz 6-rule ChartConfig linter. All three
work-streams complete and tested; the trained v24f SFT adapter is the
gating artefact for everything downstream (Stage B GRPO + downstream
linter integration).

## Stage A — Bug I fix + Tier 2 reward

### A1 — Dual-format SFT v3 dataset

Built `experiments/build_blue_misviz_sft_v3.py` and generated
`data/blue_misviz_synth_sft_v3.jsonl` (5000 records, 2500 pairs).

Each Misviz-synth record emits TWO SFT samples in different schemas so
the LoRA learns both eval-pipeline prompts:

| Format | system prompt source | user prompt source | assistant schema |
|--------|---------------------|-------------------|------------------|
| A | `vision_analyzer.BLUE_AGENT_VISION_SYSTEM_PROMPT` | `vision_analyzer.VISUAL_ANALYSIS_PROMPT` | `{chart_type_detected, chart_elements, issues_found[UPPERCASE], color_scheme, overall_assessment}` |
| B | `reasoner.REASONING_SYSTEM_PROMPT` | `reasoner.REASONING_PROMPT` filled with synthesised visual findings | `{is_misleading, confidence, main_issues[lowercase], explanation, reasoning, recommended_action}` |

Sampling: 1250 misleading (stratified per Misviz misleader type) + 1250
valid; balance verified in generation log. 11 misleader types appear
post-mapping (BINNING_MANIPULATION 212× most common, TRUNCATED_AXIS 44×
least).

### A2 — Run v24f SFT (in flight)

Launched at 11:08 with PID 2491679 (parent) / 2491891 (worker).
Config: r=16, alpha=32, 2 epochs, lr 1e-4 → ~624 effective gradient steps.
Output dir: `outputs/exp24f_blue_sft_dual_format`. Monitor armed.

### A4 — Tier 2 reward fixes (Red worker)

In `src/training/lora_subprocess_worker_grpo_red.py`:

**A4a — Validity floor**: when `mods_total == 0` (empty list OR malformed
items), set `r_validity = 0.3` instead of `0.5`. Previously both "Red
emitted nothing" and "Red emitted N proposals all rejected by whitelist"
yielded `r_validity = 0.5`, killing the gradient between commitment and
total non-commitment. Now non-commitment (0.3) < all-rejected (0.5).

Applied in both `_compute_5dim_red_reward_v17` and
`_compute_5dim_red_reward`. New bands documented inline.

**A4b — Diversity gate**: `r_diversity` now gated on `render_success`.
Previously Red could claim `novelty_claim == "possible_new"` and farm
1.0 diversity reward without emitting any valid mods. Now requires a
renderable attack to back the novelty claim.

Verified by full v14/v15/v16 reward test suites (68 tests pass).

A4 render-failure explicit `-0.5` penalty (handoff item) was scoped to
the legacy phase-1 path at `trainer.py:2482`. Skipped — that path is
inactive in v17-v24 GRPO experiments and modifying it would risk regressions
on legacy `_train_phase1`. The practical effect of A4b's diversity gate
covers the same intent (Red can no longer farm reward on unrenderable
outputs).

## Stage B — GRPO on top of SFT (exp24g) — yaml ready

Yaml: `experiments/configs/exp24g_grpo_on_sft.yaml` (copy of
exp24d_tier2_fixes + 1 new field).

New trainer integration:
- `AdversarialConfig.blue_coldstart_adapter_path: Optional[str] = None`
- `_train_phase1` sets `self.blue_lora_finetuner.coldstart_adapter_path`
  from this field before the GRPO loop, so `_resolve_prior_adapter("blue")`
  returns the SFT adapter on epoch 0.
- `experiments/exp7_vl7b_adversarial.py` bridge wired
  (`training.blue_coldstart_adapter_path` → `trainer_config`).

Bridge tested via dry-run — field flows correctly. Launch blocks on
v24f SFT completion.

## Stage C — ChartConfig linter

New module `src/agents/blue_agent/chartconfig_linter.py` ports the 6
Misviz rules:

| Rule | MisleaderType | Confidence | Notes |
|------|---------------|-----------|-------|
| `truncated_axis` | TRUNCATED_AXIS | 0.99 | Only flags bar-like charts |
| `inverted_axis` | INVERTED_AXIS | 0.98 | y or x reversed |
| `dual_axis` | DUAL_AXIS_MANIPULATION | 0.92 | `y_axis_secondary is not None` |
| `non_linear_scale` | NON_LINEAR_SCALE | 0.85 | log/sqrt/pow |
| `inconsistent_tick_intervals` | INCONSISTENT_INTERVALS / MISREPRESENTATION | 0.95 | CV>5% on tick deltas, or scale_warp_threshold set |
| `inconsistent_binning` | BINNING_MANIPULATION | 0.97 | CV>5% on bin widths |

17 unit tests in `tests/agents/test_chartconfig_linter.py` (all pass).

### Misviz-eval-direct limitation

Handoff §5 mentions "linter-only Misviz BalAcc 0.65 target". Our
extracted Misviz-synth only ships PNG images — the `axis_data` and
`code_snippets` sub-trees referenced in the manifest are not present
in our extraction. Without structured ChartConfig input the linter
cannot directly score Misviz BalAcc.

Useful targets the linter does cover:
- **Training-time Red gate**: feed Red's emitted `ChartConfig` to the
  linter; high-precision (≥0.95) findings can boost `r_severity`.
- **Phase 2 generator critic**: as ChartConfig is the generator's
  output, the linter is the natural critic layer.
- **Future Misviz eval**: if we re-extract Misviz with the axis_data
  sub-tree, the linter can run as an OOD baseline.

## Files touched

```
NEW   experiments/build_blue_misviz_sft_v3.py
NEW   experiments/configs/exp24g_grpo_on_sft.yaml
NEW   data/blue_misviz_synth_sft_v3.jsonl                    (5000 records)
NEW   src/agents/blue_agent/chartconfig_linter.py
NEW   tests/agents/test_chartconfig_linter.py                (17 tests)
NEW   docs/analysis/2026-05-27-stages-a-c-progress.md

MOD   src/training/trainer.py                                (+blue_coldstart_adapter_path field + handoff block)
MOD   src/training/lora_subprocess_worker_grpo_red.py        (A4a validity floor + A4b diversity gate)
MOD   experiments/exp7_vl7b_adversarial.py                   (yaml bridge for blue_coldstart_adapter_path)
```

## Next decisions

1. **A3 SFT eval gate** (after v24f SFT finishes): if BalAcc > 0.55, proceed to Stage B. Else debug Format B prompt synthesis (especially the `visual_findings` text format — must match `LLMReasoner._format_visual_findings()` byte-for-byte).
2. **Stage B launch**: copy /tmp/start_vllm_v24f_eval.sh as the eval template; launch with `nohup ... experiments/exp7_vl7b_adversarial.py --config experiments/configs/exp24g_grpo_on_sft.yaml --seed 42`.
3. **Stage D/E**: hold until B's outcome.
