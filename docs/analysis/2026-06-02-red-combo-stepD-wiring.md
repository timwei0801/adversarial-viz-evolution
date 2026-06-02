# Red Combo Evolution — Step D wiring (CPU-smoke gate, GPU pilot NOT yet run)

**Date:** 2026-06-02
**Branch:** `feature/v25-oracle-input-relative-severity`
**Scope of this engagement (user-chosen):** build the combo training wiring + CPU end-to-end smoke + tests + config, **gate before any GPU**. The GPU pilot is the next step and is intentionally NOT run here.

## What Step D does

Attaches RL to the Step A+B+C foundation: Red's policy now learns the **two-layer attack** — it SELECTS misleading techniques + severities; the fixed `RedComboPipeline` executes them. This replaces the freeform JSON-field action space (heuristic labels + renderer-gap dead attacks) with **guaranteed-correct multi-labels + only the 12 Step-C usable manipulators**, fed by the **real Misviz data pool**.

User-chosen design: **structured combo schema + auto cold-start**, **frozen base v25cls head** critic (`outputs/exp25cls/head_v1/head_best.pt`), gate at CPU smoke.

## Changes (all behind feature flags; freeform/toy defaults keep prior runs byte-identical)

| Area | File | Change |
|---|---|---|
| Action vocab | `src/agents/red_agent/combo_pipeline.py` | `USABLE_COMBO_TYPES` (12) + `USABLE_MANIPULATORS_BY_CHART_TYPE` + `usable_manipulators_for()` (single source of truth) |
| Red worker | `src/training/lora_subprocess_worker_grpo_red.py` | `COMBO_SYSTEM_PROMPT`, `build_combo_user_message`, `_parse_combo_completion`→`ComboSpec`, `_combo_render_and_label` (uses `RedComboPipeline`, guaranteed labels), `_compute_combo_red_reward_with_breakdown` (label-aware), combo branch in `_make_reward_fn`, `red_action_space` param + `main()` read. Freeform path untouched (sibling functions + early `continue`). **Module stays torch-free at import.** |
| Blue critic | `src/training/blue_inference_server_head.py` | `/critique` additively returns `type_scores` (28-dim, name-keyed) so the reward can read the head's score on the TRUE label(s). Freeform ignores it. |
| Trainer | `src/training/trainer.py` | `TrainerConfig.red_action_space`/`red_data_source`; `_build_red_grpo_config` threads them; lazy `_get_misviz_pool()`; `_build_red_prompts_dual_grpo` branches the sampler (`misviz_pool` → `pool.sample_table()`) + baseline builder (combo → deterministic `build_baseline_chart` honouring the table's chart type) + ships `usable_manipulators` + `red_action_space` in prompt metadata |
| Config loader | `experiments/exp7_vl7b_adversarial.py` | `create_trainer_config` reads `red_action_space`/`red_data_source` from the `reward:` block |
| Cold-start | `experiments/red_combo/build_combo_coldstart_sft.py` (new) | synthesises (prompt→combo-JSON) SFT pairs from the pool + `RedComboPipeline` (keeps only records whose attacks actually applied). **Generated `data/red_combo_coldstart_sft.jsonl` = 2500 records, 34 (type,chart_type) cells.** Uses the worker's exact prompt builders (Bug-I parity). |
| Pilot config | `experiments/configs/exp26_redcombo_pilot.yaml` (new) | dual-GRPO, combo + misviz_pool + oracle on, frozen base head, combo cold-start. `phase1_epochs=1` (launch smoke; bump to 10 for the pilot) |
| Reward signal | label-aware | `r_learnability = step(1 − max head_score over true labels)`; `r_validity = applied/(applied+skipped)`; `r_severity`/`r_vuln` = oracle severity (already data-relative, computed once in the pipeline); `r_diversity` = multi-type bonus |

## GATE (CPU smoke) — PASS

- **15/15** new combo-mode tests (`tests/training/test_red_combo_mode.py`): parse, gate (pie+truncated blocked), guaranteed-correct labels, render, label-aware learnability (Blue-miss → 1.0, Blue-catch → <0.3), oracle severity, empty-degenerate, distinct rewards across cases, torch-free import (subprocess), vocab parity.
- **Wiring verified end-to-end (no GPU):** yaml → `create_trainer_config` → `TrainerConfig` → `_build_red_grpo_config` → worker params all carry `red_action_space="combo"`, `red_data_source="misviz_pool"`, `red_vuln_oracle_enabled=True`, frozen-head backend. (This is the project's mandated callsite check — silent-default-to-freeform would have been the classic wiring bug.)
- **No regressions:** 323 CPU-safe existing tests green (freeform reward/parse `test_v14_grpo`, `test_freeform_data_fields`, oracle, manipulators, pipeline, data, rendering, classifier head). All changes additive/flag-gated.
- **Cold-start E2E:** 2500 real-pool records generated, balanced across 4 chart types.

## How to run the GPU pilot (NEXT step — not done here)

Pre-flight: index + cold-start exist (they do); `rm -rf checkpoints/exp26_redcombo_pilot outputs/exp26_redcombo_pilot` for a fresh run; kill stale vLLM (`lsof -ti:8001 | xargs -r kill`).

```
PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/exp7_vl7b_adversarial.py --config experiments/configs/exp26_redcombo_pilot.yaml --seed 42
```
Step 1 smoke = `phase1_epochs: 1` (already set): confirm trainer doesn't crash, HeadServer serves `/critique` with `type_scores`, Red `/critique` calls non-fallback, Red reward non-degenerate, combo labels are real (guaranteed). Then bump to 10 epochs for the pilot; gate on combo diversity (combo_top1_share, type_entropy) + Red reward trajectory before any 30-epoch run.

## Notes / risks for the pilot

- **Cold-start is load-bearing:** Red must emit the new `{"attacks":[...]}` schema; if rollout parse rate is low at ep0, the cold-start didn't take — check `red_parse_success_rate`.
- **Frozen base head** (0.6249 BalAcc) is a weaker critic than the vision-LoRA one (0.7223); per the user's choice. Its per-type scores drive label-aware learnability — watch that `type_scores` on the true label give a real gradient (not all ~0.2).
- **chart_type_mismatch → pie/donut** can render-fail on negative-data tables (render_chart returns success=False → png None → degenerate handling; not a crash). Acceptable; a pie-negative guard is a future polish.
- Combo mode skips the v20 degenerate-image filter and the rvuln side-channel JSONL (freeform-only); add later if needed.

**STOP here per scope. Awaiting go-ahead to launch the GPU pilot.**
