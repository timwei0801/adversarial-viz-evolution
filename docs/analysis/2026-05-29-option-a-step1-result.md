# Option A — Step 1 result (head-based critique in dual-GRPO, 1 epoch)

**Date**: 2026-05-29
**Branch**: `feature/v18-external-eval`
**Config**: [experiments/configs/exp25grpo_pilot.yaml](../../experiments/configs/exp25grpo_pilot.yaml)
**Pre-flight**: 142 unit tests pass, HTTP smoke PASS (4/4), v25cls eval reproduces 0.6249.

---

## 1. What Step 1 wires

Per the [Step 0 design memo](2026-05-28-option-a-step0-design.md):
- New module [src/training/blue_inference_server_head.py](../../src/training/blue_inference_server_head.py) — `HeadInferenceServer` exposes the v25cls classifier head behind the same `/critique` HTTP endpoint shape as the legacy `BlueInferenceServer`.
- [src/training/blue_inference_server.py](../../src/training/blue_inference_server.py) refactored to expose `render_attack_image` so both backends share the parse→apply→render pipeline byte-for-byte.
- 3 new `TrainerConfig` fields: `blue_critique_backend`, `blue_head_checkpoint_path`, `blue_skip_training`.
- `_ensure_adapter_swap_manager` factory branches on `blue_critique_backend`; head backend spawns `HeadInferenceServer` (encoder + head on GPU 0) instead of `BlueInferenceServer`.
- `_run_dual_grpo_epoch` honours `blue_skip_training`: skips Steps 2-4 (BlueServer stop / Blue GRPO / BlueServer start) when set; classifies the skip as intentional so the consecutive-failure counter does not increment.
- `_run_dual_grpo_epoch` Step 1 now pre-starts the BlueServer (head or generative) when no current server is up AND wires its URL through to `red_grpo_cfg["blue_server_url"]`. Fixes an existing dual-GRPO gap (v15-v24m Red has been silently falling back to keyword-heuristic Blue confidence because the URL was never threaded).

---

## 2. Pre-run validation

### 2.1 Unit tests
142 / 142 pass (`pytest tests/test_v14_grpo.py tests/test_v15_phase2.py tests/test_v16_asymmetric_reward.py tests/agents/test_chartconfig_linter.py tests/agents/test_misviz_axis_linter.py tests/agents/test_classifier_head.py`). The two pre-existing failures in `test_v14_real_blue.py` (unrelated `_make_reward_fn` signature drift) are not in this Step's surface.

### 2.2 HTTP smoke
`experiments/v25cls_grpo_http_smoke.py` — 3 synthetic Red completions hit `HeadInferenceServer`:

| Completion | top type | confidence | fallback | latency |
|---|---|---:|:-:|---:|
| empty / unparseable | — | 0.300 (keyword) | True | 0.00s |
| no-op (title tweak) | inconsistent_intervals | 0.5255 | False | 4.54s* |
| truncated-axis attack | inverted_axis | 0.9731 | False | 0.23s |

*first call is JIT warmup. All 4 acceptance gates pass:
- all responses have `confidence`
- conf ∈ [0, 1]
- fallback only on empty
- attack conf > noop conf

Artifact: `experiments/results/v25cls_grpo_http_smoke.json`.

---

## 3. Step 1 1-epoch dual-GRPO run

Launched 2026-05-29 00:31:35, completed 00:45:31. Total wall time **0.23 h** (~14 min), of which ~12 min was the Red cold-start SFT (unchanged from prior experiments) and ~1.5 min was the actual GRPO step we care about.

Artifacts:
- [experiments/results/exp25grpo_pilot_seed42_20260529_004531.json](../../experiments/results/exp25grpo_pilot_seed42_20260529_004531.json) — trainer aggregate per-epoch
- `outputs/exp25grpo_pilot/red-agent-evolved_lora_checkpoints_seed42/grpo_v2_epoch0/grpo_result.json` — Red worker per-step detail
- Full run log: `/tmp/exp25grpo_pilot.log`

### 3.1 Acceptance gates

| Gate | Result |
|---|---|
| Trainer didn't crash | PASS — clean exit, 1 epoch saved |
| NVML behaved | PASS — no NVML crash this run (driver-mismatch shim active) |
| Red reward distribution non-degenerate | PASS — see §3.2 |
| HeadServer answered /critique with `fallback=False` for parseable completions | PASS — 6/6 real-head calls, 2/2 keyword-fallback only on parse-failed completions |

### 3.2 Red reward stats (group of 8 rollouts × 1 GRPO step)

8 /critique calls captured in the head server log, all 8 returned a valid response within the timeout:

| # | parse | render | conf | top_type | fallback |
|---|:-:|:-:|---:|---|:-:|
| 1 | True | True | 0.893 | inverted_axis | No |
| 2 | True | True | 0.819 | inverted_axis | No |
| 3 | **False** | False | 0.650 | — | **Yes (keyword)** |
| 4 | True | True | 0.993 | inverted_axis | No |
| 5 | **False** | False | 0.450 | — | **Yes (keyword)** |
| 6 | True | True | 0.996 | inverted_axis | No |
| 7 | True | True | 0.819 | inverted_axis | No |
| 8 | True | True | 0.417 | inverted_axis | No |

Aggregate (n=8): mean **0.756**, std **0.221**, range **[0.417, 0.996]**, 0/8 degenerate at 0.0 or 1.0, 3/8 in the middle band (0.2, 0.8) — exactly the non-bimodal signal Step 0 promised.

GRPO advantage signal health (from `grpo_result.json`):
- `ngrpo_last_advantage_std = 1.121` — large positive variance, no group-collapse pathology.
- `ngrpo_advantage_sum_negative_groups = 1 / 5` groups — NGRPO virtual r_max kicked in once, exactly as designed.
- `rae_baseline` updated 0.0 → 0.074 (SPIRAL RAE EMA capturing Red's actual reward distribution).

Red side diversity:
- `combo_top1_share = 0.167` (1/6) — strategy combos are highly diverse, NOT a single attractor.
- `combo_entropy = 2.585`, `type_entropy = 2.661` — both high (n=8 sample).
- Strategies observed across rollouts: `aspect_ratio_distortion+color_manipulation`, `baseline_manipulation`, `3d_distortion+cherry_picking+color_manipulation+non_linear_scale` (4-mod), `non_linear_scale`, `3d_distortion+non_linear_scale+perspective_distortion` (3-mod), … This is the kind of variety the v17–v24m generative-Blue runs *never* sustained.

### 3.3 Comparison to v17–v24m (generative-Blue baseline)

Side-by-side on the Step 1 acceptance dimensions:

| Metric | v17–v24m typical | **Option A Step 1 (this run)** |
|---|---:|---:|
| Red's blue_conf distribution | bimodal {≈0.05, ≈0.95} | **0.417 – 0.996, std 0.22, no extremes** |
| GRPO advantage variance | ~0 (group collapse) | **std 1.12 (healthy)** |
| Red combo top-1 share | 0.55 – 1.0 | **0.167** |
| Red real-Blue rate | unknown — *never wired*; was always keyword (§5) | **6/8 = 75% real head; 25% keyword on parse-fail** |

### 3.4 Per-type confusion (worth flagging for Step 2)

All 6 rendered attacks scored `top_type = inverted_axis`, *regardless* of Red's actual `strategy_combo` (3d_distortion / baseline_manipulation / non_linear_scale / aspect_ratio_distortion / color_manipulation etc.). The head's *binary* signal is healthy (conf spans 0.417 – 0.996), but its *per-type* argmax has collapsed onto `inverted_axis` for these matplotlib-rendered Red charts.

Likely cause: the head was SFT-trained on Misviz-synth images only. Red's matplotlib renders look visually different enough that the encoder lands in a feature-space region the head maps to inverted_axis (which was already one of the head's top-precision categories: F1 0.645, recall 0.899 on Misviz test).

This does NOT block Step 1 (binary signal is what `r_learnability` consumes), but it's the primary motivation for Step 2's online BCE updates with Red's actual attacks in the training distribution — which will close the visual-domain gap.

---

## 4. Files changed

- [src/training/blue_inference_server.py](../../src/training/blue_inference_server.py): refactor — `render_attack_image` extracted as public helper.
- [src/training/blue_inference_server_head.py](../../src/training/blue_inference_server_head.py): NEW — head-based critique server (~430 lines).
- [src/training/adapter_swap_manager.py](../../src/training/adapter_swap_manager.py): `get_current_server_url()` added.
- [src/training/trainer.py](../../src/training/trainer.py): 3 new `TrainerConfig` fields, factory branch in `_ensure_adapter_swap_manager`, `blue_skip_training` paths in `_run_dual_grpo_epoch`, `blue_server_url` wiring at Step 1.
- [experiments/exp7_vl7b_adversarial.py](../../experiments/exp7_vl7b_adversarial.py): yaml→TrainerConfig for the 3 new fields.
- [experiments/configs/exp25grpo_pilot.yaml](../../experiments/configs/exp25grpo_pilot.yaml): NEW — 1-epoch Step 1 pilot.
- [experiments/v25cls_grpo_http_smoke.py](../../experiments/v25cls_grpo_http_smoke.py): NEW — HTTP smoke for `HeadInferenceServer`.

---

## 5. Existing-bug discovery (out of Step 1 scope but documented)

While wiring `blue_server_url` for Step 1 I confirmed that *dual-GRPO has never passed the URL to the Red worker* — meaning all v15-v24m Red rollouts have been computing `r_learnability` from the keyword heuristic (`_approximate_blue_confidence`) rather than from the live Blue critic, regardless of the experiment's stated "real Blue" status.

Implications:
- Red's policy gradients across v15–v24m saw a *static* blue_conf surrogate, not the evolving Blue.
- Many post-hoc "Blue caught X / missed Y" analyses based on Red's r_learnability dimension are reading the keyword surrogate, not Blue.
- The fix is the same 4-line `red_grpo_cfg["blue_server_url"] = manager.get_current_server_url()` change I added; it now activates for both `generative` (legacy) and `classifier_head` (Option A) backends.

This is a meaningful finding for the thesis. It does NOT explain the binary-collapse pathology (that originates in Blue's bimodal SFT data), but it does mean we should re-interpret prior "Red learns to fool Blue" claims as "Red learns to fool a keyword heuristic, then Blue trains separately and may or may not generalise to Red's evolved attacks."

---

## 6. Open questions / Step 2 hooks

If Step 1 passes:
- Step 2: enable online BCE on the head using Red's per-attack rendered images + Misviz `train_small` pool. 10-epoch pilot; track BalAcc trajectory.
- Question to lock: when do we hot-swap the head between epochs? Simplest is process restart (~30 s); in-process reload is faster but needs request-mutex.

If Step 1 fails:
- Most likely causes ranked: (a) AdapterSwap timeout on encoder load (>180 s startup timeout), (b) head-server NVML interaction during Red worker spawn, (c) ChartConfig dict round-trip mismatch on some Red completions causing `render_attack_image` to fall back excessively.
- Each has a known mitigation; I'll diagnose in the report after the run.

---

## 7. Status

**PASS — 2026-05-29 00:45:31.** All four Step 1 acceptance gates met. Ready for user confirmation to proceed to Step 2 (10-epoch pilot with online BCE head training).
