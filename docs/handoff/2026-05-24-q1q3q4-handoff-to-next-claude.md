# Handoff — Continue Q1/Q4 from 2026-05-24 ~18:30

**You are taking over from the previous Claude Code session.** Read this file completely before any action.

Working directory: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
Python: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`
Branch: `feature/v18-external-eval` (latest pushed commit: **d081891**)

## Auto mode + user constraint

The user activated auto mode and said: **"不要管時間、token 等等 完整的完成最重要。最終目標是優化好對抗式訓練使效果變好"**. Proceed without asking for routine decisions. Don't take destructive actions without confirming.

---

## What this is

3-phase optimization attempt aimed at the bottlenecks identified in `project_w1_w2_renderer_finding` memo:

| Phase | What | Status | Risk |
|---|---|---|---|
| Q1 | Class balance (50/50) + symmetric reward weights | code DONE, training in progress | low |
| Q3 | Two-pass calibrated probability (Yes/No logits) | code DONE, **FAIL** (logged) | n/a |
| Q4 | ChartConfig schema parity with Misviz (4 new fields) | code DONE, SFT v6 ready | medium |

All code is committed (d081891) and pushed. Only training runs and evals are pending.

---

## Current background state (CRITICAL — check first)

### Active processes
- **v23a Q1 pilot training** — `python experiments/exp7_vl7b_adversarial.py --config exp23a_balanced_pilot.yaml --seed 42`
  - PID `1522013` (verify with `ps -p 1522013` — may have finished by the time you read this)
  - Started 18:02, log at `/tmp/v23a_train.log`
  - As of last check: epoch 6/10 done at 18:24, estimated finish ~18:35
  - Output adapter (after completion):
    `outputs/exp23a_balanced_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter`
  - Result JSON: `experiments/results/exp23a_balanced_pilot_seed42_<ts>.json`

### Active Monitor
- Task `bvsvibr8e` (persistent) — `tail -F /tmp/v23a_train.log | grep ... (Epoch [0-9]+ END | Phase 1 complete | ...)`
- Will fire when v23a finishes. Stop it after with `TaskStop(task_id="bvsvibr8e")`.

### Files modified this session (all committed at d081891)
**Q3 calibration:**
- `src/llm/base.py` — added `LLMResponse.first_token_logprobs`
- `src/llm/vllm_client.py` — `generate()` + `generate_with_vision()` accept `logprobs=True, top_logprobs=20`
- `src/agents/blue_agent/calibration.py` (NEW) — `extract_calibrated_prob`, `TemperatureCalibrator`, `calibration_report`
- `src/agents/blue_agent/reasoner.py` — added `CALIBRATION_PROMPT` (separate from `REASONING_PROMPT`, latter unchanged)
- `src/agents/blue_agent/vision_analyzer.py` — added `extract_yes_no_prob()` method (short 1-token vision call)
- `src/agents/blue_agent/agent.py` — `DetectionResult.calibrated_confidence`; `detect()` calls `_run_calibration_pass_sync()` after main pipeline
- `src/evaluation/metrics.py` + `src/evaluation/transfer_test.py` — propagate `calibrated_confidence` to per_sample_predictions

**Q4 schema:**
- `src/data/chart_config.py` — 4 new fields: `AxisConfig.scale_warp_threshold/multiplier`, `ColorConfig.discretize_continuous/n_bins`, `ChartConfig.data_sort_order/binning_intervals`
- `src/rendering/matplotlib_renderer.py` — `_apply_scale_warp`, `_apply_color_discretize`, `_apply_data_sort_order` helpers + wired into `render()` and `_configure_axes()`
- `src/agents/red_agent/freeform_manipulator.py` — 8 new entries in `ConfigFieldMapper.ALLOWED_FIELDS`
- `data/red_agent_coldstart_sft_v6.jsonl` (NEW) — 560 records = 360 v5 + 200 augmentation (50 per new misleader)

**Configs:**
- `experiments/configs/exp23a_balanced_pilot.yaml` — Q1 pilot (currently training)
- `experiments/configs/exp24a_q4_schema_pilot.yaml` — Q4 pilot (ready to launch after Q1 done)

---

## Pre-baked decisions (don't re-debate)

1. **Q3 is FAILED — do not retry.** 200-sample mixed test on `blue-v19d-s42` (best W1 adapter) gave:
   - Text confidence: AUC 0.678, Brier 0.153
   - Calibrated (Yes/No): AUC 0.449 (**worse than random**), Brier 0.722
   - Root cause: short Yes/No prompt drives the v17-v22d LoRAs off their JSON-output distribution
   - Implication: text confidence is the better signal we have; calibration via two-pass vision doesn't work for these adapters
   - Write this up in final memo. Do NOT spend more GPU on Q3.

2. **Q3 code stays committed** — it's a valid negative finding for the thesis ("LoRA policy path-dependent on prompt format") and the infrastructure (`first_token_logprobs`, `extract_calibrated_prob`) is reusable if anyone tries again.

3. **v22c-C base preserved bug:** the `red_learnability_shape: "tent"` line in `experiments/configs/exp22c_tent_only_c_pilot.yaml` was indented inside `metrics:` instead of `reward:`, so it never activated. exp23a and exp24a both inherit this (no-op) so apples-to-apples comparison with v22d holds.

4. **NVML/driver mismatch workaround required:** always launch vLLM and training with `PYTHONPATH=/tmp/nvml_shim_path`. The shim is `sitecustomize.py` that patches `vllm.third_party.pynvml` to back NVML calls onto torch. Persistent until server reboot.

5. **Use exp7 launcher, not run_experiment.py:**
   ```bash
   PYTHONPATH=/tmp/nvml_shim_path \
   /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
     experiments/exp7_vl7b_adversarial.py \
     --config experiments/configs/<config>.yaml \
     --seed 42
   ```

---

## What to do next (in order)

### Step 0 — Wait for Q1 v23a training to finish

Monitor `bvsvibr8e` will fire on each epoch. After epoch 9 (look for `Epoch 9 END`) and `Phase 1 complete` / `Results saved`, training is done. Verify with:
```bash
ls outputs/exp23a_balanced_pilot/blue-agent-evolved_lora_checkpoints_seed42/ | grep epoch9
ls experiments/results/exp23a_balanced_pilot_seed42_*.json
```
If process died early, check `/tmp/v23a_train.log` for tracebacks.

After confirming v23a done, run `TaskStop(task_id="bvsvibr8e")`.

### Step 1 — Eval v23a (Q1) on Misviz

This is the GO/NO-GO test for Q1.

```bash
# Start vLLM with v23a + v22d adapters (for comparison)
cat > /tmp/start_vllm_q1_eval.sh << 'EOF'
#!/bin/bash
ROOT=/mnt/nfs/maokao_3/adversarial-viz-evolution
PYTHONPATH=/tmp/nvml_shim_path \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-VL-7B-Instruct --enable-lora --max-lora-rank 16 --max-loras 4 \
  --max-model-len 8192 \
  --lora-modules \
    blue-v22d=$ROOT/outputs/exp22d_w2_render_gate_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter \
    blue-v23a=$ROOT/outputs/exp23a_balanced_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter \
  --port 8001 --dtype bfloat16 --gpu-memory-utilization 0.35 \
  > /tmp/vllm_q1_eval.log 2>&1 &
echo "PID=$!"
EOF
chmod +x /tmp/start_vllm_q1_eval.sh
bash /tmp/start_vllm_q1_eval.sh
# wait for ready (until curl works)
until curl -sf http://localhost:8001/v1/models > /dev/null 2>&1; do sleep 15; done
echo "vLLM ready"
```

Then run v23a Misviz eval (~3.5h):
```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
nohup /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/run_v18_external_eval.py \
  --adapter blue-v23a --dataset misviz --out-dir experiments/results/phase_d \
  > experiments/results/phase_d/run_blue-v23a_misviz.log 2>&1 &
echo "Q1 eval PID=$!"
```

Monitor with `tail -F` filter on `Progress (500|1000|1500|2000|2343)/`.

When done, run ROC analysis:
```bash
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/analyze_w1_misviz_roc.py \
  --results-dir experiments/results/phase_d \
  --out-dir experiments/results/phase_d/analysis
```

**Q1 PASS criteria:** Misviz BalAcc > 0.58 OR Youden J > 0.15 (vs W1 best v19d-s42 BalAcc 0.5563 / J +0.113).

### Step 2 — Train Q4 v24a pilot

This is the schema-expansion experiment. Important: requires v23a training to FREE the GPU first.

```bash
# Kill eval vLLM to free GPU 0 for training
ps aux | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | xargs -r kill
sleep 3

# Launch v24a training
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
PYTHONPATH=/tmp/nvml_shim_path \
nohup /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
  experiments/exp7_vl7b_adversarial.py \
  --config experiments/configs/exp24a_q4_schema_pilot.yaml \
  --seed 42 \
  > /tmp/v24a_train.log 2>&1 &
echo "v24a training PID=$!"
```

Set Monitor:
```python
Monitor(
  command='tail -F /tmp/v24a_train.log 2>&1 | grep --line-buffered -E "(Epoch [0-9]+ END|TRAIN COMPLETE|Phase 1 complete|Results saved|ERROR|Traceback)"',
  description="Watch v24a Q4 training",
  timeout_ms=3600000,
  persistent=True,
)
```

10-ep pilot takes ~30 min based on v23a timing. After Epoch 9 END, training done.

### Step 3 — Eval v24a (Q4) on Misviz

Same flow as Step 1 but for v24a. Restart vLLM with both v23a and v24a loaded so you can compare side-by-side:
```bash
# After v24a training done:
ps aux | grep "vllm.entrypoints" | grep -v grep | awk '{print $2}' | xargs -r kill
sleep 3
# Start vLLM with v23a + v24a + best-W1 (v19d-s42) for full comparison
cat > /tmp/start_vllm_q4_eval.sh << 'EOF'
#!/bin/bash
ROOT=/mnt/nfs/maokao_3/adversarial-viz-evolution
PYTHONPATH=/tmp/nvml_shim_path \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-VL-7B-Instruct --enable-lora --max-lora-rank 16 --max-loras 4 \
  --max-model-len 8192 \
  --lora-modules \
    blue-v19d-s42=$ROOT/outputs/exp19d_postfix_full/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v44_epoch29/lora_adapter \
    blue-v23a=$ROOT/outputs/exp23a_balanced_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter \
    blue-v24a=$ROOT/outputs/exp24a_q4_schema_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter \
  --port 8001 --dtype bfloat16 --gpu-memory-utilization 0.35 \
  > /tmp/vllm_q4_eval.log 2>&1 &
echo "PID=$!"
EOF
chmod +x /tmp/start_vllm_q4_eval.sh
bash /tmp/start_vllm_q4_eval.sh
until curl -sf http://localhost:8001/v1/models > /dev/null 2>&1; do sleep 15; done

# Then eval v24a
nohup /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/run_v18_external_eval.py \
  --adapter blue-v24a --dataset misviz --out-dir experiments/results/phase_d \
  > experiments/results/phase_d/run_blue-v24a_misviz.log 2>&1 &
```

**Q4 PASS criteria:** Misviz BalAcc > 0.60 OR Youden J > 0.18.

### Step 4 — Final analysis + memo + commits

After both Q1 and Q4 evals done:

1. Re-run ROC analyzer to include all new adapters:
   ```bash
   /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/analyze_w1_misviz_roc.py \
     --results-dir experiments/results/phase_d \
     --out-dir experiments/results/phase_d/analysis
   ```

2. Write final memo `docs/analysis/2026-05-24-q1q3q4-final-result.md` with:
   - Q1 result (v23a vs v22d vs W1 best v19d-s42)
   - Q3 negative finding (200-sample test data)
   - Q4 result (v24a vs v23a — gain from schema expansion?)
   - 5-overlap mean comparison table
   - Updated branch decision

3. Update memory:
   - Edit `/mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/MEMORY.md` to add an index line for the new finding
   - Create `project_q1q3q4_results.md` memory file with the headline numbers

4. Commit:
   - JSON results + analysis dir
   - Final memo
   - Push to `feature/v18-external-eval`

---

## Reference — key numbers (W1 + W2 + Q3 baseline)

| Adapter | Misviz BalAcc | Misviz Youden J | Notes |
|---|---|---|---|
| blue-v17 | 0.5461 | +0.0922 | baseline |
| blue-v18-s42 | 0.5459 | +0.0917 | |
| **blue-v19d-s42** | **0.5563** | **+0.1126** | W1 best |
| blue-v22a-logloss | 0.5527 | +0.1054 | |
| blue-v22c-tent-only-c | 0.5445 | +0.0890 | W2 base |
| blue-v22-sft | 0.5023 | +0.0047 | under-flagger sanity |
| blue-v22d | 0.5451 | +0.0901 | W2 — marginal vs v22c-C |

Q3 200-sample test (blue-v19d-s42, balanced 160 mis / 40 val):
- TEXT confidence: AUC **0.678**, Brier **0.153**, separation +0.186
- CALIBRATED (Yes/No vision): AUC **0.449** (sub-random), Brier **0.722**, separation +0.002

---

## Important gotchas

1. **The render `'category'` error in training logs is pre-existing**, not caused by Q4 changes. Look for actual exceptions (`Traceback`) not just `ERROR`.

2. **YAML structure trap:** In all `exp*.yaml` files, `red_learnability_shape` and Q1+Q4 reward fields MUST be inside `reward:` block (NOT `metrics:`). exp7_vl7b_adversarial.py reads them via `reward.get(...)`.

3. **vLLM startup with new adapters:** If you add a new adapter path to the launch script, the `--max-loras` limit must be ≥ number of adapters. Default 4 is fine for our case.

4. **Renderer changes are additive — won't break old configs:** every new ChartConfig field has a default of None/False that mirrors the old behaviour. Existing v17-v22d adapter checkpoints still work without re-training.

5. **Q3 calibrated_confidence will be present in NEW eval JSONs but None in old ones.** The analyze_w1_misviz_roc.py reads from `confidence` field (text) by default — calibrated is in a separate field that you can analyze for Brier/ECE but should NOT swap into the existing AUC computation since it's known to be uncalibrated.

6. **Time budget for sub-steps:**
   - v23a training (remaining 4 epochs): ~12 min
   - v23a Misviz eval: ~3.5 h
   - v24a training: ~30 min
   - v24a Misviz eval: ~3.5 h
   - Analysis + memo + commits: ~1 h
   - **Total remaining: ~9 h**

---

## Files to reference

- W1 memo: `docs/analysis/2026-05-22-w1-misviz-results.md`
- W2 memo: `docs/analysis/2026-05-24-w2-render-gate-result.md`
- v22 final synthesis: `docs/analysis/2026-05-21-v22-final-synthesis.md` (now superseded but historically important)
- Memory key entry: `/mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/project_w1_w2_renderer_finding.md`
- NVML shim: `/tmp/nvml_shim_path/sitecustomize.py`

---

## When to write final memo (Step 4)

After all evals done, the memo should answer 3 questions:

1. **Did Q1 (data balance) move the needle?**
   - Compare blue-v23a BalAcc/J to v22d (same base + W2)
   - If Δ > +0.02 BalAcc → real signal
   - If Δ < +0.01 → reward-shape change too dilute at 10 ep

2. **Did Q4 (schema expansion) move the needle further?**
   - Compare blue-v24a to blue-v23a
   - Check Red's emission of new fields in v24a training log
   - Per-type macro_F1 — did the 4 new misleader types' detection improve?

3. **Combined: best new adapter vs W1 best?**
   - If best new BalAcc > 0.60 → significant improvement, expand to 3-seed full
   - If 0.55-0.60 → modest improvement, document and stop
   - If < 0.55 → regression, document as another bottleneck (e.g. "schema added but data still abstract")

---

End of handoff. Hand off cleanly: pause polling, write the memo, commit, push, then either resume into Q4 training (if user wants) or stop.
