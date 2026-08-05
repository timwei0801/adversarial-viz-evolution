# Handoff — Continue W1/W2/W3 from 2026-05-22 14:58

**You are taking over from the previous Claude Code session.** All context below is what you need to know. Read this file in full before doing anything.

Working directory: `/mnt/nfs/maokao_3/adversarial-viz-evolution`
Server Python: `/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python`
Branch: `feature/v18-external-eval` (commits already pushed: 2f0dc88, c501a39, aaa076f)

---

## Mission (from user's task spec)

Six chart images were inspected by the user on Mac → revealed 6 root causes (P1-P6) that previous metrics missed. The plan is a 3-workflow conditional execution:

- **W1 (must do, NOW)**: switch external eval to Misviz-synth (matplotlib-rendered, balanced 850 valid + 1493 misleading, 2343 test samples). Isolates P3 (renderer shift Plotly/D3 → matplotlib), P4 (over-rule), P5 (label noise), P6 (LLM leakage).
- **W2 (conditional, if W1 BalAcc < 0.65)**: render-quality gate to catch garbage Red attacks (P1).
- **W3 (conditional, if W2 insufficient)**: Judge-2 reasoning-alignment agent to penalise Blue "蒙對" (guessing correctly with wrong reasoning, P2).

**Branching logic**:
- Misviz BalAcc ≥ 0.65 → skip W2/W3, go straight to thesis writing
- 0.55 ≤ Misviz BalAcc < 0.65 → do W2
- Misviz BalAcc < 0.55 → do W2 + W3

The user has authorized full autonomous execution. No time/cost constraints. They want periodic plain-language updates.

---

## What's been done (W1.0, W1.1, W1.2)

### W1.0 — Leakage check: LOW risk (PASS)
Memo: `docs/analysis/2026-05-22-w1-0-leakage-check.md`

Key finding: Misviz-synth uses Matplotlib renderer (paper abstract confirmed) and real-world data tables. The user's plan assumed WikiTableQuestions but the source is undisclosed in the repo README. Red Agent training is fully self-contained synthetic (no Statista, no WTQ, no overlap). 0 mentions of "statista" across `src/` and `experiments/`. **Safe to eval without filtering.**

### W1.1 — Download (in progress at handoff, see below)
Misviz-synth manifest is already cloned at `data/external/Misviz/arxiv2025-misviz/`. The 5 7z split files are being re-downloaded after a mis-mapping found in the first attempt.

**Key pitfall discovered**: TUdatalib page lists 5 files (data.7z.001, 003, 004, 005, 006 — NO 002). The HTML had 6 unique bitstream UUIDs, but ONE OF THEM IS BOGUS / not part of the multi-volume archive. First download attempt used all 6 UUIDs and extraction failed with "Data Error" on `data/misviz_synth/vis_output.tar.gz`.

**Correct mapping (from page HTML grep, verified)**:
```
data.7z.001 ← UUID 00590ca3-9680-4790-a877-3523eaf3d65d   (1000 MB)
data.7z.002 ← UUID 5f6474f8-ba11-44a4-b1a5-4e4d6b9efea6   (1000 MB, labeled 003 on page)
data.7z.003 ← UUID c3551979-d077-48c6-8d99-e2a38c40776d   (1000 MB, labeled 004 on page)
data.7z.004 ← UUID 19bcb35e-8965-4f51-b801-b821e85799e2   (1000 MB, labeled 005 on page)
data.7z.005 ← UUID 3fd25fb1-c28e-42c0-b66c-8e7743b88e0d   (52.06 MB, labeled 006 on page)
[BOGUS: 9a29f057-02db-454c-a773-986cba3a7957 — DO NOT USE]
```

The 5 splits are downloading to `data/external/Misviz/tudata/data.7z.001..005`. Monitor task `b7cs37yag` is tracking. Last seen: 592 MB at 14:57:50. Total expected: ~4.05 GB.

### W1.2 — Code complete
- `src/evaluation/benchmarks/misviz_synth.py` — `MisvizSynthDataset(root_dir, split="test", max_samples=None)` loader. Uses `EXTERNAL_MISLEADER_MAP` from `base.py` (already had Misviz entries from earlier v22 wave). Reports unmapped strings as warnings.
- `experiments/run_v18_external_eval.py` — added `--dataset misviz` choice. Output dataset label is `"MisvizSynth"`. Path defaults to `data/external/Misviz`.
- `experiments/analyze_w1_misviz_roc.py` — new ROC sweep script. Handles Misviz's mixed pos+neg in single file (vs ChartQA all-pos + HTP all-neg in two files). Computes recall, FPR, BalAcc, Youden J per threshold. Auto-prints branch decision.

These are NOT committed yet. Wait until W1.6 done.

---

## What to do next (when re-download completes)

### Step 1: Wait for download to complete

Monitor task `b7cs37yag` is running. Wait for `DL_DONE` event. Expected total ~4 GB, ~20 minutes.

When done, files should be:
```
data/external/Misviz/tudata/data.7z.001  (1.0 GB)
data/external/Misviz/tudata/data.7z.002  (1.0 GB)
data/external/Misviz/tudata/data.7z.003  (1.0 GB)
data/external/Misviz/tudata/data.7z.004  (1.0 GB)
data/external/Misviz/tudata/data.7z.005  (52 MB)
```

### Step 2: Extract 7z → vis_output.tar.gz → untar into extracted/png/

```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution/data/external/Misviz/tudata
rm -rf ../extracted && mkdir -p ../extracted
7z x data.7z.001 -o../extracted -y 2>&1 | tail -10
# Expect 5 files extracted: README.md, README.txt, LICENSE, download_misviz_images.py,
#   data/misviz/misviz.json, data/misviz_synth/misviz_synth.json,
#   data/misviz_synth/vis_output.tar.gz (5.3 GB compressed)

# Then untar the chart images
cd /mnt/nfs/maokao_3/adversarial-viz-evolution/data/external/Misviz/extracted/data/misviz_synth
tar -xzf vis_output.tar.gz
# Should produce png/ subdir with 57k images
ls png/ | wc -l  # expect ~57665

# Move png/ up to extracted/ so loader can find it (loader looks for root_dir/extracted/png/...)
mv data/misviz_synth/png ../../extracted/  # adjust paths if needed
```

**Verify the loader works:**
```bash
cd /mnt/nfs/maokao_3/adversarial-viz-evolution
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -c "
from src.evaluation.benchmarks.misviz_synth import MisvizSynthDataset
ds = MisvizSynthDataset('data/external/Misviz', split='test')
samples = list(ds)
print(f'Loaded {len(samples)} test samples')
print(f'First sample: {samples[0]}')
"
# Expect: 2343 samples (or close — manifest had 2343 records in test split)
```

If image count != 2343, investigate the path structure. The manifest's `image_path` field looks like `png/DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH_<uuid>.png`. The loader prepends `root_dir/extracted/` so the actual file should be at `data/external/Misviz/extracted/png/DISCRETIZE...png`.

### Step 3: Kill any existing vLLM, start vLLM with 6 adapters

```bash
# Kill any existing vLLM (be explicit with PID; check first)
ps aux | grep "vllm.entrypoints" | grep -v grep
# If running, kill the PID (user has authorized this earlier this session)

# Then run the prepared script
bash /tmp/start_vllm_w1_eval.sh
# Wait until ready
until curl -sf http://localhost:8001/v1/models > /dev/null 2>&1; do sleep 10; done
curl -s http://localhost:8001/v1/models | /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python -c "import sys, json; d=json.load(sys.stdin); [print(f'  - {m[\"id\"]}') for m in d['data']]"
```

Script `/tmp/start_vllm_w1_eval.sh` is already prepared. It mounts:
```
blue-v22-sft       (outputs/exp22_sft_capstone/v22_sft_seed42_ep1_20260520_202834/lora_adapter)
blue-v17           (outputs/exp17_diver_diversity/.../blue_grpo_v30_epoch29/lora_adapter)
blue-v18-s42       (outputs/exp18_postfix_full/.../seed42/blue_grpo_v30_epoch29/lora_adapter)
blue-v19d-s42      (outputs/exp19d_postfix_full/.../seed42/blue_grpo_v44_epoch29/lora_adapter)
blue-v22a-logloss  (outputs/exp22a_logloss_pilot/.../blue_grpo_v14_epoch9/lora_adapter)
blue-v22c-tent-only-c (outputs/exp22c_tent_only_c_pilot/.../blue_grpo_v12_epoch9/lora_adapter)
```
Port 8001, GPU 0, util 0.35, max-loras 8. All 6 paths verified existing.

### Step 4: Run batch Misviz eval on all 6 adapters

```bash
nohup bash /tmp/run_w1_misviz_evals.sh > /tmp/w1_master.log 2>&1 &
# This iterates 6 adapters sequentially, each writes
# experiments/results/phase_d/exp18_external_eval_misviz_<adapter>_n2343_<ts>.json
```

Set up a Monitor to watch progress. Each adapter ~2.5-3 hours (2343 samples × ~5s). Total ~17 hours. Don't poll; let Monitor notify.

Monitor command:
```
tail -F /tmp/w1_master.log 2>&1 | grep -E --line-buffered "(BEGIN|DONE|FAIL|COMPLETE)"
```

### Step 5: Run ROC analysis when all 6 evals done

```bash
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/analyze_w1_misviz_roc.py \
  --results-dir experiments/results/phase_d \
  --out-dir experiments/results/phase_d/analysis
# Prints comparison table + auto-detects branch decision
```

Outputs:
- `experiments/results/phase_d/analysis/misviz_roc_summary.json`
- `experiments/results/phase_d/analysis/misviz_multilabel_summary.json`
- Stdout: per-adapter table with `def_BalAcc`, `best_BalAcc`, `best_J`, `macro_F1`

### Step 6: Build 3-set comparison table (W1.5)

Combine:
- ChartQA+HTP from `experiments/results/phase_b/analysis/roc_summary.json` (15 adapters)
- Misviz from `experiments/results/phase_d/analysis/misviz_roc_summary.json` (6 adapters)

Write to `docs/analysis/2026-05-22-misviz-w1-final-comparison.md` with columns:
adapter | ChartQA+HTP best_J | ChartQA+HTP best_thr | Misviz best_BalAcc | Misviz best_J | Misviz best_thr | macro_F1

Highlight 5 adapters that overlap between both eval sets (v17, v18-s42, v19d-s42, v22a-logloss, v22c-tent-only-c). v22-sft is Misviz-only sanity check.

### Step 7: Write W1.6 report

Template at `docs/analysis/2026-05-22-w1-misviz-results.md`:

```markdown
# W1 — Misviz-synth Evaluation Results

## TL;DR
- 6 adapters on Misviz-synth (n=2343): mean BalAcc = X.XXX, max BalAcc = Y.YYY
- vs ChartQA+HTP mean BalAcc 0.47: Δ = +/- Z pp
- Best discriminator: <adapter> at threshold T
- **Branch decision: <SKIP W2/W3 (write thesis) / Do W2 / Do W2+W3>**

## Per-adapter results (Misviz-synth test, n=2343)
[table]

## Three-set comparison (5 overlapping adapters)
[table]

## P3/P4/P5/P6 evidence
- P3 renderer shift: Misviz BalAcc - ChartQA+HTP BalAcc = ...
- P4 over-rule: FPR on Misviz vs HTP (both have legitimate non-zero baselines): ...
- P5/P6: Misviz is programmatically generated → no LLM leakage or label noise; clean baseline

## Branch decision rationale
[depending on which decision triggered]
```

### Step 8: Branch — do W2 / W3 / nothing depending on Misviz BalAcc

See detailed specs in the user's original task message (full plan was provided). Key files for W2/W3:

**W2 implementation entry points (if needed)**:
- `src/training/render_validator.py` — new file, 6 failure modes (empty plot, no data marks, degenerate axis, overlapping labels, label overflow, legend covers data)
- `src/training/lora_subprocess_worker_grpo_red.py` — add `skip_from_group=True` on invalid renders
- `src/training/ngrpo_advantage.py` — filter `skip_from_group` samples; abort group if valid < 4
- Decisions D3 (lenient gate, only Critical), D4 (skip_from_group not reward=0), D7 (v22c-C as base) apply
- New config: `experiments/configs/exp22d_w2_render_gate.yaml`

**W3 implementation entry points (if needed)**:
- Judge model: Qwen2.5-VL-7B base instruct (D5). On SAME vLLM, call `model="Qwen/Qwen2.5-VL-7B-Instruct"` (NO LoRA) — DO NOT start a separate vLLM instance (saves 28 GB GPU)
- D6: only Judge-2 (reasoning alignment), no Judge-1
- Calibration gate FIRST (50 samples: 20 misleading + 20 normal + 10 garbage from v22c-C ep9). Pass criteria:
  - misleading mean reasoning_alignment > 0.7
  - normal mean reasoning_alignment < 0.5
  - garbage rationale contains "unclear/cannot determine"
- New config: `experiments/configs/exp22e_w3_judge2.yaml`

### Step 9: Final wrap-up

1. **Memory updates**:
   - New `project_2026_05_22_six_image_diagnosis.md` (P1-P6 findings)
   - New `project_misviz_eval.md` (Misviz pipeline + numbers)
   - (if W2) `project_render_quality_gate.md`
   - (if W3) `project_judge2_agent.md`
   - Update `MEMORY.md` index (one-line < 150 chars)
   - **Supersede old**: `project_2026_05_19_state_summary.md` → add `[SUPERSEDED 2026-05-22]` prefix (claim of glass ceiling refuted)
   - Note: actual memory file naming uses `project_*` with underscores; `ls /mnt/nfs/maokao_3/.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/` to verify exact filenames before supersede.

2. **ADRs**:
   - `docs/decisions/2026-05-22-misviz-as-primary-eval.md`
   - (if W2) `docs/decisions/2026-05-22-render-quality-gate.md`
   - (if W3) `docs/decisions/2026-05-22-judge2-agent.md`

3. **Commits** (follow conventional commit style from recent commits):
   - feat: W1.2 Misviz-synth eval pipeline (loader + analyzer)
   - data: W1 Misviz-synth 6-adapter eval results (~few MB JSON)
   - docs: W1 results + branch decision memo + ADR
   - (if W2/W3 done) feat: W2/W3 implementation + data + docs
   - Always include `Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>`
   - Don't add `outputs/exp22*/` to git (model binaries)
   - Don't add `data/external/Misviz/extracted/png/` (57k images, ~10 GB)
   - Don't add `data/external/Misviz/tudata/*.bin` (raw downloads, 4 GB)
   - Push to `feature/v18-external-eval`

---

## All key facts you need

### Adapter paths (verified to exist)
| Name | Path |
|---|---|
| blue-v22-sft | outputs/exp22_sft_capstone/v22_sft_seed42_ep1_20260520_202834/lora_adapter |
| blue-v17 | outputs/exp17_diver_diversity/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v30_epoch29/lora_adapter |
| blue-v18-s42 | outputs/exp18_postfix_full/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v30_epoch29/lora_adapter |
| blue-v19d-s42 | outputs/exp19d_postfix_full/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v44_epoch29/lora_adapter |
| blue-v22a-logloss | outputs/exp22a_logloss_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v14_epoch9/lora_adapter |
| blue-v22c-tent-only-c | outputs/exp22c_tent_only_c_pilot/blue-agent-evolved_lora_checkpoints_seed42/blue_grpo_v12_epoch9/lora_adapter |

### Misviz-synth manifest facts (verified)
- 57,665 total records
- Test split: 2,343 (850 valid + 1493 misleading)
- 12 misleader types confirmed
- Matplotlib renderer
- Multi-label (`misleader: [...]`)
- License CC-BY-SA 4.0 (data), Apache-2.0 (code)

### Misviz → MisleaderType mapping (already in `src/evaluation/benchmarks/base.py::EXTERNAL_MISLEADER_MAP`)
| Misviz string | Mapped to | Confidence |
|---|---|---|
| truncated axis | TRUNCATED_AXIS | HIGH |
| inverted axis | INVERTED_AXIS | HIGH |
| dual axis | DUAL_AXIS_MANIPULATION | HIGH |
| 3d | THREE_D_DISTORTION | HIGH |
| inconsistent tick intervals | INCONSISTENT_INTERVALS | HIGH |
| inconsistent binning size | BINNING_MANIPULATION | HIGH |
| misrepresentation | MISREPRESENTATION | HIGH |
| inappropriate use of line chart | CHART_TYPE_MISMATCH | MEDIUM |
| inappropriate use of pie chart | CHART_TYPE_MISMATCH | MEDIUM |
| inappropriate axis range | NON_LINEAR_SCALE | MEDIUM |
| discretized continuous variable | BINNING_MANIPULATION | MEDIUM |
| inappropriate item order | AGGREGATION_DECEPTION | LOW |

### Decisions already pinned (don't re-debate)
- D1: W1 first, branch on results
- D2: Done (LOW leakage)
- D3: C-gate lenient (Critical only)
- D4: skip_from_group, not reward=0
- D5: Judge = Qwen2.5-VL-7B base (NOT another LoRA)
- D6: Only Judge-2 (reasoning alignment)
- D7: W2/W3 use v22c-C as base
- D8: 6 adapters (v22-sft sanity + 5 main)
- D9: Full test set 2343

### Critical bugs to avoid (learned the hard way this session)
1. **Don't trust `--max-loras 4` default** — set 8+ for 6 adapters
2. **Don't try to load Judge as separate vLLM instance** — call base model name on existing vLLM
3. **dual_grpo path uses `_build_red_prompts_v15`** in trainer.py, not the single-grpo `_build_red_prompts`. Any new prompt metadata fields must be added to BOTH.
4. **Final reward clip in lora_subprocess_worker_grpo_red.py** is `[0,1]` by default; if doing trap_aware-style asymmetric Red rewards, MUST relax to `[-1,1]` or negative penalties silently zero out
5. **Page may list files with non-sequential names** (data.7z.001, 003, 004, 005, 006 — no 002 displayed) — but the actual archive expects sequential. Don't blindly grep HTML for download links; verify against the file display list

### Background tasks active at handoff
- Monitor `b7cs37yag`: tracking re-download of 5 splits. Should fire `DL_DONE` event when complete (~14:58 + 25 min = ~15:25).

### Files modified in this session (NOT yet committed)
- `src/evaluation/benchmarks/misviz_synth.py` (new)
- `experiments/run_v18_external_eval.py` (added --dataset misviz)
- `experiments/analyze_w1_misviz_roc.py` (new)
- `docs/analysis/2026-05-22-w1-0-leakage-check.md` (new)
- `docs/handoff/2026-05-22-w1-handoff-to-next-claude.md` (this file)
- `data/external/Misviz/` (cloned repo + tudata/ downloads — gitignore-worthy)

---

## Time accounting if you care

Roughly remaining:
- Re-download: ~15 min from handoff (already 25% done)
- Extract + untar: ~10 min
- vLLM startup with 6 LoRAs: ~5 min
- 6-adapter eval: **~15-17 hours** (this is the long pole)
- Analysis: ~5 min
- W1.6 report: ~30 min
- (Conditional) W2: ~1 day
- (Conditional) W3: ~1 day
- Final memory/ADR/commits: ~30 min

User says don't worry about time. But be aware the eval phase is the dominant chunk.

---

## How to talk to the user

- White-language updates (Mandarin/Taiwanese style), brief
- Reference file paths with markdown links like [path](path)
- When in doubt, periodically report state; don't ask routine questions
- User says: "不需要管時間、用量等等 只要朝目標開發到最好即可"
- Auto mode is active — proceed without asking for routine decisions
