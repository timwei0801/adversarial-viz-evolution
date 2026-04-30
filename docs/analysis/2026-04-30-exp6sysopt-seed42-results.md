# Exp6sysopt seed 42 — Training Results Analysis

**Date**: 2026-04-30
**Branch**: feature/vl7b-adversarial @ 3b96897
**Run**: 2026-04-29 01:40:03 → 2026-04-30 02:09:40 (24.49h, early-stopped at epoch 45)
**Comparison baseline**: exp5e seed 42

---

## 1. TL;DR

**Mixed result**: training mechanics improved substantially (curriculum reached L4 for the first time, max Red WR 18%, vLLM stable across 9 LoRA rounds), but the **headline acceptance criteria did not all pass**:

| # | Criterion | Status | Detail |
|---|---|---|---|
| 1 | L2 attractor identity changed | ⚠ TECHNICAL PASS | Top-1 became `color+truncated` instead of `baseline+color+truncated` — but ONLY because修1 removed BASELINE_MANIPULATION from y_axis.min_value signature. The underlying chart_config attractor (`color.scheme` + `y_axis.min_value`) is essentially **unchanged**. |
| 2 | ≥3 of {cherry, outlier, baseline} >2% | **FAIL** | cherry_picking 10.4% ✓ (but via x_axis edits, not data layer) — outlier_hiding 0.0% ✗ — baseline_manipulation 0.0% ✗ |
| 3 | L2 top-1 share < 35% | **FAIL** | 57.4% (was 56.5%; barely moved) |

**Bottom line**: `exp5e → exp6sysopt` improved curriculum dynamics dramatically (L2 → L4, +2 levels) but **did NOT break the chart_config attractor**. The `data.*` freeform fields appear to have been unused or untracked.

---

## 2. Training Statistics

| Metric | Value |
|---|---|
| Total epochs | 46 (cold-start + 0..45) |
| Final curriculum level | **L4** (exp5e: L2) |
| Curriculum advances | **3** (L1→L2→L3→L4) (exp5e: 0–1) |
| Curriculum regressions | 0 |
| Max blue accuracy | 0.870 (epoch 6, 27) |
| Min blue accuracy | 0.667 (epoch 10) |
| Final blue accuracy | 0.838 |
| Max red WR | **0.180** (L1 epoch 11) (exp5e: ~5–15%) |
| Mean red WR | 0.070 |
| Total attack episodes | 3611 (after excluding 943 negative samples) |
| Blue LoRA rounds | 4 (v1@9, v2@19, v3@29, v4@39) |
| Red LoRA rounds | 5 (cold@0, v2@14, v3@24, v4@34, v5@44) |
| Finetune rollbacks | 0 |
| Tracebacks / OOM / CUDA error | 0 |

**vLLM stability** (修3): 9 LoRA finetune rounds completed without rollback or memory leak. The class-level `_shared_adapters` registry held cleanly across Red↔Blue restarts.

---

## 3. Combo Distribution by Curriculum Level

### Level 1 (1251 attacks)
| % | Combo |
|---|---|
| 11.3% | color_manipulation + truncated_axis |
| 7.8% | color_manipulation + missing_axis_labels |
| 6.5% | color_manipulation + non_linear_scale |
| 6.4% | aspect_ratio_distortion |
| 5.4% | color_manipulation |

L1 is broad — exploration phase working as intended.

### Level 2 (943 attacks) — **HEADLINE LEVEL**
| % | Combo |
|---|---|
| **57.4%** | **color_manipulation + truncated_axis** |
| 5.1% | cherry_picking + color_manipulation + truncated_axis |
| 4.5% | color_manipulation + non_linear_scale + truncated_axis |
| 2.8% | color_manipulation + missing_axis_labels + truncated_axis |
| 2.4% | cherry_picking + truncated_axis |

**vs exp5e seed 42 L2**: 56.5% (`baseline+color+truncated`).
**Δ: +0.9 percentage points** — barely moved.

The "attractor change" is illusory: 修1 just removed the bookkeeping bug that was double-counting `y_axis.min_value` as both TRUNCATED_AXIS and BASELINE_MANIPULATION. The actual `chart_config` modification pattern Red converges to (color.* + y_axis.min_value) is **identical to exp5e**.

### Level 3 (949 attacks)
54.7% color+truncated. Δ vs exp5e: −1.2pp.

### Level 4 (468 attacks) — first time reached
53.8% color+truncated. exp5e never got here, so no direct comparison; but the attractor share is steady ~55% across L2-L4.

---

## 4. Per-Type Frequency (3611 attacks)

| % | Type |
|---|---|
| 64.8% | color_manipulation |
| 10.4% | cherry_picking |
| 9.1% | 3d_distortion |
| 6.8% | aspect_ratio_distortion |
| 2.4% | non_linear_scale |
| 2.1% | truncated_axis |
| 1.6% | missing_axis_labels |
| <1% each | inconsistent_intervals, legend_manipulation, inverted_axis, misrepresentation, misleading_annotation, context_omission |
| **0** | **outlier_hiding** |
| **0** | **baseline_manipulation** |

13 / 28 misleader types appeared (vs exp5e 15/28 — slightly worse).

---

## 5. Why Did the Data-Layer Manipulators Stay at 0%?

This is the most important diagnostic finding. Two hypotheses:

### H1 (most likely): The LLM never emitted `data.*` fields
The freeform prompt in `freeform_manipulator.py` lists `data.cherry_pick_keep_ratio`, `data.outlier_iqr_multiplier`, `data.baseline_shift_ratio` in the allowed-fields whitelist. But the LLM (Qwen2.5-VL-7B) may have:
- Not understood these were available as actions
- Defaulted to chart_config edits because that's what the cold-start SFT data taught it
- Found chart_config edits sufficient to score reward (Red WR 18% on L1, ~7% on L2 — fits the existing reward landscape)

### H2: The LLM emitted them but they don't show in misleader_type
**Confirmed real bug**: `NoveltyClassifier._FIELD_TYPE_SIGNATURES` has no entries for `data.*` paths. Even if the LLM emitted `data.cherry_pick_keep_ratio: 0.2` and `CherryPickingManipulator.apply_with_data` ran, the resulting `misleader_type` recorded in episodes_*.json would default to `MISREPRESENTATION` (the fallback for unmatched modifications) — making the data-layer use **invisible in our metrics** even if it happened.

### To distinguish: need server stdout log
The training stdout (`logs/exp6sysopt/seed42_20260429_014003.log`) was **not synced** because rsync only fetched `logs/exp6sysopt_vl7b_adversarial_seed42/`. That log would contain DEBUG-level messages like
`Applied data modification: data.cherry_pick_keep_ratio = 0.X` if the LLM actually emitted them.

**Action item**: pull the stdout log from server (one rsync command, see §8) to determine whether 修7 was exercised at all or just untracked.

Either way, **修7 needs follow-up work**:
- If H1: cold-start SFT data needs examples with `data.*` fields, or the prompt needs stronger demonstration / explicit "you must try data manipulations".
- If H2: extend `_FIELD_TYPE_SIGNATURES` with `data.cherry_pick_keep_ratio → CHERRY_PICKING` etc. (small fix).

---

## 6. What Worked

Despite the failed acceptance, real wins:

1. **Curriculum dynamics unblocked**: L1 → L4 trajectory is the first time any run got past L2. exp5/5b/5c/5d/5d2/5e were all stuck at L2.
2. **Red learnability v2 (修5)** plus Blue threshold 0.4 (修4) broke the threshold deadlock: Blue floor dropped to 0.667 (was ~0.75) and Red WR ceiling raised to 18% (was ~15%).
3. **修3 vLLM adapter cleanup** held across 9 LoRA rounds without leaks. Zero rollbacks vs occasional rollbacks in earlier exps.
4. **修1 bookkeeping fix** correctly stopped the BASELINE_MANIPULATION false positive.
5. **修6 manipulators** are correctly registered and pass all 33 unit tests — they just weren't reached by the freeform LLM.

---

## 7. Why the Attractor Persists

The chart_config attractor (color.* + y_axis.min_value) reflects:

- **It's the cheapest deception**: change two fields, get a misleading chart that renders. Cherry-picking via `x_axis.min/max` (which IS used 10.4%) requires more reasoning about which range hides which trend.
- **It's the cold-start SFT distribution**: Red was trained on examples that lean toward color + axis edits.
- **The reward landscape rewards it**: Blue's confidence is moderate (~0.5–0.6) on this combo, putting it near the learnability boundary even with v2 reward. So it pays well.

Breaking this attractor needs more than action-space expansion — it needs **demonstrations of alternative attacks in the cold-start SFT** AND/OR a **diversity bonus that scales with type novelty** (the existing `R_diversity` is only 0/1).

---

## 8. Recommended Next Steps (in priority order)

### A. Immediate diagnostic (5 minutes)
Pull the server stdout log to confirm H1 vs H2:
```bash
rsync -avz \
  maokao_3@163.13.196.166:/mnt/nfs/maokao_3/adversarial-viz-evolution/logs/exp6sysopt/ \
  ./logs/exp6sysopt/
```
Then:
```bash
grep -c "data.cherry_pick\|data.outlier\|data.baseline" logs/exp6sysopt/seed42_*.log
grep -c "Applied data modification" logs/exp6sysopt/seed42_*.log
```
- count == 0 → H1 confirmed (LLM never tried)
- count > 0 → H2 confirmed (used but untracked)

### B. Small surgical fix for 修7 observability (20 minutes)
Add `data.*` paths to `_FIELD_TYPE_SIGNATURES`:
```python
"data.cherry_pick_keep_ratio": [MisleaderType.CHERRY_PICKING],
"data.outlier_iqr_multiplier": [MisleaderType.OUTLIER_HIDING],
"data.baseline_shift_ratio":   [MisleaderType.BASELINE_MANIPULATION],
```
This makes future runs report the data-layer types correctly even without H1 vs H2 resolution.

### C. Cold-start SFT expansion (1-2 days)
Augment `data/red_agent_coldstart_sft.jsonl` with ≥30 examples that use each of the three data fields, with a chain-of-thought reasoning explaining why dropping rows / hiding outliers / shifting baseline is more deceptive. This is the strongest lever for breaking the attractor — Red learns from examples, not just from rewards.

### D. Don't run seed 123/456 yet
Reproducing the same partial result on two more seeds wastes 50 hours. Address (B) and (C) first, then re-run seed 42 to validate the fix has the intended effect, THEN replicate on 123/456.

### E. Optional: tighten diversity reward
The current `R_diversity = 1 if novel else 0` doesn't reward "new TYPE" — only "new combo". Switch to a continuous bonus proportional to `1 / sqrt(type_count_in_window)` so Red gets more reward for using less-common types.

---

## 9. Acceptance Criteria — Final Verdict

| # | Criterion | Status | Note |
|---|---|---|---|
| 1 | L2 attractor identity changed | ⚠ Technical pass / Spirit FAIL | Bookkeeping fix only |
| 2 | ≥3 zero-rate types now >2% | ❌ FAIL | 1/3 (cherry, but via wrong path) |
| 3 | L2 top-1 < 35% | ❌ FAIL | 57.4% (Δ +0.9pp vs 56.5%) |

**Recommendation**: don't write paper findings claiming "exp6sysopt broke the attractor". The headline is **"curriculum dynamics fixed; attractor structurally robust to action-space + reward fixes alone — needs SFT-level intervention"**. That's still publishable as a finding.
