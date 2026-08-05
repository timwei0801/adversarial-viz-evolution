# W1.0 — Misviz-synth Leakage Risk Check

**Date**: 2026-05-22
**Status**: PASS — LOW leakage risk. Proceed to W1.1 (download).

---

## Verdict

**Risk level: LOW. No filtering needed. Safe to use the full Misviz-synth test split.**

---

## Investigation

### 1. Misviz-synth source (from GitHub https://github.com/UKPLab/arxiv2025-misviz)

- **Renderer**: Matplotlib (explicitly confirmed in paper abstract)
- **Underlying data**: "real-world data tables" — specific corpus not named in repo README, but described as programmatically sampled tables paired with synthetic misleader injection
- **Size**: 51,665 total synthesised visualisations (split sizes not exposed at README level — confirm from manifest after download)
- **Schema**: per-image multi-label `"misleader": [...]` over 12 misleader types
- **License**: CC-BY-SA 4.0 (data), Apache-2.0 (code) — compatible with thesis use; cite Tonglet et al. 2025 (arXiv:2508.21675)

### 2. Red Agent training data inventory (audited via Explore agent)

| Source | Path | Description | Statista overlap? |
|---|---|---|---|
| Cold-start SFT v5 | `data/red_agent_coldstart_sft_v5.jsonl` | 360 LLM-generated synthetic JSON specs (exp6sysopt_v5) | No |
| Phase-1 baseline tables | `experiments/exp5/7_vl7b_adversarial.py:create_sample_data` | runtime-synthesised pandas DataFrame with random category/value/date columns, seed=42 | No |
| Blue training images | `data/external/MisleadingChartQA`, `data/external/HTP` | image-only public benchmarks | No |
| GRPO per-prompt baseline configs | constructed at runtime from create_sample_data() | ~3000 unique configs/run, never persisted | No |
| Any `statista`/`Statista` reference in codebase | (grep) | 0 matches across `src/` and `experiments/` | No |

### 3. Conclusion

Red Agent training pipeline is fully **self-contained synthetic**. No code path imports, references, or shares structure with Statista or any specific real-world chart corpus that Misviz-synth might draw from. Even at the strictest interpretation of "leakage", the only shared dimension between Red training and Misviz-synth is "they both render with Matplotlib" — which is **what we want** (eliminates the P3 renderer-shift confound).

### 4. Bonus implication for the experimental design

Both Red attacks AND Misviz-synth eval images use Matplotlib as the renderer. This means:

- **If post-Misviz BalAcc ≫ post-(ChartQA+HTP) BalAcc** → P3 (renderer shift) is confirmed as a major confound; Blue genuinely doesn't generalise across renderers.
- **If post-Misviz BalAcc ≈ post-(ChartQA+HTP) BalAcc** → renderer is not the main bottleneck; problem is in reasoning / Blue's binary collapse / label-noise dimensions.

Either outcome is a publishable W1 finding.

---

## Action items for W1.1

1. Download Misviz-synth full corpus (5.05 GB) via `tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003`
2. After download, parse the manifest to confirm test-split size and per-misleader-type distribution
3. Record sample_id list to `data/external/Misviz/test_split_ids.json` for reproducibility
4. Update this memo with concrete numbers from the manifest

---

## P0-3 status

User's plan claimed Misviz uses "WikiTableQuestions". Correct claim: Misviz uses "real-world data tables" (specific corpus TBD from repo inspection). Either way, neither WikiTableQuestions nor Statista appears in Red training pipeline. P0-3 resolved: original assumption was wrong but conclusion (no leakage) holds regardless.
