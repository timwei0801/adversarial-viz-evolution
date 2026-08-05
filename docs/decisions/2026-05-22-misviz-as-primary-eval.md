# ADR — Misviz-synth as primary external eval benchmark

**Date**: 2026-05-23 (planned 2026-05-22 in handoff, results came in 2026-05-23 after ~21h batch)
**Status**: Accepted
**Authors**: Tim (advisor decision in 6-image diagnosis), Claude

## Context

Through Phase B of the v17-v22 ablation campaign we evaluated all Blue adapters on **ChartQA+HTP** (305 misleading + 500 normal). Every adapter clustered at BalAcc 0.46-0.49 and Youden J ≤ 0. The conclusion in the v22 final synthesis was a "structural ceiling" — two binary-policy attractors that no intervention could escape.

The user inspected six concrete adapter outputs on Mac and identified six confounders (P1-P6). P3 (renderer shift: Red trains on matplotlib output; ChartQA uses Plotly, HTP uses D3) and P5/P6 (LLM-derived labels with noise/leakage) were diagnosed as most likely to be biasing the ceiling estimate.

## Decision

Add **Misviz-synth** (Tonglet et al. 2025, arXiv:2508.21675) as the primary OOD-discrimination benchmark for the thesis chapter on Blue critic generalisation. ChartQA+HTP is retained as a secondary cross-renderer check, not as the headline metric.

Rationale:
1. **Renderer match.** Misviz-synth uses matplotlib — same renderer as Red's adversarial training output. Removes P3 as a confounder.
2. **Programmatically labeled.** Each chart has deterministic ground-truth misleader strings from the synthesis pipeline; no LLM judge involved. Removes P5/P6 (label noise + LLM leakage).
3. **Balanced.** Test split is 850 valid + 1493 misleading (n=2343). ChartQA was all-positive; HTP was all-negative. Misviz lets us compute BalAcc / Youden J / per-type F1 on a single homogeneous benchmark.
4. **Published baselines exist.** Misviz-synth is from a recent (Aug 2025) paper with public numbers for InternVL3, Qwen2.5-VL, GPT-4o, etc. Our results sit in a directly comparable context.

## Empirical validation (W1 result, 2026-05-23)

Same 5 RL adapters that hit ChartQA+HTP best Youden J 0.011 (mean) now hit Misviz best Youden J **0.098 (mean)** — a **9× lift, all positive**. The ceiling was real on ChartQA+HTP but not structural at the model layer; ~half of the gap was renderer mismatch.

## Consequences

- W1.6 results memo ([docs/analysis/2026-05-22-w1-misviz-results.md](../analysis/2026-05-22-w1-misviz-results.md)) is the new authoritative OOD result. The old v22 final synthesis (`docs/analysis/2026-05-21-v22-final-synthesis.md`) and the glass-ceiling memo in user-memory (`project_exp19_final_3seed_30ep_external_eval`) are superseded as headline results — they remain accurate for ChartQA+HTP specifically.
- W2 (render-quality gate) is now triggered (BalAcc 0.556 in [0.55, 0.65)). Targets the remaining gap to BalAcc 0.65 via filtering Red's garbage attacks.
- Thesis narrative pivots from "structural ceiling refuted by external eval" → "structural ceiling was renderer-bias artefact; correct ceiling is BalAcc 0.55+ with room for further closure".

## Costs

- ~21 hours GPU time for the 6-adapter batch eval at 0.17-0.20 samples/s.
- 5.3 GB Misviz-synth archive (download + 57,665 PNG expansion, ~10 GB on disk).
- Discovered a TUdatalib page UI bug (6 UUIDs but only 5 file rows displayed); the previous Claude's mapping was wrong by one volume → 3+h debugging. Documented in [memory](../../.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/project_misviz_synth_setup.md) for re-runs.

## Related

- Handoff: [docs/handoff/2026-05-22-w1-handoff-to-next-claude.md](../handoff/2026-05-22-w1-handoff-to-next-claude.md)
- Leakage check: [docs/analysis/2026-05-22-w1-0-leakage-check.md](../analysis/2026-05-22-w1-0-leakage-check.md)
- Loader: [src/evaluation/benchmarks/misviz_synth.py](../../src/evaluation/benchmarks/misviz_synth.py)
- Analyzer: [experiments/analyze_w1_misviz_roc.py](../../experiments/analyze_w1_misviz_roc.py)
