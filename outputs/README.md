# outputs/ Guide — Experiment Artifacts Mapped to Thesis Sections

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

This folder holds the artifacts produced by each experiment run (result JSON, training curves,
generated charts, SFT data). Folders are named by experiment number; the tables below map each
one to its place in the **thesis ([thesis-latex/main.pdf](../thesis-latex/main.pdf))**.

> Some large artifacts (model weights, LoRA checkpoints) exist only on the local machine /
> server and are not version-controlled — marked "local only" below.

## Core results (thesis Chapter 5)

| Folder | Thesis section | Contents |
|--------|----------------|----------|
| `exp25cls/` | **§5.1 main result**, §5.2 mechanism analysis | Classifier-head experiment: frozen vision encoder + sigmoid head — the core evidence for balanced accuracy 0.57 → 0.70 |
| `exp25grpo_oracle_rerun_postfix/`, `exp25grpo_step2_pilot/` | §5.2 | Generative JSON-decoding interface control group (bimodal collapse phenomenon) |
| `benchmark_results/` | §5.5 hybrid detection | External benchmark evaluations (misviz_synth etc.); rule-based linter + learned fusion reaches 0.83 |
| `idea3_plotly_showcase/` | §5.4 renderer shift | Clean/attacked chart pairs reproduced with a third-party renderer (Plotly) — renderer-shift analysis material |
| `phase2/` | **§5.6 Phase 2 generator self-evolution & arms race** | The largest folder: full Phase-2 outputs (fullrun, armsrace r2/r3, alpha critic — charts and results per round) |
| `blindspot17/` | §5.3 scope boundary | 17-class blind-spot scan results |

## Phase 1 adversarial-training lineage (method evolution, thesis Ch. 3–4)

| Folder | Contents |
|--------|----------|
| `exp6sysopt_vl7b_adversarial/` | Qwen2.5-VL-7B red–blue adversarial training baseline (seed 42), incl. Blue SFT data and per-episode charts |
| `exp15_dual_grpo_seed42/` | First Dual-GRPO version |
| `exp16_dual_grpo_asymmetric_seed42/` | Asymmetric Dual-GRPO |
| `exp17_diver_diversity_seed42/` | DIVER diversity reward |
| `exp14_grpo_full/` | Full GRPO training (local only) |

## Local-only model artifacts (not version-controlled)

`gguf_models/`, `red_gguf_models/`, `lora_checkpoints/`, `red_lora_checkpoints/` —
trained GGUF quantized models and LoRA adapters. To reproduce, see the configs in
[experiments/](../experiments/) and the server execution prompts in [docs/handoff/](../docs/handoff/).

## Want the full story of an experiment?

Each experiment's motivation, result interpretation, and conclusion is recorded in the dated
analysis memo in [docs/analysis/](../docs/analysis/) (e.g. `2026-05-28-v25cls-breakthrough.md`
for the classifier-head breakthrough).
