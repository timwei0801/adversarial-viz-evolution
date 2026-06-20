# Adversarial Self-Evolving Visualization System

**對抗式自進化視覺化系統：透過紅藍對抗訓練 AI 視覺化智能體**

*Master's thesis — Master's Program in Applied Statistics, Department of Statistics and Data Science, Tamkang University (淡江大學統計與資料科學學系數據科學碩士班)*

Author: **魏祺紘 (Chi-Hung Wei)** · Advisor: **高君豪 博士 (Chiun-How Kao, Ph.D.)** · Graduate date: July 2026

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Base model: Qwen2.5-VL](https://img.shields.io/badge/base--model-Qwen2.5--VL-purple.svg)](https://github.com/QwenLM/Qwen2.5-VL)
[![Thesis](https://img.shields.io/badge/thesis-PDF-red.svg)](thesis-latex/main.pdf)

---

## Overview

Misleading visualizations have become tools of information manipulation, yet existing
detection methods share three limitations: poor **scalability**, lack of **context
awareness**, and no mechanism for **self-improvement**. This project proposes the first
framework that applies **red–blue adversarial training** to misleading-visualization
detection, and asks a single question:

> *Can an AI learn to detect misleading chart designs through adversarial self-evolution,
> and then use that ability to guide the generation of higher-quality visualizations?*

Instead of teaching the model visualization rules explicitly, two agents co-evolve in a
**verifiable environment** (a chart-rendering engine that acts like a code executor):

- **Red Agent** — emits structured *Combo* attack decisions that a verifiable manipulation
  pipeline executes to produce misleading charts.
- **Blue Agent** — a lightweight classification head on a frozen vision encoder that detects
  misleading designs and feeds back a continuous, learnable signal.
- **Generator** — in Phase 2, the evolved Blue Agent becomes a **Critic** that steers the
  Generator toward less-misleading outputs.

```text
Phase 1 — Red ⇄ Blue Adversarial Training (Dual-GRPO)
┌──────────────────────┐                         ┌──────────────────────────────┐
│  Red Agent (VL-3B)    │   misleading chart      │  Blue Agent (VL-7B encoder)  │
│  Combo decision  ─────┼────────────────────────►│  frozen encoder + 28-way     │
│  → verifiable pipeline│   render (Matplotlib)   │  sigmoid classifier head     │
│  ◄────────────────────┼─── learnable reward ────┤  (+ rule-based linter)       │
└──────────────────────┘   (confidence signal)    └──────────────┬───────────────┘
        ▲  GRPO update                                            │ GRPO / BCE update
        └─────────────── co-evolution / arms race ───────────────┘
                                                                  │
                                                       evolved detector (Critic)
                                                                  │
Phase 2 — Critic-Guided Generator Self-Evolution                  ▼
                                            ┌──────────────────────────────┐
                                            │  Generator ⇄ frozen Critic    │
                                            │  candidate chart → score →    │
                                            │  revise → less misleading     │
                                            └──────────────────────────────┘
```

📄 **Full thesis (zh-TW, 100 pp.):** [thesis-latex/main.pdf](thesis-latex/main.pdf)

---

## Research Questions & Hypotheses

The system is validated against four research questions; RQ1 and RQ2 are the core:

| RQ | Question | Verdict |
|----|----------|---------|
| **RQ1** | Under the *same* VL representation, does the detection **interface** (generative JSON decoding vs. classifier head) cause a significant capability gap? | **Yes** — 0.57 → 0.70 BalAcc |
| **RQ2** | Does the classifier head architecturally eliminate the **bimodal collapse** of generative decoding? | **Yes** — `mid_frac` 0 → 0.26 |
| **RQ3** | Does fusing the classifier head with a rule-based **linter** further improve detection? | **Yes** — 0.83 BalAcc |
| **RQ4** | How well does the detector **generalize** to out-of-distribution real-world benchmarks? | **Structural ceiling** (honestly characterized) |

**Central claim:** the bottleneck of misleading-visualization detection lies in the
**decoding interface, not the representational capacity** of the vision-language model. The
same VL features yield 0.57 BalAcc under generative JSON decoding but 0.70 under a frozen
encoder + sigmoid head — direct causal evidence for the claim.

---

## Key Findings

### ✅ In-distribution: the mechanistic breakthrough

On the **Misviz-synth** test set (*n* = 2,343; misleading 1,493 / clean 850):

| Detection interface | Balanced Accuracy | Youden's J | AUC |
|---------------------|:----------------:|:----------:|:---:|
| Generative JSON decoding | 0.573 | 0.146 | — |
| Classifier head (frozen encoder) | 0.704 | — | 0.776 |
| Classifier head (+ vision LoRA) | 0.722 | 0.445 | 0.801 |
| Rule-based linter (alone) | 0.809 | 0.618 | — |
| **Classifier head + linter (fused)** | **0.833** | **0.666** | — |

- **Bimodal collapse broken.** A sigmoid head produces a continuous, calibratable confidence
  distribution by construction — no training-data trickery required. The whole head is only
  **~3.7 M trainable parameters** (`3584 → 1024 → 28`).
- **Modality ablation (hypothesis c).** Detection rises monotonically with information access:
  `VISUAL_ONLY` 0.724 → `CONFIG_AWARE` 0.763 → `COMPREHENSIVE` 0.825 BalAcc (**+10.1 pp**).
- **Beats the benchmark linter.** The 11-rule linter alone (0.809 BalAcc) already exceeds the
  Misviz reference paper's F1 of 0.749; 10 of 11 rules reach 100% precision.
- **vs. general LLMs (synthetic adversarial charts).** Our domain-specific detector reaches
  **BalAcc 0.943 / AUC 0.997 / FPR 0.000**, far ahead of Claude Opus (0.743), Claude Sonnet
  (0.514) and LLaVA-13B (0.457).

### ⚠️ Out-of-distribution: an honest ceiling

- On real-world OOD benchmarks (Misleading ChartQA + HTP), **all 12 detectors** across the
  full ablation history land at BalAcc 0.45–0.50 with **Youden's J ≤ 0** — shared by
  adversarial *and* purely supervised detectors, collapsing into two opposing attractors
  (over-flagger vs. under-flagger).
- Much of this apparent ceiling is **renderer shift**: switching the eval renderer to match
  training (Matplotlib) lifts mean Youden's J from 0.011 → 0.098 (~9×). Cross-renderer AUC:
  Matplotlib 0.856 / Plotly 0.897 / unseen D3.js 0.730.
- **Complex multi-series layouts** are *not* inherently misleading: honest-vs-misleading AUC
  reaches 0.853 (ensemble 0.904); the deployed detector holds AUC 0.97 at FPR 0.016.
- True residual blind spots (3D / perspective distortion) are explicitly scoped as future work.

### 🔁 Phase 2: Critic guides the Generator (and an arms race emerges)

With the frozen evolved detector as Critic, held-out misleading-probability drops 0.42 → 0.26
(control stays ~0.40, consistent across 3 seeds). Blind-judge analysis then reveals a complete
**attack-migration → patch → re-migration** arms race (R1–R5), converging to ~0.04 residual
misleading probability — itself a contribution to adversarial-evaluation methodology.

> **Scope honesty:** in-distribution gains are robust; the out-of-distribution / wild-chart
> generalization gap is characterized candidly and left as future work. See the thesis for
> the full discussion.

---

## Design Highlights

- **Unified taxonomy** — 28 misleader types across 6 categories (Axis Manipulation, Visual
  Distortion, Data Manipulation, Design Deception, Cognitive Exploitation, Statistical
  Deception), each with detection/generation difficulty, severity range, and **context-dependent
  rules** (e.g. a truncated Y-axis is misleading in a bar chart but conventional in a stock
  chart) resolved via a `DataDomain` lookup table.
- **Verifiable Combo attacks** — the Red Agent outputs structured JSON decisions executed by a
  fixed, render-verified pipeline (`RedComboPipeline`) supporting the 12 reliably-renderable
  types. Labels are determined by *what was actually applied*, eliminating label noise.
- **Input-relative severity Oracle** — rewards only attacks that are genuinely perceptible for
  that specific chart, preventing degenerate "technically-present but invisible" manipulations.
- **Dual-GRPO** — Red and Blue train via separate GRPO loops (group size 8) with role-conditioned
  advantage estimation (SPIRAL RAE), asymmetric clipping (DAPO Clip-Higher), combo-frequency
  penalty (GAPO), and a **fixed-mix curriculum** (L1/L2/L3 = 30/50/20) that stays stable under
  two-sided co-evolution.

---

## Project Structure

```text
adversarial-viz-evolution/
├── src/
│   ├── agents/
│   │   ├── red_agent/        # Combo pipeline, manipulators, bandit/freeform (legacy), novelty
│   │   ├── blue_agent/        # classifier_head, fusion, linters, vision_analyzer, reasoner
│   │   └── generator/         # Phase 2 generator agent
│   ├── data/                  # misleader_types (28 types), chart_config, data_pool, splitting
│   ├── training/              # ngrpo_trainer, dual-GRPO workers, blue_inference_server_head,
│   │                          #   reward, curriculum, RAE baseline, phase2_* runners
│   ├── evaluation/            # metrics, benchmark, input_relative_severity, transfer_test
│   │   └── benchmarks/        # misviz_synth, misleading_chartqa, htp, misviz loaders
│   ├── rendering/             # matplotlib / plotly / altair renderers (verifiable environment)
│   ├── llm/                   # anthropic / ollama / vllm clients + prompts
│   └── knowledge/ utils/      # knowledge base, utilities
├── experiments/
│   ├── configs/               # canonical YAMLs (exp30/exp31 = Dual-GRPO; v25cls = head)
│   ├── v25cls_*.py            # classifier-head feature extraction / training / eval
│   ├── exp7_vl7b_adversarial.py   # Dual-GRPO Phase-1 runner
│   ├── run_full_fusion_ablation.py, run_modality_ablation.py, run_*_eval.py
│   └── ...                    # ablations, external eval, blind-spot harvest, aggregation
├── tests/                     # pytest suite (agents, data, training, rendering, eval)
├── thesis-latex/              # LaTeX source + figures + compiled main.pdf
├── docs/                      # ADRs, analysis memos, dev logs, handoffs, known issues
├── scripts/                   # vLLM launchers, SFT data gen, thesis metric checks
└── outputs/ data/ checkpoints/  # run artifacts, datasets, trained adapters (git-ignored)
```

---

## Installation

### Prerequisites
- Python 3.10+
- For training: CUDA 12.x GPU (the 7B classifier head + 3B Red rollout fit on a single 24 GB+ GPU)
- For inference / evaluation only: a GPU is recommended but feature caches make head training CPU-fast

### Setup
```bash
git clone https://github.com/timwei0801/adversarial-viz-evolution.git
cd adversarial-viz-evolution

conda create -n adviz python=3.10
conda activate adviz

pip install -r requirements.txt
pip install -e .

# Optional but recommended for VL-7B/3B fine-tuning and vLLM rollout:
#   pip install unsloth trl vllm
```

### API keys (optional — only for LLM-based baselines / comparisons)
Create a `.env` file in the project root (see `.env.example`):
```bash
ANTHROPIC_API_KEY=your_anthropic_key   # Claude Opus/Sonnet comparison baselines
OPENAI_API_KEY=your_openai_key         # optional
```

---

## Quick Start

### 1. Train the Blue classifier head (the core breakthrough)
The vision encoder is frozen, so features are extracted once and cached — head training then
takes seconds per epoch.

```bash
# (a) cache frozen VL-7B vision features for each split
python experiments/v25cls_extract_features.py --split train --out data/v25cls_features_train.pt
python experiments/v25cls_extract_features.py --split val   --out data/v25cls_features_val.pt

# (b) train the 28-way sigmoid head (~3.7M params)
python experiments/v25cls_train_head.py \
    --train-features data/v25cls_features_train.pt \
    --val-features   data/v25cls_features_val.pt \
    --output-dir outputs/exp25cls/head_v1 \
    --epochs 15 --batch-size 64 --lr 1e-3

# (c) optional: unfreeze the vision encoder with a light LoRA (0.704 → 0.722 BalAcc)
python experiments/v25cls_train_vlora.py --output-dir outputs/exp25cls/vlora_v1
```

### 2. Run Phase-1 Dual-GRPO adversarial training
```bash
# Pre-start the Red VL-3B vLLM rollout server (one-time, per the canonical config)
bash scripts/start_vllm_exp31.sh    # serves Qwen2.5-VL-3B on :8001

# Launch Dual-GRPO (Red Combo attacker ⇄ Blue classifier-head detector)
python experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp31_exp2stab_warmstart_3seed_seed42.yaml
```

### 3. Reproduce the headline evaluations
```bash
# Interface + fusion ablation (generative vs. head vs. head+linter → Table 5-1)
python experiments/run_full_fusion_ablation.py

# Modality ablation (VISUAL / CONFIG_AWARE / COMPREHENSIVE → Table 5-3, hypothesis c)
python experiments/run_modality_ablation.py

# Out-of-distribution external evaluation (ChartQA + HTP → Table 5-2)
python experiments/run_v18_external_eval.py
```

> The conda environment path on the training server is fixed; see [CLAUDE.md](CLAUDE.md) and
> [docs/SETUP_GPU_SERVER.md](docs/SETUP_GPU_SERVER.md) for the exact server commands and GPU layout.

---

## Datasets

| Dataset | Role | Notes |
|---------|------|-------|
| **Misviz-synth** | Primary train / val / test | Programmatically synthesized from the Misviz taxonomy, rendered by Matplotlib. Split 5,522 / 1,858 / 2,343. |
| **Misleading ChartQA** | OOD external benchmark | Real misleading-chart QA benchmark. |
| **HTP (Human-Twitter-Posted)** | OOD false-positive test | 500 real, *clean* charts. |
| **Misviz (real subset)** | OOD external benchmark | Real published charts; cross-renderer. |

---

## Models & Infrastructure

- **Base models** — Red Agent: `Qwen2.5-VL-3B-Instruct` (cheaper rollout); Blue Agent:
  classifier head atop the frozen `Qwen2.5-VL-7B-Instruct` vision encoder. Independent LoRA adapters.
- **Fine-tuning** — Unsloth + TRL (`finetune_vision_layers=True` for vision-encoder LoRA).
- **Rollout / serving** — HuggingFace `generate` for Red GRPO sampling; a dedicated **Head
  Inference Server** (HTTP) serves the Blue classifier head, so one base model can switch
  between the Red and Blue roles on the same GPU.
- **Rendering** — Matplotlib as the verifiable environment (Plotly / Altair used for
  renderer-shift studies).

---

## Testing

```bash
# Full suite
pytest

# A specific module
pytest tests/agents/ -v

# With coverage
pytest --cov=src --cov-report=term-missing
```

---

## Citation

```bibtex
@mastersthesis{wei2026adversarialviz,
  title  = {Adversarial Self-Evolving Visualization System:
            Training Visualization Agents through Red-Blue Competition},
  author = {Wei, Chi-Hung},
  year   = {2026},
  school = {Department of Statistics and Data Science, Tamkang University},
  type   = {Master's thesis},
  note   = {Advisor: Chiun-How Kao}
}
```

This work builds on Misviz [Tonglet et al., 2025], Misleading ChartQA [Chen et al., 2025],
GRPO [Shao et al., 2024], SPIRAL RAE [Liu et al., 2025], LoRA [Hu et al., 2022], and the
Qwen2.5-VL model family. See [thesis-latex/chapters/99-references.tex](thesis-latex/chapters/99-references.tex)
for the full bibliography.

---

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Acknowledgments

- Advisor: **高君豪 博士 (Chiun-How Kao, Ph.D.)**, Tamkang University
- Built with PyTorch, Unsloth, TRL, vLLM, Matplotlib, Plotly, and the Qwen2.5-VL model family.

---

**Status:** Phase-1 stable core complete · thesis finalized (100 pp.) · Phase-2 validated on a
separate experimental track. **Last updated:** 2026-06-21.
```
