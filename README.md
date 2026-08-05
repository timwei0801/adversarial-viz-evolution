# ADVIZ — Adversarial Self-Evolving Visualization System

**對抗式自進化視覺化系統：透過紅藍對抗訓練 AI 視覺化智能體**

*Master's thesis — Master's Program in Applied Statistics, Department of Statistics and Data Science, Tamkang University (淡江大學統計與資料科學學系數據科學碩士班)*

Author: **魏祺紘 (Chi-Hung Wei)** · Advisor: **高君豪 博士 (Chiun-How Kao, Ph.D.)** · Graduate date: July 2026

📄 **Thesis full text:** [論文正式版.pdf](<thesis-latex/論文正式版.pdf>) (official final, July 2026) · [Release v1.0.0](https://github.com/timwei0801/adversarial-viz-evolution/releases/tag/v1.0.0) · [TKU Electronic Theses (淡江電子學位論文)](https://etds.lib.tku.edu.tw/ETDS/Home/Detail/U0002-2407202622405700)

[![CI](https://github.com/timwei0801/adversarial-viz-evolution/actions/workflows/ci.yml/badge.svg)](https://github.com/timwei0801/adversarial-viz-evolution/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/live-demo-brightgreen.svg)](https://timwei0801.github.io/adversarial-viz-evolution/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Base model: Qwen2.5-VL](https://img.shields.io/badge/base--model-Qwen2.5--VL-purple.svg)](https://github.com/QwenLM/Qwen2.5-VL)
[![Thesis](https://img.shields.io/badge/thesis-PDF-red.svg)](https://github.com/timwei0801/adversarial-viz-evolution/releases/download/v1.0.0/thesis.pdf)

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

<p align="center">
  <img src="docs/readme-assets/system-architecture.png" alt="Two-phase system: red-blue adversarial self-evolution, then critic-guided cooperative generation" width="820">
</p>

<p align="center">
  🕹️ <b><a href="https://timwei0801.github.io/adversarial-viz-evolution/">Try the interactive showcase</a></b> —
  play as the Red attacker and see if the trained Blue Critic catches your misleading chart.
</p>

---

## TL;DR

We train an AI to **detect misleading data visualizations** through **red–blue adversarial
self-play**, then reuse the evolved detector to **guide a generator** toward honest charts.
The central result is a **mechanistic one**:

> The bottleneck of misleading-chart detection is the model's **decoding interface, not its
> representational capacity.** Swapping a generative JSON-decoding head for a frozen-encoder
> **sigmoid classifier head** — on the *same* vision-language features — lifts balanced
> accuracy **0.57 → 0.70**, and fusing it with a rule-based linter reaches **0.83**.

We are equally explicit about the limit: in-distribution gains are robust, but on
out-of-distribution *wild* charts the detector hits a **structural ceiling** that we
characterize honestly (and trace partly to *renderer shift*).

---

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Research Questions & Hypotheses](#research-questions--hypotheses)
- [Key Findings](#key-findings)
- [Live Demo](#live-demo)
- [Design Highlights](#design-highlights)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Models & Infrastructure](#models--infrastructure)
- [Testing](#testing) · [Citation](#citation) · [License](#license)

---

## Overview

Misleading visualizations have become tools of information manipulation (truncated axes,
3D distortion, cherry-picking, framing), yet existing detection methods share three
limitations: poor **scalability**, lack of **context awareness**, and no mechanism for
**self-improvement**. This project asks a single question:

> *Can an AI learn to detect misleading chart designs through adversarial self-evolution,
> and then use that ability to guide the generation of higher-quality visualizations?*

Instead of hand-coding visualization rules, two agents **co-evolve** inside a *verifiable
environment* — a chart-rendering engine that plays the same role a code executor plays for
program synthesis: it deterministically grounds whether an attack was actually applied.

<div align="center">
  <img src="thesis-latex/figures/fig3-1.png" width="92%" alt="System architecture: Phase 1 Red⇄Blue adversarial training, Phase 2 Critic-guided generation, and the infrastructure layer.">
  <br>
  <sub><i><b>Figure 1.</b> System architecture. <b>Phase 1</b>: the Red Agent (VL-3B) emits a Combo attack
  decision → a verifiable pipeline applies it → Matplotlib renders the chart → the Blue Agent
  (a classifier head on a frozen VL-7B encoder) scores it → both update via Dual-GRPO.
  <b>Phase 2</b>: the evolved Blue Agent becomes a frozen Critic that steers a Generator toward
  honest charts. (Thesis Fig. 3-1.)</i></sub>
</div>

---

## How It Works

### One adversarial episode (Phase 1)

```text
 ① sample data + curriculum level (L1/L2/L3 = 30/50/20)
        │
 ② Red Agent  ── attack-surface analysis ──►  structured Combo decision (JSON)
        │            {"attacks":[{"misleader_type":"truncated_axis","severity":0.8},
        │                        {"misleader_type":"framing_bias","severity":0.5}]}
        ▼
 ③ RedComboPipeline  ── applies ONLY render-verified manipulations ──►  MisleadingChart
        │              (labels = what was *actually* applied → zero label noise)
        ▼
 ④ Matplotlib renders → PNG  (the "verifiable environment")
        │
 ⑤ Blue Agent  ── frozen VL-7B encoder → sigmoid classifier head (28-way) ──►  confidence
        │            (+ rule-based linter & statistical checker as auxiliary evidence)
        ▼
 ⑥ rewards  →  Dual-GRPO update (Red learns harder attacks · Blue learns to catch them)
```

The two agents form an **arms race**: as Blue gets better, Red is pressured to invent
harder, more diverse attacks — which is precisely what forces Blue to generalize rather
than memorize one attacker.

### Why a classifier head? (the core idea)

A generative interface (asking the VLM to *write* a JSON verdict) drives its confidence into
a **bimodal collapse** — almost every prediction sits at ~0 or ~1, the middle is empty, and
the output can't be calibrated. A **sigmoid classifier head** on the *same frozen features*
produces a continuous, calibratable distribution **by construction** (no data tricks). The
same VL representation scoring 0.57 one way and 0.70 the other is the causal evidence that
the interface — not the model — was the bottleneck.

---

## Research Questions & Hypotheses

RQ1 and RQ2 are the core; RQ3–RQ4 map the boundaries.

| RQ | Question | Verdict |
|----|----------|---------|
| **RQ1** | Under the *same* VL representation, does the detection **interface** (generative decoding vs. classifier head) cause a significant capability gap? | **Yes** — 0.57 → 0.70 BalAcc |
| **RQ2** | Does the classifier head architecturally eliminate the generative interface's **bimodal collapse**? | **Yes** — `mid_frac` 0 → 0.26 |
| **RQ3** | Does fusing the head with a rule-based **linter** further improve detection? | **Yes** — 0.83 BalAcc |
| **RQ4** | How well does the detector **generalize** to out-of-distribution real-world benchmarks? | **Structural ceiling** (honestly characterized) |

---

## Key Findings

### ✅ In-distribution: the mechanistic breakthrough

On the **Misviz-synth** test set (*n* = 2,343; misleading 1,493 / clean 850):

<div align="center">
  <img src="thesis-latex/figures/fig5-interface.png" width="56%" alt="Balanced accuracy by detection interface: generative 0.57 → classifier head 0.70 → fused 0.83.">
  <br>
  <sub><i><b>Figure 2.</b> Balanced accuracy by detection interface, holding the VL representation fixed.
  Generative decoding 0.57 → classifier head 0.70 → fused with linter 0.83. (Thesis Fig. 5-1.)</i></sub>
</div>

| Detection interface | Balanced Accuracy | Youden's J | AUC |
|---------------------|:----------------:|:----------:|:---:|
| Generative JSON decoding | 0.573 | 0.146 | — |
| Classifier head (frozen encoder) | 0.704 | — | 0.776 |
| Classifier head (+ vision LoRA) | 0.722 | 0.445 | 0.801 |
| Rule-based linter (alone) | 0.809 | 0.618 | — |
| **Classifier head + linter (fused)** | **0.833** | **0.666** | — |

- **Bimodal collapse broken.** The head's mid-range fraction (`mid_frac`) is 0.26 vs. ~0 for
  generative decoding — and the whole head is only **~3.7 M trainable parameters**
  (`3584 → 1024 → 28`), atop a fully frozen encoder.
- **Beats the benchmark linter.** The 11-rule linter alone (0.809 BalAcc) already exceeds the
  Misviz reference paper's F1 of 0.749; 10 of 11 rules reach 100% precision.

**Modality ablation (hypothesis c).** On a *single* frozen head, detection rises monotonically
with information access — black-box image only → + axis config (gray-box) → + plotting source
(white-box):

<div align="center">
  <img src="thesis-latex/figures/fig5-modality.png" width="56%" alt="Modality ablation: VISUAL 0.724 → CONFIG 0.763 → COMPREHENSIVE 0.825 balanced accuracy.">
  <br>
  <sub><i><b>Figure 3.</b> Detection improves monotonically with information access:
  VISUAL_ONLY 0.724 → CONFIG_AWARE 0.763 → COMPREHENSIVE 0.825 BalAcc (+10.1 pp). (Thesis Fig. 5-7.)</i></sub>
</div>

**vs. general-purpose LLMs (synthetic adversarial charts).** A lightweight, domain-trained
detector decisively beats large general models on *in-domain* charts:

<div align="center">
  <img src="thesis-latex/figures/fig5-fourjudge.png" width="60%" alt="Four-judge comparison: our detector 0.943 BalAcc vs Claude Opus 0.743, Sonnet 0.514, LLaVA-13B 0.457.">
  <br>
  <sub><i><b>Figure 4.</b> Synthetic complex adversarial charts: our detector reaches BalAcc 0.943 /
  AUC 0.997 / FPR 0.000, far ahead of Claude Opus, Claude Sonnet and LLaVA-13B. (Thesis Fig. 5-9.)</i></sub>
</div>

| Judge | Balanced Accuracy | AUC | Recall | FPR |
|-------|:----------------:|:---:|:------:|:---:|
| **Ours (domain detector)** | **0.943** | **0.997** | 0.886 | **0.000** |
| Claude Opus | 0.743 | 0.887 | 0.571 | 0.086 |
| Claude Sonnet | 0.514 | 0.672 | 0.771 | 0.743 |
| LLaVA-13B | 0.457 | 0.629 | 0.771 | 0.857 |

### ⚠️ Out-of-distribution: an honest ceiling

On real-world OOD benchmarks (Misleading ChartQA + HTP), **all 12 detectors** across the full
ablation history land at BalAcc 0.45–0.50 with **Youden's J ≤ 0** — a ceiling *shared by
adversarial and purely supervised detectors alike*. They collapse into two opposing attractors:
an **over-flagger** (flags everything; recall ≈ 0.65, FPR ≈ 0.69) and an **under-flagger**
(flags nothing; recall ≈ FPR ≈ 0.02). Data interventions can flip the attractor but not escape
the binary regime.

Much of this apparent ceiling is **renderer shift**, not missing capability:

<div align="center">
  <img src="thesis-latex/figures/fig5-renderer.png" width="52%" alt="Cross-renderer AUC: Matplotlib 0.856, Plotly 0.897, unseen D3.js 0.730.">
  <br>
  <sub><i><b>Figure 5.</b> Cross-renderer generalization: high AUC on the training renderer (Matplotlib)
  and the similar Plotly, but degradation on the never-seen D3.js (0.730). Re-rendering the eval set
  to match training lifts mean Youden's J 0.011 → 0.098 (~9×). (Thesis Fig. 5-2.)</i></sub>
</div>

Complex multi-series layouts are *not* inherently misleading (honest-vs-misleading AUC 0.853,
ensemble 0.904; deployed detector holds AUC 0.97 at FPR 0.016). True residual blind spots
(3D / perspective distortion) are explicitly scoped as future work.

### 🔁 Phase 2: the Critic guides the Generator (and an arms race emerges)

<div align="center">
  <img src="thesis-latex/figures/fig5-phase2.png" width="56%" alt="Phase 2: held-out misleading probability drops 0.42 → 0.26 with the Critic on, control stays flat.">
  <br>
  <sub><i><b>Figure 6.</b> With the frozen evolved detector as Critic, held-out misleading-probability
  drops 0.42 → 0.26 (control stays ~0.40), consistent across 3 seeds. (Thesis Fig. 5-8.)</i></sub>
</div>

Blind-judge analysis then reveals a complete **attack-migration → patch → re-migration** arms
race (R1→R5): the Generator first exploits the Critic's blind spots (reward hacking), each
patched by a zero-cost rule layer, until residual misleading-probability converges to ~0.04 —
itself a contribution to adversarial-evaluation methodology.

> **Scope honesty.** In-distribution gains are robust; the wild-chart generalization gap is
> characterized candidly and left as future work. The thesis presents this as a deliberate
> dual narrative: *mechanistic breakthrough in-distribution* + *honest ceiling out-of-distribution*.

---

## Live Demo

**→ [timwei0801.github.io/adversarial-viz-evolution](https://timwei0801.github.io/adversarial-viz-evolution/)**

An interactive, single-page walkthrough of the whole thesis story — no install needed.
The centerpiece: **you play the Red attacker.** Pick misleading techniques (truncated axis,
cherry-picking, 3D distortion, …), apply them to a live chart, and submit it to the trained
Blue Critic. If your chart is genuinely misleading *and* Blue misses it, you found a blind
spot and win the round.

<div align="center">
  <a href="https://timwei0801.github.io/adversarial-viz-evolution/">
    <img src="docs/readme-assets/showcase-battle.png" width="88%" alt="Interactive showcase: play as the Red attacker, pick misleading techniques, and challenge the Blue Critic.">
  </a>
  <br>
  <sub><i>The "beat the Critic" game inside the showcase. Also included: a lab for
  composing attacks, the Critic benchmark explorer, and the Phase-2 arms-race story.</i></sub>
</div>

---

## Design Highlights

### Unified taxonomy — 28 misleader types, 6 categories

Integrated from Pandey et al., Lo et al., Lisnic et al., Misviz, and Misleading ChartQA, with a
new *Statistical Deception* category. Each type carries detection/generation difficulty, a
severity range, and **context-dependent rules** — e.g. a truncated Y-axis is misleading in a bar
chart but conventional in a stock chart — resolved via a `DataDomain` lookup table
(`GENERAL` / `STOCK` / `TEMPERATURE`).

<div align="center">
  <img src="thesis-latex/figures/fig3-4.png" width="80%" alt="The 28 misleader types organized into 6 categories with curriculum levels.">
  <br>
  <sub><i><b>Figure 7.</b> The 28 misleader types across 6 categories (Axis Manipulation, Visual
  Distortion, Data Manipulation, Design Deception, Cognitive Exploitation, Statistical Deception),
  with curriculum-level assignment. (Thesis Fig. 3-3.)</i></sub>
</div>

### Verifiable, severity-controllable attacks

The Red Agent outputs a structured decision executed by a fixed, render-verified pipeline
(`RedComboPipeline`) supporting the 12 reliably-renderable types — so **labels are determined by
what was actually applied**, eliminating label noise. An **input-relative severity Oracle**
rewards only attacks that are genuinely perceptible *for that specific chart*:

<div align="center">
  <img src="thesis-latex/figures/fig-red-ladder.png" width="92%" alt="Red Agent severity ladder for a truncated axis: from clean to severity 0.9, exaggerating category differences.">
  <br>
  <sub><i><b>Figure 8.</b> Severity-controllable attack ladder (truncated axis). On identical data, the
  Red Agent can dial from "barely misleading" (clean) to "strongly exaggerated" (severity 0.9).
  (Thesis Fig. 3-4.)</i></sub>
</div>

### Stable adversarial training — Dual-GRPO

Red and Blue train via separate GRPO loops (group size 8) with role-conditioned advantage
estimation (**SPIRAL RAE**), asymmetric clipping (**DAPO** Clip-Higher), combo-frequency
penalty (**GAPO**), and a **fixed-mix curriculum** (L1/L2/L3 = 30/50/20) that stays stable
under two-sided co-evolution — replacing an earlier win-rate-based curriculum that oscillated
once both sides evolved together. The continuous confidence from the sigmoid head is what makes
Red's *learnability reward* differentiable and stable.

---

## Project Structure

```text
adversarial-viz-evolution/
├── src/
│   ├── agents/
│   │   ├── red_agent/        # combo_pipeline, manipulators, bandit/freeform (legacy), novelty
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
├── thesis-latex/              # LaTeX source + figures/ + compiled main.pdf
├── showcase/                  # interactive thesis-story dashboard (Vite)
├── docs/                      # research docs — see docs/README.md for a guided map
│   ├── analysis/              #   90+ dated experiment analysis memos (the research timeline)
│   ├── decisions/             #   ADRs · handoff/ (defense slides, server prompts — see its README)
│   └── ...                    #   dev-logs, research notes, reviews, test reports
├── scripts/                   # vLLM launchers, SFT data gen, showcase critic API (see README)
├── outputs/                   # experiment artifacts — outputs/README.md maps each exp → thesis section
├── data/                      # SFT datasets & benchmark data (see data/README.md)
└── checkpoints/ logs/         # trained adapters & training logs (local only, git-ignored)
```

> **Each major folder has its own README** (docs/, experiments/, outputs/, data/, scripts/)
> so you can navigate from any entry point. Start with [docs/README.md](docs/README.md)
> for the research narrative, or [outputs/README.md](outputs/README.md) to trace a
> thesis result back to its experiment artifacts.

---

## Installation

### Prerequisites
- Python 3.10+
- For training: CUDA 12.x GPU (the 7B classifier head + 3B Red rollout fit on a single 24 GB+ GPU)
- For head training only: feature caches make it CPU-fast (vision encoder is frozen)

### Setup
```bash
git clone https://github.com/timwei0801/adversarial-viz-evolution.git
cd adversarial-viz-evolution

conda create -n adviz python=3.10
conda activate adviz

pip install -r requirements.txt
pip install -e .

# Optional, for VL-7B/3B fine-tuning and vLLM rollout:
#   pip install unsloth trl vllm
```

### API keys (optional — only for LLM-based comparison baselines)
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
# Pre-start the Red VL-3B vLLM rollout server (per the canonical config)
bash scripts/start_vllm_exp31.sh    # serves Qwen2.5-VL-3B on :8001

# Launch Dual-GRPO (Red Combo attacker ⇄ Blue classifier-head detector)
python experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp31_exp2stab_warmstart_3seed_seed42.yaml
```

### 3. Reproduce the headline evaluations
```bash
# Interface + fusion ablation (generative vs. head vs. head+linter → Fig. 2 / Table)
python experiments/run_full_fusion_ablation.py

# Modality ablation (VISUAL / CONFIG_AWARE / COMPREHENSIVE → Fig. 3, hypothesis c)
python experiments/run_modality_ablation.py

# Out-of-distribution external evaluation (ChartQA + HTP → OOD ceiling)
python experiments/run_v18_external_eval.py
```

> The conda environment path on the training server is fixed; see [CLAUDE.md](CLAUDE.md) and
> [docs/SETUP_GPU_SERVER.md](docs/SETUP_GPU_SERVER.md) for exact server commands and GPU layout.

---

## Datasets

| Dataset | Role | Notes |
|---------|------|-------|
| **Misviz-synth** | Primary train / val / test | Synthesized from the Misviz taxonomy, rendered by Matplotlib. Split 5,522 / 1,858 / 2,343 (test: misleading 1,493 / clean 850). |
| **Misleading ChartQA** | OOD external benchmark | Real misleading-chart QA benchmark. |
| **HTP (Human-Twitter-Posted)** | OOD false-positive test | 500 real, *clean* charts. |
| **Misviz (real subset)** | OOD external benchmark | Real published charts; cross-renderer. |

---

## Models & Infrastructure

- **Base models** — Red Agent: `Qwen2.5-VL-3B-Instruct` (cheaper rollout); Blue Agent: classifier
  head atop the frozen `Qwen2.5-VL-7B-Instruct` vision encoder. Independent LoRA adapters.
- **Fine-tuning** — Unsloth + TRL (`finetune_vision_layers=True` for vision-encoder LoRA).
- **Rollout / serving** — HuggingFace `generate` for Red GRPO sampling; a dedicated **Head
  Inference Server** (HTTP) serves the Blue classifier head, so one base model can switch between
  the Red and Blue roles on the same GPU.
- **Rendering** — Matplotlib as the verifiable environment (Plotly / Altair for renderer-shift studies).

---

## Testing

```bash
pytest                                  # full suite
pytest tests/agents/ -v                 # a specific module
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
Qwen2.5-VL model family. Full bibliography:
[thesis-latex/chapters/99-references.tex](thesis-latex/chapters/99-references.tex).

---

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Acknowledgments

- Advisor: **高君豪 博士 (Chiun-How Kao, Ph.D.)**, Tamkang University
- Built with PyTorch, Unsloth, TRL, vLLM, Matplotlib, Plotly, and the Qwen2.5-VL model family.

---

**Status:** Phase-1 stable core complete · thesis finalized (100 pp.) · Phase-2 validated on a
separate experimental track. **Last updated:** 2026-06-21.
