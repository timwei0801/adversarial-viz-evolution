# Adversarial Self-Evolving Visualization System

**對抗式自進化視覺化系統：透過紅藍對抗訓練 AI 視覺化智能體**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Overview

This research project explores a novel approach to training AI visualization agents through adversarial self-play. Instead of teaching AI visualization rules explicitly, we let AI discover them through competition:

- **Red Agent**: Attempts to create misleading visualizations
- **Blue Agent**: Attempts to detect misleading visualizations
- **Generator**: Learns to create high-quality visualizations through self-evolution

```
Phase 1: Adversarial Training
┌─────────────┐         ┌─────────────┐
│ Red Agent   │◄───────►│ Blue Agent  │
│ (Attacker)  │  Battle │ (Detector)  │
└──────┬──────┘         └──────┬──────┘
       │                       │
       ▼                       ▼
 Misleading Dataset      Evolved Critic
                               │
Phase 2: Self-Evolution        │
┌─────────────┐                │
│ Generator   │◄───────────────┘
│ (Learner)   │  Feedback
└─────────────┘
       │
       ▼
 High-Quality Visualizations
```

## Research Questions

1. **RQ1**: Can AI Red Team discover novel misleading visualization techniques?
2. **RQ2**: Can adversarial-trained Blue Agent outperform existing detection methods?
3. **RQ3**: Can self-evolved Generator produce professional-quality visualizations?
4. **RQ4**: What visualization principles does the Generator learn?

## Project Structure

```
adversarial-viz-evolution/
├── src/
│   ├── agents/              # AI Agents
│   │   ├── red_agent/       # Misleading chart generator
│   │   ├── blue_agent/      # Misleading chart detector
│   │   └── generator/       # Quality visualization generator
│   │
│   ├── training/            # Training frameworks
│   │   ├── adversarial.py   # Adversarial training loop
│   │   ├── self_play.py     # Self-play training
│   │   └── curriculum.py    # Curriculum learning
│   │
│   ├── evaluation/          # Evaluation modules
│   │   ├── metrics.py       # Evaluation metrics
│   │   └── human_eval.py    # Human evaluation interface
│   │
│   ├── data/                # Data processing
│   │   ├── misleader_types.py
│   │   └── dataset.py
│   │
│   ├── visualization/       # Chart rendering
│   │   ├── renderers/
│   │   └── chart_types/
│   │
│   ├── knowledge/           # Knowledge base
│   │   └── viz_principles.py
│   │
│   └── utils/               # Utilities
│
├── experiments/             # Experiment scripts
├── notebooks/               # Jupyter notebooks
├── tests/                   # Unit tests
├── docs/                    # Documentation
├── configs/                 # Configuration files
└── outputs/                 # Output files
    ├── models/
    ├── datasets/
    └── reports/
```

## Installation

### Prerequisites

- Python 3.10+
- CUDA 12.0+ (for GPU training)
- 16GB+ RAM recommended

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/adversarial-viz-evolution.git
cd adversarial-viz-evolution

# Create conda environment
conda create -n adviz python=3.10
conda activate adviz

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

### API Keys

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

## Quick Start

### 1. Generate Baseline Misleading Charts

```python
from src.agents.red_agent import RedAgent

red = RedAgent()
misleading_chart = red.generate_misleading_chart(
    data=your_dataframe,
    original_chart=normal_chart_config,
    target_severity="moderate"
)
```

### 2. Detect Misleading Charts

```python
from src.agents.blue_agent import BlueAgent

blue = BlueAgent()
result = blue.detect(chart_image=image)
print(f"Is misleading: {result.is_misleading}")
print(f"Type: {result.misleader_type}")
```

### 3. Run Adversarial Training

```bash
python experiments/run_adversarial_training.py --config configs/adversarial.yaml
```

### 4. Run Self-Play Training

```bash
python experiments/run_self_play.py --config configs/self_play.yaml
```

## Experiments

### Phase 1: Adversarial Training

```bash
# Train Red vs Blue
python experiments/phase1_adversarial.py \
    --epochs 100 \
    --curriculum \
    --output outputs/phase1
```

### Phase 2: Self-Evolution

```bash
# Train Generator with evolved Critic
python experiments/phase2_evolution.py \
    --critic_path outputs/phase1/blue_agent.pt \
    --epochs 50 \
    --output outputs/phase2
```

### Evaluation

```bash
# Evaluate Blue Agent
python experiments/evaluate_blue.py --model outputs/phase1/blue_agent.pt

# Evaluate Generator
python experiments/evaluate_generator.py --model outputs/phase2/generator.pt
```

## Results

*Results will be updated as experiments progress.*

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| GPT-4V (baseline) | - | - | - | - |
| Blue Agent v1 | - | - | - | - |

## Citation

If you use this work, please cite:

```bibtex
@mastersthesis{adversarial_viz_2025,
  title={Adversarial Self-Evolving Visualization System},
  author={Your Name},
  year={2025},
  school={Your University}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Advisor: Professor [Name]
- Built with PyTorch, Plotly, and various LLM APIs

---

**Status**: Active Development
**Last Updated**: 2024-12-29
