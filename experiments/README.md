# experiments/ Guide

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

Experiment scripts and configs. Each experiment's **result analysis** lives in
[docs/analysis/](../docs/analysis/), and its **run artifacts** in [outputs/](../outputs/README.md)
(which has the experiment ↔ thesis-section mapping table).

## Key entry points

| Location | Contents |
|----------|----------|
| [configs/](configs/) | Canonical YAML configs for all experiments (100+, named by exp number; exp30/exp31 = final Dual-GRPO, v25cls = classifier head) |
| `v25cls_*.py` | **Classifier-head main result**: feature extraction → training → evaluation trilogy |
| `exp7_vl7b_adversarial.py` | Phase 1 Dual-GRPO adversarial training main runner |
| `run_full_fusion_ablation.py`, `run_modality_ablation.py` | §5.5 fusion ablation, modality ablation |
| `run_*_eval.py`, `aggregate_external_eval.py` | External benchmark evaluation and aggregation |
| [results/](results/) | Result JSON files (named by experiment + seed + timestamp) |

## Subfolders

| Folder | Contents |
|--------|----------|
| `analysis/` | Result-analysis helper scripts |
| `phase2/` | Phase 2 generator self-evolution experiment scripts |
| `red_combo/` | Red combo attack-pipeline experiments (incl. render validation matrix) |
| `stage1/` | Stage 1 Blue complex-chart supplementary training |
| `blindspot17/` | 17-class blind-spot scan |
| `oracle_step1/`, `oracle_audit/` | Oracle labeling experiments and audits |
| `render_audit/` | Renderer audits |
| `idea3/` | Third-party renderer (Plotly) reproduction experiments |
| `scout/` | Scout-run (pilot scan) scripts |
| `thesis_demos/` | Thesis demo chart generation |
| `templates/` | Experiment templates |
| `validation_charts_v7e/`, `validation_results/` | Claude-judge validation charts and results |
| `audit/` | Experiment audits |
