# data/ Guide

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

Datasets for training and evaluation. Large external datasets (Misviz etc.) are not
version-controlled — see the Datasets section of the main README for download instructions.

## SFT datasets (JSONL)

| File | Purpose |
|------|---------|
| `red_agent_coldstart_sft*.jsonl` (v5/v6/v7) | Red Agent cold-start SFT (free-form era, versioned evolution) |
| `red_combo_coldstart_sft.jsonl` / `_vocab20.jsonl` | Red combo structured attack-decision SFT (12-type / expanded 20-type action space) |
| `blue_misviz_synth_sft_v1~v3.jsonl` | Blue Agent misviz_synth SFT data (versioned evolution) |
| `red_blindspots_vloracritic.jsonl` | Red attack samples harvested from blind-spot mining |

## Subfolders

| Folder | Contents |
|--------|----------|
| `blindspot17/` | 17-class blind-spot scan dataset (used for the §5.3 scope-boundary analysis) |
| `thesis_demos/` | Demo chart data for the thesis and showcase |
| `stage1/` | Stage 1 Blue complex-chart supplementary training data |
| `idea3/` | Third-party renderer reproduction experiment data |
| `cache/` | Feature caches (local only, not version-controlled) |
