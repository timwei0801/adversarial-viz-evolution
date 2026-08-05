# scripts/ Guide

📖 **Language / 語言:** **English** · [繁體中文](README.zh-TW.md)

| Script | Purpose |
|--------|---------|
| `critic_api.py` | Backend Critic API for the interactive [showcase/](../showcase/): serves scoring on the GPU server; the frontend targets it via `?api=`; `--fake` simulates offline |
| `demo-open.command` | One-click showcase launcher for macOS |
| `start_vllm_server.sh`, `start_vllm_exp31.sh` | vLLM inference service launchers |
| `test_vllm_connection.py` | vLLM connectivity test |
| `generate_red_sft_data.py`, `generate_v5_augmentation.py`, `augment_sft_data_layer.py` | Red SFT data generation and augmentation |
| `generate_phase2_datasets.py` | Phase 2 dataset generation |
| `thesis_diff_check.py`, `refresh_thesis_diff.sh` | Thesis-number vs. code consistency checks |
| `run_remaining_experiments.sh` | Batch runner for remaining experiments |
