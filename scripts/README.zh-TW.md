# scripts/ 導覽

📖 **Language / 語言:** [English](README.md) · **繁體中文**

| 腳本 | 用途 |
|------|------|
| `critic_api.py` | 互動展示（[showcase/](../showcase/)）的後端 Critic API：在 GPU server 上提供評分服務，前端以 `?api=` 指定位址；`--fake` 可離線模擬 |
| `demo-open.command` | macOS 一鍵開啟展示 |
| `start_vllm_server.sh`、`start_vllm_exp31.sh` | vLLM 推論服務啟動 |
| `test_vllm_connection.py` | vLLM 連線測試 |
| `generate_red_sft_data.py`、`generate_v5_augmentation.py`、`augment_sft_data_layer.py` | Red SFT 資料生成與擴增 |
| `generate_phase2_datasets.py` | Phase 2 資料集生成 |
| `thesis_diff_check.py`、`refresh_thesis_diff.sh` | 論文數值與程式碼一致性檢查 |
| `run_remaining_experiments.sh` | 批次補跑實驗 |
