# data/ 導覽

📖 **Language / 語言:** [English](README.md) · **繁體中文**

訓練與評測用資料集。大型外部資料集（Misviz 等）不入版控，下載方式見主 README 的 Datasets 一節。

## SFT 資料集（JSONL）

| 檔案 | 用途 |
|------|------|
| `red_agent_coldstart_sft*.jsonl`（v5/v6/v7） | Red Agent 冷啟動 SFT（自由格式時期，逐版演進） |
| `red_combo_coldstart_sft.jsonl` / `_vocab20.jsonl` | Red combo 結構化攻擊決策 SFT（12 種 / 擴充後 20 種動作空間） |
| `blue_misviz_synth_sft_v1~v3.jsonl` | Blue Agent 的 misviz_synth SFT 資料（逐版演進） |
| `red_blindspots_vloracritic.jsonl` | 盲點採集所得的 Red 攻擊樣本 |

## 子資料夾

| 資料夾 | 內容 |
|--------|------|
| `blindspot17/` | 17 類盲點掃描資料集（§5.3 範疇邊界分析用） |
| `thesis_demos/` | 論文與展示用示範圖表資料 |
| `stage1/` | Stage 1 藍方複雜圖補訓練資料 |
| `idea3/` | 第三方渲染器重現實驗資料 |
| `cache/` | 特徵快取（本機，未版控） |
