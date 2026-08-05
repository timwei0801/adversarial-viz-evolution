# outputs/ 導覽 — 實驗產出與論文章節對照

📖 **Language / 語言:** [English](README.md) · **繁體中文**

本資料夾存放各實驗的執行產出（結果 JSON、訓練曲線、生成圖表、SFT 資料）。
資料夾以實驗編號命名；下表對照每個實驗在**論文（[thesis-latex/main.pdf](../thesis-latex/main.pdf)）**中的位置。

> 部分大型產出（模型權重、LoRA checkpoint）僅存在本機/伺服器，未納入版控，表中以「本機」標註。

## 核心結果（論文第五章）

| 資料夾 | 對應論文 | 內容 |
|--------|----------|------|
| `exp25cls/` | **§5.1 主結果**、§5.2 機制分析 | 分類頭（classifier head）實驗：凍結視覺編碼器 + sigmoid 頭，balanced accuracy 0.57 → 0.70 的核心證據 |
| `exp25grpo_oracle_rerun_postfix/`、`exp25grpo_step2_pilot/` | §5.2 | 生成式 JSON 解碼介面的對照組（雙峰坍縮現象） |
| `benchmark_results/` | §5.5 混合偵測 | 外部基準評測結果（misviz_synth 等），規則式 linter + 學習式融合達 0.83 |
| `idea3_plotly_showcase/` | §5.4 渲染器位移 | 第三方渲染器（Plotly）重現的乾淨/攻擊圖表對，渲染器位移分析素材 |
| `phase2/` | **§5.6 Phase 2 生成自進化與軍備競賽** | 最大的資料夾：Generator 自進化全程產出（fullrun、armsrace r2/r3、alpha critic 等各輪次的圖表與結果） |
| `blindspot17/` | §5.3 範疇邊界 | 17 類盲點掃描結果 |

## Phase 1 對抗訓練歷程（論文第三、四章方法演進）

| 資料夾 | 內容 |
|--------|------|
| `exp6sysopt_vl7b_adversarial/` | Qwen2.5-VL-7B 紅藍對抗訓練基線（seed 42），含 Blue SFT 資料與逐 episode 圖表 |
| `exp15_dual_grpo_seed42/` | Dual-GRPO 首版 |
| `exp16_dual_grpo_asymmetric_seed42/` | 非對稱 Dual-GRPO |
| `exp17_diver_diversity_seed42/` | DIVER 多樣性獎勵 |
| `exp14_grpo_full/` | GRPO 完整訓練（本機） |

## 僅本機的模型產物（未版控）

`gguf_models/`、`red_gguf_models/`、`lora_checkpoints/`、`red_lora_checkpoints/` —
訓練完成的 GGUF 量化模型與 LoRA adapter。重現方式見 [experiments/](../experiments/) 的
configs 與 [docs/handoff/](../docs/handoff/) 的 server 執行 prompt。

## 想深入了解某個實驗？

每個實驗的設計動機、結果解讀與結論，都記錄在 [docs/analysis/](../docs/analysis/)
中對應日期的分析報告（例如 `2026-05-28-v25cls-breakthrough.md` 對應分類頭突破）。
