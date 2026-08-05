# 論文待改清單 — 2026-06-14

> 由 `scripts/thesis_diff_check.py` 自動產生，**未修改任何 .tex**。
> 請逐項確認後，再口頭請 Claude Code 改對應 .tex。

## 來源
- 正典 config：`experiments/configs/exp30_redcombo_vlora_volmatched.yaml`
- model-only 來源：`experiments/results/external_eval_adversarial_vs_supervised.json`
- fused/生成式 來源：`experiments/results/fusion_ablation_latest.json`
- manifest：`scripts/thesis_metrics_manifest.yaml`

## ⚠️ 需處理（DRIFT，0 項）

（無）

## ✅ 一致（15 項，供參）
- **生成式介面 BalAcc（雙峰坍縮 baseline）**：論文 `0.57` ≈ 實驗 `0.57`
- **分類頭 model-only BalAcc（best-Youden）**：論文 `0.7` ≈ 實驗 `0.72`
- **fused（分類頭 + 11-rule linter）BalAcc**：論文 `0.83` ≈ 實驗 `0.84`
- **負樣本比例**：論文 `50%` ≈ 實驗 `0.5`
- **Blue 偵測後端**：論文 `分類頭 classifier_head` ≈ 實驗 `classifier_head`
- **Red 動作空間**：論文 `Combo 結構化` ≈ 實驗 `combo`
- **Red Agent 基礎模型**：論文 `Red VL-3B / Blue VL-7B（分離）` ≈ 實驗 `unsloth/Qwen2.5-VL-3B-Instruct`
- **Blue Agent 基礎模型**：論文 `Qwen2.5-VL-7B` ≈ 實驗 `Qwen/Qwen2.5-VL-7B-Instruct`
- **課程 L1 比例**：論文 `30%` ≈ 實驗 `0.3`
- **課程 L2 比例**：論文 `50%` ≈ 實驗 `0.5`
- **課程 L3 比例**：論文 `20%` ≈ 實驗 `0.2`
- **課程級別數**：論文 `五級 (5)` ≈ 實驗 `5`
- **GRPO 群組大小**：論文 `8` ≈ 實驗 `8`
- **Phase 2 epoch 數（是否真的串聯跑）**：論文 `已誠實化：Phase1/Phase2 分離實驗、串聯為設計藍圖` ≈ 實驗 `0`
- **每 Epoch 的 Episode 數**：論文 `8` ≈ 實驗 `8`

## ℹ️ 待人工確認（1 項，無機器可讀來源）
- **實驗次數 / 干預維度**：論文 `九至十次實驗、六個干預維度`　位置：thesis-latex/chapters/02-abstract-zh.tex:5<br>thesis-latex/chapters/02-abstract-zh.tex:23<br>thesis-latex/chapters/03-abstract-en.tex:3<br>thesis-latex/chapters/03-abstract-en.tex:23<br>…等 5 處
  - 無單一機器可讀來源；請人工核對 experiments/results/ 實際跑過的主實驗數與干預維度

