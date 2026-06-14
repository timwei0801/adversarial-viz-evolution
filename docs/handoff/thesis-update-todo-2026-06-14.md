# 論文待改清單 — 2026-06-14

> 由 `scripts/thesis_diff_check.py` 自動產生，**未修改任何 .tex**。
> 請逐項確認後，再口頭請 Claude Code 改對應 .tex。

## 來源
- 正典 config：`experiments/configs/exp30_redcombo_vlora_volmatched.yaml`
- model-only 來源：`experiments/results/external_eval_adversarial_vs_supervised.json`
- fused/生成式 來源：`experiments/results/fusion_ablation_latest.json`
- manifest：`scripts/thesis_metrics_manifest.yaml`

## ⚠️ 需處理（DRIFT，5 項）

| 項目 | 論文位置 | 論文現值 | 實驗新值 | 來源 | 建議動作 |
|---|---|---|---|---|---|
| 分類頭 model-only BalAcc（best-Youden） | thesis-latex/chapters/02-abstract-zh.tex:23<br>thesis-latex/chapters/03-abstract-en.tex:23<br>thesis-latex/chapters/04b-ch1-contribution.tex:25<br>thesis-latex/chapters/04b-ch1-contribution.tex:33<br>…等 6 處 | `0.7` | `0.72` | experiments/results/external_eval_adversarial_vs_supervised.json :: cells.B_synth.best_youden_balacc | 確認正確值並更新論文（論文 0.70 ≈ frozen head 0.7037；最新 Step-3 vision-LoRA = 0.7223（會被標 DRIFT 供你確認引用哪個）） |
| fused（分類頭 + 11-rule linter）BalAcc | thesis-latex/chapters/02-abstract-zh.tex:23<br>thesis-latex/chapters/03-abstract-en.tex:23<br>thesis-latex/chapters/04b-ch1-contribution.tex:25 | `0.83` | `0.84` | experiments/results/fusion_ablation_latest.json :: by_adapter.exp30_ep19.fused_balacc | 確認正確值並更新論文（舊值 0.82=0.8255(frozen)；最新 0.8328~0.8358(Step-3 head+linter)。fusion dump 由 run_full_fusion_ablation.py --dump 產生） |
| 負樣本比例 | thesis-latex/chapters/06-ch3-method.tex:34 | `20%` | `0.5` | experiments/configs/exp30_redcombo_vlora_volmatched.yaml :: training.negative_sample_ratio | 確認論文敘述或更新為實際設定 |
| Red Agent 基礎模型 | thesis-latex/chapters/06-ch3-method.tex:47 | `Qwen2.5-VL-7B（同時作 Red/Blue 後端）` | `unsloth/Qwen2.5-VL-3B-Instruct` | experiments/configs/exp30_redcombo_vlora_volmatched.yaml :: model.red_base_model | 確認論文敘述或更新為實際設定（config 實際 Red=VL-3B、Blue=VL-7B（非對稱）；論文寫兩者皆 7B） |
| Phase 2 epoch 數（是否真的串聯跑） | thesis-latex/chapters/06-ch3-method.tex:36<br>thesis-latex/chapters/06-ch3-method.tex:38 | `描述為 Phase1→Phase2 串聯` | `0` | experiments/configs/exp30_redcombo_vlora_volmatched.yaml :: training.phase2_epochs | 確認論文敘述或更新為實際設定（config phase2_epochs=0 → Phase 2 未串聯跑（handoff 要求誠實處理）。expected 設 1 以強制標 DRIFT 提醒） |

## ✅ 一致（9 項，供參）
- **生成式介面 BalAcc（雙峰坍縮 baseline）**：論文 `0.57` ≈ 實驗 `0.57`
- **Blue 偵測後端**：論文 `分類頭 classifier_head` ≈ 實驗 `classifier_head`
- **Red 動作空間**：論文 `Combo 結構化` ≈ 實驗 `combo`
- **Blue Agent 基礎模型**：論文 `Qwen2.5-VL-7B` ≈ 實驗 `Qwen/Qwen2.5-VL-7B-Instruct`
- **課程 L1 比例**：論文 `30%` ≈ 實驗 `0.3`
- **課程 L2 比例**：論文 `50%` ≈ 實驗 `0.5`
- **課程 L3 比例**：論文 `20%` ≈ 實驗 `0.2`
- **課程級別數**：論文 `五級 (5)` ≈ 實驗 `5`
- **GRPO 群組大小**：論文 `8` ≈ 實驗 `8`

## ℹ️ 待人工確認（1 項，無機器可讀來源）
- **實驗次數 / 干預維度**：論文 `九至十次實驗、六個干預維度`　位置：thesis-latex/chapters/02-abstract-zh.tex:5<br>thesis-latex/chapters/02-abstract-zh.tex:23<br>thesis-latex/chapters/03-abstract-en.tex:3<br>thesis-latex/chapters/03-abstract-en.tex:23<br>…等 5 處
  - 無單一機器可讀來源；請人工核對 experiments/results/ 實際跑過的主實驗數與干預維度

