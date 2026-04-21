# exp5b seed 42 分析報告

**Results file**: [experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json](../../experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json)
**分析日期**: 2026-04-20
**目的**: 在跑 seed 123 前，釐清 seed 42 的三個判讀模糊點。

---

## 📌 TL;DR — 三個判讀模糊點的結論

| 模糊點 | 結論 | 信心 |
|--------|------|------|
| 1. L2 severity 提升代表 Red 變強？ | ❌ **不是**。severity 是 curriculum 層級決定的離散值（L1=0.3/L2=0.6），Red 完全沒學會「產生更嚴重的攻擊」 | 高 |
| 2. L2 severity 是否持續爬升？ | ❌ **plateau**。L2 全期 smoothed 嚴格落在 0.46-0.49，沒有時間趨勢 | 高 |
| 3. Red LoRA 是否還在有效學習？ | ⚠️ **loss 在降，但 Red 陷入 combo collapse** — 58% 的 L2 攻擊都用同一組 `baseline+color+truncated` | 中 |
| 4. 改動 3 (failure cap) 是否真的平衡？ | ✅ **完全生效**，6 次 Red LoRA 訓練全部 1:1，零 fallback 觸發 | 高 |

**對 seed 123 的建議**：
1. 不要再用 `avg_severity` 當作 Red 能力指標 — 它只反映 curriculum level
2. 需要額外監控**攻擊類型分布 entropy** 和 **最頻繁 combo 占比** 來驗證 change 2 的真正效果
3. 若 seed 123 也出現單一 combo > 50% 占比，就是 exp5b 系統性的 **combo collapse**，change 2 需要重新設計

---

## Table 1 — Per-Misleader-Type Severity 比較

### 1a. exp5b seed 42：L1 vs L2 原始數據

| Misleader Type | L1 (ep 0-15) n | L1 sev | L1 distinct | L2 (ep 17-67) n | L2 sev | L2 distinct |
|---|---:|---:|---|---:|---:|---|
| baseline_manipulation | 207 | 0.300 | {0.3} | 3131 | 0.600 | {0.6} |
| color_manipulation | 480 | 0.300 | {0.3} | 230 | 0.600 | {0.6} |
| 3d_distortion | 300 | 0.300 | {0.3} | 11 | 0.600 | {0.6} |
| aspect_ratio_distortion | 180 | 0.300 | {0.3} | 98 | 0.600 | {0.6} |
| cherry_picking | 20 | 0.300 | {0.3} | 308 | 0.600 | {0.6} |
| missing_axis_labels | 17 | 0.300 | {0.3} | 47 | 0.600 | {0.6} |
| inconsistent_intervals | 17 | 0.300 | {0.3} | 23 | 0.600 | {0.6} |
| non_linear_scale | 11 | 0.300 | {0.3} | 36 | 0.600 | {0.6} |
| legend_manipulation | 8 | 0.300 | {0.3} | 15 | 0.600 | {0.6} |
| inverted_axis | 1 | 0.300 | {0.3} | 29 | 0.600 | {0.6} |
| misrepresentation | 2 | 0.300 | {0.3} | 7 | 0.600 | {0.6} |
| context_omission | 2 | 0.300 | {0.3} | 11 | 0.600 | {0.6} |
| truncated_axis | 0 | — | — | 9 | 0.600 | {0.6} |
| misleading_annotation | 1 | 0.300 | {0.3} | 0 | — | — |
| `none` (no attack) | 333 | 0.000 | {0.0} | 1074 | 0.000 | {0.0} |

### 1b. exp5 三個 seed（全部卡 L1）嚴重度對照

| Misleader Type | exp5 seed 42 n / sev | exp5 seed 123 n / sev | exp5 seed 456 n / sev |
|---|---:|---:|---:|
| baseline_manipulation | 2044 / 0.300 | 1015 / 0.300 | 1114 / 0.300 |
| aspect_ratio_distortion | 2961 / 0.300 | 1280 / 0.300 | 800 / 0.300 |
| color_manipulation | 500 / 0.300 | 327 / 0.300 | 402 / 0.300 |
| 3d_distortion | 214 / 0.300 | 139 / 0.300 | 137 / 0.300 |
| ... (其他皆為 0.300) | ... | ... | ... |

### 🔑 Table 1 重大發現

**severity 是 curriculum level 指派的離散值，不是 Red learn 來的指標。**

- L1 的所有攻擊類型 severity 都是 **確定等於 0.300**（stdev=0）
- L2 的所有攻擊類型 severity 都是 **確定等於 0.600**
- exp5 三個 seed 因為卡 L1，所有攻擊 severity 也都是 0.300

**推論**：exp5 的「severity collapse 在 0.20-0.26」其實只是 `0.3 × P(攻擊率)` 的自然結果（P(attack) ≈ 70-85%）。Red 並沒有「退化」變 subtle — 它只是無法離開 L1。

**exp5b 的「severity 0.474」同理** = `0.6 × P(attack in L2)`，單純是 curriculum 升 L2 的結果，**不代表 change 2 (strategy pivot + DIVERSIFY hint) 讓 Red 學會產生更嚴重的攻擊**。

### 🚨 Mode collapse：L2 攻擊類型分布高度集中

| Phase | 總攻擊數 | 使用類型數 | Top-1 類型占比 |
|-------|---------:|----------:|--------------:|
| L1 (ep 0-15) | 1246 | 13 | color_manipulation **38.5%** |
| L2 (ep 17-67) | 3954 | 13 | baseline_manipulation **79.2%** |

**L2 的 top-1 strategy_combo**：`baseline + color + truncated_axis` = 2290/3954 = **58%** 的 L2 攻擊全用這一組三件套。

這是 exp5b 特有的新退化模式 — **combo collapse**。L1 時 Red 會在 4+ 個主要類型間切換；升 L2 後 Red 找到一個高成功率 combo 就抱著打到底。

---

## Table 2 — L2 階段 severity 時間序列

### 每個 L2 epoch 的 avg_severity（epoch-level）

```
ep17 0.474  ep25 0.422  ep33 0.431  ep41 0.469  ep49 0.465  ep57 0.527  ep65 0.448
ep18 0.461  ep26 0.520  ep34 0.522  ep42 0.444  ep50 0.482  ep58 0.478  ep66 0.447
ep19 0.479  ep27 0.448  ep35 0.468  ep43 0.484  ep51 0.471  ep59 0.448  ep67 0.495
ep20 0.503  ep28 0.474  ep36 0.480  ep44 0.464  ep52 0.482  ep60 0.492
ep21 0.491  ep29 0.448  ep37 0.510  ep45 0.461  ep53 0.467  ep61 0.434
ep22 0.458  ep30 0.508  ep38 0.489  ep46 0.456  ep54 0.453  ep62 0.461
ep23 0.478  ep31 0.501  ep39 0.492  ep47 0.441  ep55 0.436  ep63 0.505
ep24 0.455  ep32 0.509  ep40 0.467  ep48 0.495  ep56 0.479  ep64 0.479
```

### 5-epoch 平滑

| Phase | Smoothed avg_severity 區間 |
|-------|---------------------------|
| L2 早期 (ep 17-25) | 0.467 - 0.482 |
| L2 中期 (ep 35-45) | 0.461 - 0.494 |
| L2 晚期 (ep 55-67) | 0.463 - 0.485 |

### 🔑 Table 2 重大發現

**L2 severity 完全 plateau。** 整個 51 個 L2 epoch 的 smoothed 均值全部落在 **0.46-0.49** 的狹窄區間，沒有任何「越晚越 severe」的學習趨勢。

原因在 Table 1 已經解釋：severity 不是可學習的指標。每個 L2 attack 的 severity 固定為 0.6，non-attack 為 0.0，所以 avg_severity 只反映 P(attack) 的 noise。

**推論**：若要看「Red 是否學會產生更強的攻擊」，**不能用 avg_severity**。需要新的 proxy 指標（例如：**strategy_combo 中元素數**、**攻擊類型 entropy**、或 critic_score）。

---

## Table 3 — Red LoRA v1-v7 訓練細節

### Red LoRA 每個 version 的 training loss & runtime

| Version | Epoch trigger | Samples | Training loss | Runtime (s) | Loss Δ vs 前一版 |
|---------|:-------------:|--------:|--------------:|------------:|-----------------:|
| coldstart_v1 | — | 2000 (SFT cold-start) | **1.205** | 1920 | — |
| finetune_v2 | ep 14 | 232 | **6.232** | 232 | +5.027 |
| finetune_v3 | ep 24 | 366 | **4.960** | 341 | **-1.272** |
| finetune_v4 | ep 34 | 484 | **4.107** | 453 | **-0.853** |
| finetune_v5 | ep 44 | 586 | **3.702** | 544 | **-0.405** |
| finetune_v6 | ep 54 | 744 | **3.245** | 692 | **-0.457** |
| finetune_v7 | ep 64 | 864 | **3.004** | 815 | **-0.241** |

### Blue LoRA 對照

| Version | Epoch | Samples | Loss | Runtime (s) |
|---------|:-----:|--------:|-----:|------------:|
| finetune_v1 | ep 9 | 487 | **1.249** | 854 |
| finetune_v2 | ep 19 | 749 | **0.809** | 1319 |
| finetune_v3 | ep 29 | 915 | **0.662** | 1592 |
| finetune_v4 | ep 39 | 962 | **0.631** | 1899 |
| finetune_v5 | ep 49 | 1000 | **0.611** | 1766 |
| finetune_v6 | ep 59 | 1000 | **0.611** | 1745 |

### 🔑 Table 3 重大發現

**Red LoRA 確實在學習**：
- v2→v7 loss 單調下降（6.23 → 3.00），**減幅 52%**
- 每一版都比前一版低（v2→v3 降 1.27 最顯著）
- 但邊際改善在變小（v6→v7 只降 0.24）— 接近收斂

**Blue LoRA 已收斂**：
- v5 和 v6 loss 完全相同（0.611），代表 Blue 在 1000 sample 上已經榨乾所有 signal

**但 loss 下降 ≠ 攻擊品質提升**。結合 Table 1 的 combo collapse 現象看：
- Red LoRA 在學「如何複製成功的 `baseline+color+truncated` 三件套」
- 不是在學「如何產生多樣、新穎的攻擊」
- 這違背 change 2 的設計意圖

> **⚠️ 警示**：Red coldstart_v1 loss=1.205 比 v2 loss=6.232 還低，是因為 coldstart 是 2000 samples 的預訓練 SFT，語料跟 v2 onwards 的 online episode samples 分布不同。不代表 coldstart 比 v2 好。

---

## Table 4 — SUCCESS:FAILURE Ratio 實際驗證

### 每次 Red LoRA 訓練的樣本組成

| Version | 總樣本 | SUCCESS | FAILURE | 比例 | Fallback 觸發？ |
|---------|-------:|--------:|--------:|:----:|:---------------:|
| finetune_v2 (ep 14) | 232 | **116** | **116** | **1:1** | ❌ No |
| finetune_v3 (ep 24) | 366 | **183** | **183** | **1:1** | ❌ No |
| finetune_v4 (ep 34) | 484 | **242** | **242** | **1:1** | ❌ No |
| finetune_v5 (ep 44) | 586 | **293** | **293** | **1:1** | ❌ No |
| finetune_v6 (ep 54) | 744 | **372** | **372** | **1:1** | ❌ No |
| finetune_v7 (ep 64) | 864 | **432** | **432** | **1:1** | ❌ No |

### 🔑 Table 4 重大發現

**Change 3 (failure_cap = min(len(FAILURE), len(SUCCESS))) 完美生效：**
- 所有 6 次 Red LoRA 訓練都是**精確 1:1 ratio**
- 零次觸發 cold-start fallback（只有 SUCCESS=0 時才會啟用 50-sample FAILURE-only 路徑）
- SUCCESS 樣本從 v2 的 116 成長到 v7 的 432（3.7×），代表 Red 持續累積成功攻擊

**這個改動是三個改動中唯一可以百分百確認運作如預期的。**

---

## 綜合判讀：exp5b 改動的真實影響

### 原本宣稱的 exp5 三大退化模式

| exp5 問題 | exp5b seed 42 實際結果 | 改動歸因 |
|-----------|----------------------|---------|
| Curriculum 卡 L1 | ✅ **Epoch 16 升 L2** | **Change 1** 直接歸因（降低門檻 0.15→0.10 + require_trend=false） |
| Severity collapse | ⚠️ **偽解決** — L2 severity 0.47 只是 curriculum 基準值 0.6 × P(attack)，不是 Red 變強 | 無歸因（change 2 未能證明有效） |
| Learnability regression | ⚠️ 沒改善（L1=0.290 → L2=0.213 反而變差） | 無歸因 |

### 三個改動的實際貢獻

| 改動 | 設計目標 | 觀測結果 | Verdict |
|------|---------|---------|---------|
| **Change 1** 降 curriculum 門檻 | 前 20 epoch 升 L2 | ep 16 升 L2 | ✅ **明確有效** |
| **Change 2** strategy pivot + DIVERSIFY hint | Red 換策略而非降強度 | Red 在 L2 陷入單一 combo collapse（58% baseline+color+truncated） | ❌ **反向效果** |
| **Change 3** 1:1 SUCCESS/FAILURE cap | 平衡訓練信號 | 6 次訓練全部精確 1:1 | ✅ **機制層面完美** |

### 新發現的 exp5b 特有 degradation

**Combo collapse**：L2 階段 79% 的攻擊集中在 baseline_manipulation 一個類型、58% 集中在 `baseline+color+truncated` 一個 combo。這可能是 change 2 的 `DIVERSIFY hint` 反而讓 Red 學會「要多嘗試就把 combo 拼長一點」而非「嘗試真正不同的類型」。

---

## 對 seed 123 的執行建議

### 保留原設定跑 seed 123

**不需要**在跑 seed 123 前修改任何改動。但要**補充監控指標**驗證真正的 Red 多樣性：

1. **Attack type entropy**：每個 epoch 計算 Shannon entropy 於 misleader_type 分布
2. **Top-combo concentration**：最頻繁 strategy_combo 的占比（seed 42 = 58%）
3. **Novel combo rate**：每個 epoch 的 novel candidate 數量變化

### 若 seed 123 也出現 combo collapse

代表 change 2 有系統性副作用，需要重設計 DIVERSIFY hint：
- 改為「penalize combo repetition」而非「suggest diversification」
- 或在 reward function 加 entropy bonus

### 若 seed 123 反而多樣性高

代表 seed 42 是 outlier。可以繼續跑 seed 456。

### 獨立確認 change 2 是否有效的最小 ablation

建議在跑完三個 seed 後，做一個 **change 2 only ablation**（保留 change 1 + change 3，把 change 2 還原為 exp5 的 `_construct_subtler_version`），跑 1 個 seed 對比 combo collapse 是否消失。這會直接回答 change 2 的 causal effect。

---

## 附錄：數據來源

- Episode JSONs: [logs/exp5b_vl7b_adversarial_seed42/episodes/](../../logs/exp5b_vl7b_adversarial_seed42/episodes/) （68 檔）
- Red LoRA subprocess results: [outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/](../../outputs/exp5b_vl7b_adversarial/red-agent-evolved_lora_checkpoints_seed42/)
- Training data JSONL: 同目錄下 `finetune_v*_epoch*/training_data.jsonl`
- Top-level summary: [experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json](../../experiments/results/exp5b_vl7b_adversarial_seed42_20260420_004119.json)
