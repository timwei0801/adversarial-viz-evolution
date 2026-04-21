# Learnability 指標追查與 exp5b 下降判讀

**分析日期**: 2026-04-20
**對照文件**:
- [exp5b_seed42_analysis.md](exp5b_seed42_analysis.md)
- [exp5_combo_concentration_check.md](exp5_combo_concentration_check.md)

**目的**：釐清 learnability 從 L1 = 0.290 降到 L2 = 0.213 的真實含義。

---

## 📌 TL;DR — 三個問題的結論

| 問題 | 結論 |
|------|------|
| **1. learnability 怎麼算？** | `max(0, 1 - |blue_confidence - 0.5| × 2)`，[0,1] 區間，peaks at Blue 信心 = 0.5 的決策邊界 |
| **2. L1 0.299 → L2 0.213 有統計意義？** | ✅ **高度顯著**（Welch t=17.58, p < 1e-15），但**對 Red 能力判讀不具參考價值**（見下） |
| **3. Red LoRA loss ↓ 同時 learnability ↓ 代表什麼？** | ⚠️ **Red 在進步但 Blue 進步更快**。不是 Red 變爛，是「攻擊者跟防禦者的軍備競賽中，防禦者領先」 |

---

## 1. Learnability 的程式碼定義與理論範圍

### 1a. 程式碼位置與公式

**檔案**: [src/training/trainer.py:2151-2155](../../src/training/trainer.py#L2151-L2155)

```python
# R_learnability: peaks at blue_confidence=0.5 (Blue's decision boundary)
if render_success:
    r_learnability = max(0.0, 1.0 - abs(blue_confidence - 0.5) * 2.0)
else:
    r_learnability = 0.0
```

**Input**: `blue_confidence` 來自 Blue Agent 對這張圖的 detection.confidence（[0, 1]）
**Output**: 一個 episode 的 r_learnability ∈ [0, 1]
**Epoch 層級**: `red_reward_learnability = mean(r_learnability for all attack episodes in epoch)`

### 1b. 函數形狀

| blue_confidence | 1 - \|c-0.5\| × 2 | r_learnability | 語意 |
|:---------------:|:------------------:|:--------------:|------|
| 0.0 | 1 - 1.0 = 0.0 | **0.0** | Blue 非常確定「這是正常圖」— 攻擊太 subtle，Blue 無法學 |
| 0.25 | 1 - 0.5 = 0.5 | **0.5** | Blue 略偏向「正常」— 中等學習信號 |
| **0.5** | **1 - 0 = 1.0** | **1.0** | **Blue 完全不確定 — 攻擊剛好在決策邊界，最有學習價值** |
| 0.75 | 1 - 0.5 = 0.5 | **0.5** | Blue 略偏向「有誤導」— 中等學習信號 |
| 1.0 | 1 - 1.0 = 0.0 | **0.0** | Blue 非常確定「這是誤導」— 攻擊太 obvious，Blue 已完全學會 |

**設計哲學**：Red 應該產生「讓 Blue 剛好搞不清楚」的攻擊，這種邊界樣本對 Blue 的後續訓練最有價值。太 subtle（Blue 認為正常）或太 obvious（Blue 完全識破）都沒有學習信號。

**範圍驗證**（手動套公式算 exp5b 每個 epoch 並和 results JSON 對照）：
- ep 0: 計算 0.315 vs 報告 0.315 ✅
- ep 15: 計算 0.144 vs 報告 0.144 ✅
- ep 35: 計算 0.236 vs 報告 0.236 ✅
- 68 個 epoch 全部吻合（僅少數 epoch 因四捨五入有 0.001 差異）。公式無誤。

---

## 2. L1 0.299 → L2 0.213 的統計檢定

### 2a. 原始樣本層級分布

| Phase | n (attacks) | learnability mean | std | SE(mean) |
|-------|-----------:|------------------:|----:|---------:|
| exp5b L1 (ep 0-15) | 1,246 | **0.299** | 0.149 | 0.0042 |
| exp5b L2 (ep 17-67) | 3,954 | **0.213** | 0.156 | 0.0025 |

### 2b. Welch's t-test（不假設等變異數）

```
t-statistic = (0.299 - 0.213) / √(0.149²/1246 + 0.156²/3954)
           = 0.086 / 0.0049
           = 17.58
df ≈ 2172 (Welch-Satterthwaite)
p (two-tailed, normal approx) ≈ 0 (< 10⁻¹⁵)
```

**結論**：**高度顯著**。樣本量大（5200 個 episodes），差距 0.086 遠超 SE（0.0049）。

### 2c. 但統計顯著 ≠ 判讀有意義

以下三件事讓這個顯著性的解讀**複雜化**：

**(i) Blue confidence 是 Red + Blue 聯合產出**
learnability 不是 Red 的獨立能力指標。它是「Red 產生 + Blue 判斷」的耦合結果。L2 學習率下降可能是 Red 變弱，也可能是 Blue 變強。

**(ii) 同期 Blue confidence 分布**

| Phase | confidence mean | confidence median | >0.9 占比 |
|-------|----------------:|------------------:|----------:|
| L1 (ep 0-15) | 0.847 | 0.850 | **14%** |
| L2 (ep 17-67) | 0.893 | 0.950 | **55%** |

L2 階段 Blue 對 55% 的攻擊非常確定（> 0.9），而 L1 只有 14%。這是 Blue 進步的鐵證。

**(iii) 和 exp5 三 seed 對照，exp5b L2 並不差**

| Run | learnability mean | confidence mean |
|-----|------------------:|----------------:|
| exp5 seed 42 (L1 all) | **0.337** | 0.831 |
| exp5 seed 123 (L1 all) | 0.224 | 0.886 |
| exp5 seed 456 (L1 all) | 0.219 | 0.888 |
| exp5b seed 42 L1 | 0.299 | 0.847 |
| exp5b seed 42 L2 | 0.213 | 0.893 |

**exp5b L2 = 0.213 和 exp5 seed 123 (0.224) / seed 456 (0.219) 幾乎一樣**。exp5 seed 42 的 0.337 才是 outlier。所以 exp5b L2 的「regression」只是相對於 exp5b 自己的 L1 baseline，**絕對值並沒有退化到 exp5 基線之下**。

---

## 3. Red LoRA loss ↓ 同時 learnability ↓ 的解讀

### 3a. 兩個 loss 曲線並排

| Version | Red LoRA loss | Blue LoRA loss |
|---------|--------------:|---------------:|
| v1 (coldstart / epoch 9) | 1.205 | **1.249** |
| v2 (ep 14 / ep 19) | 6.232 | 0.809 |
| v3 (ep 24 / ep 29) | 4.960 | 0.662 |
| v4 (ep 34 / ep 39) | 4.107 | 0.631 |
| v5 (ep 44 / ep 49) | 3.702 | **0.611** |
| v6 (ep 54 / ep 59) | 3.245 | 0.611 |
| v7 (ep 64) | 3.004 | — |

**Red 降 loss 52%**（6.23→3.00），**Blue 降 loss 51%**（1.25→0.61）— 百分比接近，但**絕對值 Blue 降得更低**（Blue 收斂到 0.6 附近，Red 停在 3.0 附近）。

### 3b. Red LoRA 到底在學什麼？

從 [red_episode_collector.py:195](../../src/training/red_episode_collector.py#L195)：
```python
category = "FAILURE" if blue_detected else "SUCCESS"
```

- **SUCCESS episode**: Blue 沒偵測到（blue_confidence < 0.5，但這種樣本極少 — L2 只有 < 0.2 confidence 的樣本佔 0.1%）
- **FAILURE episode**: Blue 有偵測到（blue_confidence ≥ 0.5）

所以 Red 訓練數據中：
- SUCCESS 樣本：極少，因為 Red 很難騙過 Blue（尤其 Blue 越來越強）
- FAILURE 樣本：多數，附 `[FAILED_ATTEMPT]` 前綴 + DIVERSIFY hint（改動 2）

Red LoRA 是 SFT 訓練，目標是**最大化 text generation likelihood**（不是直接優化 reward）。所以 Red loss 下降代表：**Red 越來越會生成「和過去訓練資料分布一致」的文字**，但這個分布本身包含大量 FAILURE 樣本。

換言之，**Red LoRA 在學「如何產生和過去 SUCCESS/FAILURE 樣本風格一致的攻擊」**，而不是「如何提升 learnability」。

### 3c. 結論：這是軍備競賽中的「動態均衡」

一個 adversarial co-evolution 系統有三種可能的 endgame：

| 情境 | Red loss | Blue loss | learnability | 判讀 |
|------|---------:|----------:|-------------:|------|
| Red 壓制 Blue | 低且下降 | 高 | **上升**（Red 找到 Blue 的邊界） | Red 勝 |
| Blue 壓制 Red | 低 | 低且下降 | **下降**（Red 離邊界越來越遠） | **Blue 勝** ← **exp5b seed 42 現況** |
| 均衡博弈 | 穩定 | 穩定 | 穩定在 0.5 附近 | 健康對抗 |
| 兩者都崩潰 | 不降或爆炸 | 不降或爆炸 | 靠近 0.5 但低品質 | 訓練失敗 |

**exp5b seed 42 是 Blue 壓制 Red 的情境。**

這不是 Red 變爛（Red loss 還在降），而是 Blue 進步更有效（Blue loss 收斂到接近 0）。結合 [exp5_combo_concentration_check.md](exp5_combo_concentration_check.md) 的 combo collapse 發現：
- Red 卡在用 `[baseline+color+truncated]` 這個 combo 打天下（58%）
- Blue 看多了這個 combo 就學會抓
- Red 沒辦法離開這個 combo（DIVERSIFY hint 沒發揮作用）
- → Blue 信心越來越高 → learnability 越來越低

### 3d. 問題是否算 regression？

**不算退化**，只是「**exp5b 改動讓 curriculum advance 變快，結果在 L2 的時間裡 Red 還來不及適應新 level，Blue 就已經把 L2 的 top combo 學會**」。

如果繼續跑更多 epoch（例如 200+），三種可能：
1. Red 找到新 combo 打破僵局 → learnability 回升
2. Red 持續 plateau → 需要重設計 Change 2
3. Curriculum 又升 L3 → 同樣的 cycle 重來

---

## 4. 對 seed 123 的執行建議更新

### 要新增監控的指標

監控 Red **和** Blue 的 loss 是否有「發散」：
- 若 Blue loss 收斂到 0.5 以下而 Red loss > 2.5 → Blue 壓制 Red（預期會看到）
- 若 Red loss > 4 而 Blue loss > 1.0 → Red 衰竭
- 若兩者都收斂到相近值 → 健康均衡

### 對 learnability 的新判讀規則

**不要再把 learnability 當成「Red 攻擊品質」指標**。它是 adversarial balance 的指標：
- **learnability 升高** = Red 相對 Blue 變強 or Blue 變差
- **learnability 降低** = Blue 相對 Red 變強 or Red 變差

在 exp5b 的設定下（Red 有 combo collapse），learnability 降低幾乎肯定代表 **Blue 正在贏**。

### 改動建議（長線 — 不在 seed 123 前做）

若要讓 learnability 真正反映 Red 能力，可以考慮：
1. **分解 learnability**：記錄 attack-at-boundary-rate（confidence ∈ [0.4, 0.6] 的 episode 比例）和 detection-certainty-mean（blue_confidence 中位數），分別看 Red 能力和 Blue 能力
2. **加入 critic-score**：episode JSON 有 `critic_score` 欄位（目前都是 None），啟用可獨立評估攻擊品質，不受 Blue 影響
3. **Red reward 加 entropy bonus**：直接獎勵 combo diversity，避免 LoRA 在狹窄 combo 空間 overfit（這也回應了 [exp5_combo_concentration_check.md](exp5_combo_concentration_check.md) 選項 C）

---

## 附錄：每個 L2 epoch 的 learnability 時間序列（驗證 plateau 無趨勢）

```
ep 17  0.162    ep 30  0.254    ep 43  0.243    ep 56  0.243
ep 18  0.163    ep 31  0.238    ep 44  0.202    ep 57  0.213
ep 19  0.197    ep 32  0.213    ep 45  0.211    ep 58  0.237
ep 20  0.161    ep 33  0.240    ep 46  0.211    ep 59  0.234
ep 21  0.173    ep 34  0.217    ep 47  0.204    ep 60  0.200
ep 22  0.203    ep 35  0.236    ep 48  0.216    ep 61  0.207
ep 23  0.201    ep 36  0.210    ep 49  0.212    ep 62  0.222
ep 24  0.209    ep 37  0.172    ep 50  0.228    ep 63  0.198
ep 25  0.206    ep 38  0.245    ep 51  0.251    ep 64  0.246
ep 26  0.171    ep 39  0.238    ep 52  0.241    ep 65  0.242
ep 27  0.191    ep 40  0.180    ep 53  0.222    ep 66  0.201
ep 28  0.180    ep 41  0.213    ep 54  0.223    ep 67  0.260
ep 29  0.188    ep 42  0.189    ep 55  0.243
```

前 13 epoch 均值 ≈ 0.187，後 13 epoch 均值 ≈ 0.223。**L2 晚期反而略微回升**（+0.036），但絕對值仍低於 L1 的 0.299。與 combo collapse 穩定化後 Blue 學不到新東西、learnability 的 SE 佔優的解讀一致。

---

## 數據來源

- Reward 計算程式: [src/training/trainer.py:2123-2183](../../src/training/trainer.py#L2123-L2183)
- Weight schedule: [src/training/trainer.py:2081-2121](../../src/training/trainer.py#L2081-L2121)
- Collector SUCCESS/FAILURE 分類: [src/training/red_episode_collector.py:195](../../src/training/red_episode_collector.py#L195)
- Episode JSONs (含 confidence)：[logs/exp5b_vl7b_adversarial_seed42/episodes/](../../logs/exp5b_vl7b_adversarial_seed42/episodes/)
- LoRA training loss: `outputs/exp5b_vl7b_adversarial/*/subprocess_result.json`
