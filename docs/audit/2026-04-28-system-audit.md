# 系統深度審查報告
**Audit date**: 2026-04-28
**Audit branch**: feature/vl7b-adversarial @ 8d76cce
**Triggered by**: 7 個實驗 run 都收斂到同一個 attractor，使用者要求全面 code audit 找系統性問題

## TL;DR — 最重要的 6 個發現

審查結果**翻轉了我們對 attractor 現象的理解**。先列關鍵點，再給優先順序：

### 🔴 attractor 不是 reward 造成的（最關鍵發現）

Agent D 精確計算：在同樣 Blue confidence 下，attractor 的總 reward 是 **0.72**，cherry+color 是 **0.796**。**Reward 結構偏好 cherry+color 而非 attractor**——所以 exp5d/exp5e 調整 reward magnitude/shape 從一開始就解不了問題。

attractor 形成是更上游的問題：**策略空間拓撲（manipulator 缺實裝）+ 偵測器簽名衝突**。

### 🔴 17/28 Manipulator 沒實裝 + Novelty 簽名衝突

- 11 個 MisleaderType 在 enum 定義但**沒有對應的 Manipulator 實作**（CHERRY_PICKING、BASELINE_MANIPULATION、OUTLIER_HIDING 等）
- **BASELINE_MANIPULATION 和 TRUNCATED_AXIS 在 freeform 模式下操作同一個 chart_config 欄位**（`y_axis.min_value`），但 NoveltyClassifier 把它們算成 2 個不同類型
- **這直接解釋了「baseline+color+truncated」這個 attractor**：實際上只是 `y_axis.min_value` + `color` 兩個動作，被 classifier 拆成 3 個 label

### 🔴 Severity mapping 在 multi-seed 沒重置

`set_severity_mapping()` 在 main() 一次性呼叫，3 個 seed 共用全域狀態。連續執行不同 exp 時會污染。

### 🔴 VLLMClient adapter 累積不清除

每次 LoRA 訓練註冊新版本（v1, v2, ..., v9）但舊版本不刪除，造成 vLLM 啟動慢、可能 OOM。

### 🟡 Blue threshold (0.5) ↔ Red learnability peak (0.5) 死區耦合

Blue 偵測閾值在 0.5，Red 的 learnability reward 也在 confidence=0.5 時最大。系統會自動平衡到「Blue 信心 ≈ 0.5」的死區，**Blue 永遠卡 75-85%、Red 永遠卡 5-15%**——不是 Blue 設計多好，是參數巧合鎖死。

### 🟡 Curriculum lower_level_ratio=0.3 讓低 level 永遠主導

即使在 L5，仍有 ~30% 訓練是 L1/L2 的類型（truncated_axis、color），所以 Red 在所有 level 都看到同一群「容易」類型。

---

## 完整發現清單

### 🔴 BUG 等級（直接影響訓練正確性）

#### B1. 17/28 Manipulator 缺實裝
**檔案**：[src/agents/red_agent/manipulators/registry.py:147-172](src/agents/red_agent/manipulators/registry.py#L147-L172)

11 個誤導類型在 enum 定義但沒實作：
- **Data Manipulation（5 個）**：CHERRY_PICKING、BINNING、AGGREGATION、OUTLIER_HIDING、**BASELINE_MANIPULATION**
- **Cognitive（3 個）**：CORRELATION_CAUSATION、CONTEXT_OMISSION、COMPARISON_DISTORTION
- **Statistical（3 個）**：CONCEALED_UNCERTAINTY、MISSING_NORMALIZATION、CUMULATIVE_MISUSE

**影響**：Red 的可達策略空間實際只有 17 種（不是 28 種）。其中 BASELINE_MANIPULATION 沒實作但**還在 NoveltyClassifier 的簽名表裡**——造成 B2。

---

#### B2. NoveltyClassifier 簽名衝突
**檔案**：[src/agents/red_agent/novelty_classifier.py:63-66](src/agents/red_agent/novelty_classifier.py#L63-L66)

```python
"y_axis.min_value": [
    MisleaderType.TRUNCATED_AXIS,
    MisleaderType.BASELINE_MANIPULATION,  # ← 沒對應的 Manipulator！
],
```

**影響**：Red 改 `y_axis.min_value` 一個欄位 → classifier 算成「TRUNCATED_AXIS + BASELINE_MANIPULATION」兩個類型 → 統計上看起來是 2 件套組合 → 加上 color 變成「3 件套 attractor」。

**實際的 attractor 是 2 個動作（改 y 軸最小值 + 改顏色），不是 3 個。**

這是 7 runs 收斂到 baseline+color+truncated 的**最直接機械解釋**。

---

#### B3. Reward 結構不偏好 attractor（推翻假說）
**檔案**：[src/training/trainer.py:2174-2280](src/training/trainer.py#L2174-L2280)

精確計算 Phase B（epoch 30, blue_confidence=0.55）：

| Combo | validity | learnability | severity | diversity | combo_penalty | **total** |
|---|---|---|---|---|---|---|
| Attractor（飽和 40/50）| 0.10 | 0.45 | 0.15 | 0 | 0.02 | **0.72** |
| Cherry+Color（新鮮 2/50）| 0.10 | 0.45 | 0.15 | 0 | 0.096 | **0.796** |

**Reward 偏好 cherry+color，但 Red 還是選 attractor。**

代表 attractor 是**策略空間中的吸引子**，不是 reward 把 Red 推過去——是某些更深層的因素（manipulator 缺實裝、UCB1 鎖定、SFT 訓練資料偏向）讓 Red 一旦走到 attractor 就出不來。

---

#### B4. Severity mapping 全域狀態未重置
**檔案**：[experiments/exp5_vl7b_adversarial.py:511-513](experiments/exp5_vl7b_adversarial.py#L511-L513), [src/training/severity_config.py:48](src/training/severity_config.py#L48)

`set_severity_mapping()` 在 main() 一次性呼叫，3 個 seed 共用同一全域 `_current_mapping`。

**影響**：
- 連續跑 exp5c → exp5b 會讓 exp5b 繼承 exp5c 的 MODERATE=0.45（污染）
- 同進程內多次跑會累積污染
- 目前 server 跑單一 exp 的單一 seed 沒踩到，但**論文 reproducibility 風險**

---

#### B5. VLLMClient `_adapters` 累積
**檔案**：[src/llm/vllm_client.py:76-91](src/llm/vllm_client.py#L76-L91)

每次 `register_adapter()` 只新增不清除，7 runs × 9 adapters = 63 個累積。

**影響**：
- vLLM 重啟越來越慢
- 可能就是「偶爾 retry warnings」的根源
- 長期會 OOM

---

#### B6. UCB1 首次成功鎖定
**檔案**：[src/agents/red_agent/bandit_selector.py:361-408](src/agents/red_agent/bandit_selector.py#L361-L408)

untried 策略的 UCB 是 `inf`，被優先選。如果某個策略**首次嘗試運氣好成功**，後續 UCB 會持續高估這個策略（`mean_reward=1.0` 加上探索項）。

**影響**：早期 lucky success 會被鎖定。如果 baseline+color 在前 10 epoch 運氣好，後面就甩不掉。

---

#### B7. Combo 選擇被限制在「同一 primary」
**檔案**：[src/agents/red_agent/bandit_selector.py:309-360](src/agents/red_agent/bandit_selector.py#L309-L360)

第一層 UCB 選 primary，第二層 UCB 在「`primary in key`」的 combo_stats 內找 partner。

**影響**：cherry+color 雖然成功率 33.3%，但如果 cherry 沒被選為 primary，永遠不會試這個組合。Combo 空間被分割成 N 個獨立子圖。

---

#### B8. Negative sample 污染 Red reward 平均
**檔案**：[src/training/trainer.py:1046-1089, 1502-1511](src/training/trainer.py#L1502-L1511)

20% 是 negative sample（clean chart）→ 不算 freeform reward → 但仍計入 total_episodes。最後 `red_reward_avg = sum / count` 的 count 只有 ~64（不是 100）。

**影響**：報告的 `red_reward_avg` 是「條件平均（given attack）」不是「無條件平均」。當攻擊成功率波動時，相同品質的攻擊會被報告成不同 reward。

---

### 🟡 設計疑慮（不算 bug 但解釋了實驗現象）

#### D1. Blue threshold ↔ Red learnability 死區耦合
**檔案**：[src/agents/blue_agent/agent.py:116](src/agents/blue_agent/agent.py#L116), [src/training/trainer.py:2204](src/training/trainer.py#L2204)

- Blue 偵測閾值 = 0.5
- Red learnability reward = `1 - |confidence - 0.5| × 2`，peak at 0.5

**結果**：Red 學到「保持 confidence ≈ 0.5」最賺，但 0.5 正好是 Blue 的決策邊界。系統自動平衡到死區。

**這解釋了 7 runs 都是 Blue acc 75-85%、Red WR 5-15% 的固定範圍**——不是某種神奇的對抗均衡，是參數巧合。

---

#### D2. Three-modal fusion 對 attractor 不對稱
**檔案**：[src/agents/blue_agent/fusion.py](src/agents/blue_agent/fusion.py), [src/agents/blue_agent/agent.py:2136-2292](src/agents/blue_agent/agent.py#L2136-L2292)

對 attractor combo（baseline+color+truncated 都是 config 改動）：
- **Vision (0.35 weight)**：黑盒 LLM，無法區分「合理 baseline」vs「誤導 baseline」
- **Config (0.35 weight)**：rule-based，rule 「`y_axis.min_value != 0` → confidence=0.9」對 attractor 完美觸發
- **Data (0.30 weight)**：對純 config 攻擊**貢獻為 0**

**實際上 Blue 對 attractor 的偵測幾乎完全靠 Config analyzer。**「三模態融合」在 attractor 案例其實是「兩模態」。

---

#### D3. Curriculum lower_level_ratio 讓低 level 主導
**檔案**：[src/training/curriculum.py:126-127, 523-562](src/training/curriculum.py#L523-L562)

L5 階段的採樣權重：
- L5 類型：1.0（7 個類型）
- L4 類型：0.1（6 個）
- L3-L1：0.1（每 6 個）

正規化後：每個 L5 類型 ~10.6%，**所有低 level 類型加起來 ~30%**。

**影響**：truncated_axis（L1）和 color（L2）即使到 L5 還是被頻繁採樣到，所以 attractor 在所有 level 都能形成。

---

#### D4. Curriculum severity 與類型 min/max 不協調
**檔案**：[src/training/curriculum.py:238-255](src/training/curriculum.py#L238-L255), [src/data/misleader_types.py:121-526](src/data/misleader_types.py#L121-L526)

類型自帶 `min_severity` / `max_severity`，但 Red Agent **從未呼叫** `clamp_severity()`。28 種類型的 severity 限制形同虛設。

具體不協調案例：
- INVERTED_AXIS：min=0.5，但 L2 target=0.45 → 達不到 min
- NON_LINEAR_SCALE：max=0.7，但 L5 target=0.9 → 超過 max
- MISSING_AXIS_LABELS：max=0.5，但 L5 target=0.9 → 大幅超過

---

#### D5. Curriculum advance/regress 不對稱
**檔案**：[src/training/curriculum.py](src/training/curriculum.py)

- 升級：要 90% 連續 5 個 epoch（advance_patience=5）
- 降級：< 50% 就觸發

**影響**：升級非常難，降級很容易。exp5 三個 seed 都卡 L1 是這個原因之一。

---

#### D6. Learnability 反向激勵
**檔案**：[src/training/trainer.py:2293-2297](src/training/trainer.py#L2293-L2297)

| Blue Confidence | Learnability | Phase B 貢獻 |
|---|---|---|
| 0.4（差點偵測）| 0.8 | 0.4 |
| **0.5（決策邊界）**| **1.0** | **0.5** |
| 0.7（高信心）| 0.6 | 0.3 |
| 0.85（很確定）| 0.3 | 0.15 |

**Blue 越強，Red 的 learnability reward 越低。** Phase B 給 learnability 0.5 weight（最大），所以 Red 被推向「剛好被偵測」的攻擊，而不是真正強的攻擊。

---

#### D7. Phase 邊界過急
**檔案**：[src/training/trainer.py:2215-2228](src/training/trainer.py#L2215-L2228)

epoch 9 → 10：validity 0.4 → 0.1（驟降 75%），learnability 0.3 → 0.5（突跳）。

**影響**：10 個 epoch 太短，Red 還沒學會穩定產生可 render 的圖表，就被推去追 learnability。

---

#### D8. Combo penalty 借權重順序錯
**檔案**：[src/training/trainer.py:2237-2255](src/training/trainer.py#L2237-L2255)

當前：先從 diversity 借 → 不夠才從 learnability 借。

**問題**：attractor 本來就 non-novel（diversity=0），從 diversity 借不痛不癢；應該先從 learnability 借，因為 learnability 是 Phase B 主導維度。

---

#### D9. NoveltyClassifier 偵測不到 attractor 重複
**檔案**：[src/agents/red_agent/novelty_classifier.py:46-48](src/agents/red_agent/novelty_classifier.py#L46-L48)

`novelty_score > 0.5` 才算 novel。但 attractor 是「已知類型反覆使用」，從 novelty 角度永遠不算 novel——但這正是問題本身。NoveltyClassifier 本來是要鼓勵嘗試新類型，但對「已知但被過度利用」的情況沒任何機制。

---

#### D10. Vision Analyzer context-blind
**檔案**：[src/agents/blue_agent/vision_analyzer.py:92-169](src/agents/blue_agent/vision_analyzer.py#L92-L169)

Vision prompt 寫死「For bar charts and area charts, a non-zero baseline is typically misleading」，沒有 context disclaimer。

**影響**：合理用例（溫度圖、anomaly detection）也會被誤判，Blue 過度偵測 baseline 攻擊。

---

#### D11. LoRA subprocess 環境變數污染
**檔案**：[src/training/lora_finetuner.py:412-427](src/training/lora_finetuner.py#L412-L427)

子進程繼承所有 `VLLM_*` 環境變數但只覆寫 `CUDA_VISIBLE_DEVICES`。

**影響**：Unsloth 訓練可能讀到 `VLLM_GPU_MEMORY_UTILIZATION` 等變數造成意外行為。

---

#### D12. Severity 量化邏輯不一致
**檔案**：[src/data/dataset_generator.py:576-584](src/data/dataset_generator.py#L576-L584), [src/training/trainer.py:1133](src/training/trainer.py#L1133)

`dataset_generator._float_to_severity` 用 [0.33, 0.66] 邊界量化成 enum。
`trainer.py` 訓練時直接用 enum，**dataset 層的細粒度 severity 完全被丟棄**。

---

### 🟢 已知限制（不算問題但要記錄）

- **L1 ALLOWED_FIELDS 只 41 個欄位**：限制了 freeform 可達動作空間（已記錄為 Finding 18）
- **Combo Probability Schedule**（L1=0.1 → L5=0.5）：合理但無驗證
- **Pattern Library Jaccard threshold=0.7**：對「大部分相同+加一項」變體不友善

### 🔵 改進建議

- exp5/5b/5c yaml 補上 `red_combo_penalty_weight: 0.0` 顯式標記
- Wandb metric 名稱跨 exp 一致（exp5d 加的 metric 在 exp5b 沒有）
- Confidence 計算加跨模態一致性 score（不只是 max）
- vLLM client 的 log file rotation

---

## 修復優先順序

### P0 — 不修就無法解釋實驗結果

1. **B2 修 NoveltyClassifier 簽名衝突**（移除 BASELINE_MANIPULATION 從 `y_axis.min_value` 對應）
   - **修了之後**：attractor 從「3 件套」變回「2 件套」（color + 改 y 軸），論文敘事更精確
   - 工程：1 行改動

2. **B4 修 severity mapping reset**（在 multi-seed 迴圈內 reset）
   - **修了之後**：未來實驗 reproducibility 有保障
   - 工程：3-5 行

3. **B5 修 VLLMClient adapter 累積**（register 前清除舊版本）
   - **修了之後**：訓練後期 vLLM 啟動穩定
   - 工程：5 行

### P1 — 修了能改善實驗品質但不急

4. **B8 分離 conditional vs unconditional reward 平均**
5. **D6 修 learnability 反向激勵**（改成單調獎勵高 confidence misleading）
6. **D1 解開 threshold ↔ learnability peak 耦合**（Blue threshold 改 0.4 或 0.6）

### P2 — 設計層改進，留到下一篇論文

7. **B1 補實裝缺失的 Manipulator**（特別是 CHERRY_PICKING、BASELINE_MANIPULATION）
8. **B6/B7 改 UCB1 邏輯**（pseudocount + 全局 combo 搜尋）
9. **D3/D4 修 curriculum lower_level_ratio 和 severity 對齊**
10. **D2 修 fusion 給 vision/config/data 不同權重**

---

## 對論文敘事的影響

### 最重要的變化

**之前**：「我們嘗試 reward 設計（exp5c/d/e），attractor 都打不破，這是 SFT-based co-evolution 的結構性限制」

**現在精確版**：
> 「我們發現 attractor 是**多層系統設計缺陷的合力產物**：
> - **NoveltyClassifier 簽名衝突**讓 attractor 看起來是 3 件套（實際是 2 件套）
> - **Manipulator 缺實裝**讓 17/28 類型不可達，Red 被擠進狹窄子空間
> - **Reward 計算正確偏好 cherry+color**，但 Red 仍選 attractor —— 證明 attractor 不是 reward driven，而是 **UCB1 lock-in + SFT 訓練資料 bias** 的策略空間吸引子
> - **Blue threshold 與 Red learnability peak 在 0.5 重合**造成系統自動平衡到死區
>
> 三輪 reward 干預（exp5c/d/e）都失敗是合理的，因為它們只調整了**獎勵層**，但 attractor 的根源在**動作空間 + 偵測簽名**層。」

這是個更精確、更有學術深度、更可發表的敘事。

---

## 給研究者的後續行動建議

### 短期（本週）
- 修 P0 三個 bug（B2、B4、B5）
- 重新跑一個 seed 看 attractor 是否變成「2 件套」
- 把 audit 結果寫進論文 limitation / discussion

### 中期（5 月）
- 修 P1 三個（reward conditional / learnability / threshold）
- 確認對 attractor 現象的影響

### 長期（畢業後或下一篇論文）
- P2 全部，特別是補實裝 Manipulator
- 重新設計 curriculum 和 reward
