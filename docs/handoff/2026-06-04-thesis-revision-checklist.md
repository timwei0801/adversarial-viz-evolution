# 論文待修改清單（文字內容層面）

**產出日期：** 2026-06-04
**審查範圍：** `論文書面.pdf`（目前寫到第三章 3.4 結束，第 1–51 頁）
**比對依據：** `docs/analysis/` 全 51 份實驗記錄（2026-04-30 ~ 2026-06-03）
**使用者決定（2026-06-04）：**
- 主結論 → 改成「**架構修正後突破**」正面結論
- 技術貢獻 → 改以 **classifier head** 為主要技術貢獻

> 本清單只談**文字內容**，不管格式/排版。每一項都標注：論文出處頁碼 → 問題 → 建議改法 → 依據的實驗檔案。
> 嚴重度：🔴 必改（內容矛盾/查無佐證）｜🟡 建議改（措辭過時或會被口委挑戰）｜🟢 新增（新發現/新文獻還沒寫）

---

## 🔴 A. 主結論已過時（摘要 + 1.4.4）——最優先

### A-1. 中英文摘要主結論（p.VI 中文、p.VII 英文）

**現在寫的：**
> 「Red Agent 在不同獎勵配置與懲罰函數下，皆收斂至相同的三元誤導組合，構成吸引子（Attractor），顯示 SFT 為基礎的對抗共演化存在固有的**模態坍縮**特性，為本研究的主要實證貢獻。」
> （英文："...the Red Agent converges to the same three-component misleader combination, evidencing an inherent modal-collapse property of SFT-based adversarial co-evolution."）

**問題：** 這是 5/19 前「寫成 negative result」的舊框架。5/28 之後的 v25cls 已推翻悲觀結論。

**建議改法（依使用者決定 → 正面結論）：**
新主結論應包含兩層：
1. **診斷**：generative-JSON 解碼頭是雙峰/模態坍縮的瓶頸（26 個 v17–v24m adapter 的 binary BalAcc 全卡在 0.50–0.57），這是 *pipeline* 限制不是 *model* 限制。
2. **突破**：把 generative head 換成「凍結 vision encoder + 28-way sigmoid classifier head」後，**結構性地破解雙峰**，model-only BalAcc 0.5731 → **0.7037**，與 11-rule linter 融合後 → **0.8255**（vision-LoRA 版 fused → 0.8328）。
3. attractor（三元組合）降級為「過程中的一項結構性發現」，不再是唯一主結論。

**依據：**
- [2026-05-28-v25cls-breakthrough.md](../analysis/2026-05-28-v25cls-breakthrough.md)（headline：model-only 0.5731→0.7037、fused 0.8255、雙峰結構性解決）
- [2026-05-29-option-a-step3-result.md](../analysis/2026-05-29-option-a-step3-result.md)（vision-LoRA fused 0.8328）

---

### A-2. 1.4.4 實證貢獻（p.8）

**現在寫的：** 強調 5-Seed、Shapiro-Wilk、外部基準遷移、泛化差距，定位偏「方法論嚴謹的負面結果報告」。

**問題：** 沒有寫進 v25cls 的正面突破數字；且「泛化差距」這個 framing 本身假設了結果是負的。

**建議改法：**
- 把實證貢獻的核心改成「**架構選擇對偵測能力的因果證據**」：同一組 VL-7B 視覺表徵，generative head 卡 0.57、classifier head 達 0.70，證明瓶頸在解碼介面而非模型容量。
- 保留嚴謹的統計方法論描述（多 seed、檢定）當作支撐，但不要當主軸。
- 外部基準（MisViz/ChartQA）的遷移結果要誠實標注「synth 上突破、real 仍 open」（見 D-3）。

**依據：** 同 A-1。

---

## 🔴 B. 查無佐證 / 數字不符的具體陳述

### B-1. 摘要「七次跨配置實驗」（p.VI 中文、p.VII 英文 "seven cross-configuration runs"）

**問題：** 實驗記錄找不到「恰好七次」的精確依據。記錄裡反覆出現的是「**9–10 次跑、6 種干預維度、7 個介入層級**」三種不同的計數方式。「七次配置」太模糊，口委可能追問是哪七次。

**建議改法（擇一，用記錄裡查得到的）：**
- 「跨 **9–10 次實驗跑、涵蓋 6 個干預維度**」，或
- 「**7 種獨立的 attractor 緩解策略**（跨 4 類機制）」（intervention strategies，不是 configurations）

**依據：**
- [2026-05-09-phase1-attractor-experiments-summary.md](../analysis/2026-05-09-phase1-attractor-experiments-summary.md) §3（7 個介入層級 + baseline）
- [2026-05-03-phase1-final-diagnosis-and-paper-narrative.md](../analysis/2026-05-03-phase1-final-diagnosis-and-paper-narrative.md)（9–10 次跑、6 種干預）
- [2026-05-02-phase1-optimization-options.md](../analysis/2026-05-02-phase1-optimization-options.md)（6 干預維度表）

---

### B-2. 2.2.4「早期實驗」段落數字（p.21）

**現在寫的：**
> 「Blue Agent 的偵測準確率快速收斂至 0.72-0.85，而 Red Agent 的勝率降至接近零，Curriculum 因固定門檻（0.90）無法晉級，訓練在第 28 個 Epoch 因缺乏進展而提前停止。」

**逐項查核結果：**

| 陳述 | 查核 | 正確數字 |
|---|---|---|
| Blue 偵測率 0.72–0.85 | ⚠️ 方向對、不精確。且應稱「confidence 置信度」非「偵測率」 | exp5b：L1 conf 0.847–0.855、L2 conf 0.893–0.905 |
| Red win rate 趨近零 | ✅ 對 | L1 ~7.9–8.5%、L2 ~1.4–1.6% |
| **Curriculum 固定門檻 0.90** | ❌ **查無佐證** | exp5b 實際升級門檻是 **0.10**（降過的下限），不是 0.90 |
| **第 28 Epoch 提前停止** | ❌ **查無佐證** | exp5b seed42 跑了 68 epoch、seed123 67 epoch、exp5 seed42 79 epoch；都不是 28 |

**建議改法：** 這段是很好的 motivation，但**數字必須換成查得到的**。改寫成：
> 「早期 SFT 實驗中，Blue 置信度在 L1 階段即收斂至 ~0.85、L2 達 ~0.90，Red 攻擊成功率降至 1–2%，curriculum 即使把晉級門檻降到 0.10 仍長期卡在低階。」
> （0.90 門檻、第 28 epoch 兩個數字要嘛找到原始出處，要嘛刪掉。）

**⚠️ 行動：** 請確認「0.90 門檻 / 第 28 epoch」是否出自某個我沒讀到的早期實驗或口頭討論。memory `project_curriculum_tuning` 也提到門檻調整，需對齊最終版本。

**依據：**
- [exp5b_dual_seed_report.md](../analysis/exp5b_dual_seed_report.md)（conf、win rate、epoch 數、門檻 0.10）
- [exp5b_seed42_analysis.md](../analysis/exp5b_seed42_analysis.md)

---

### B-3. attractor 三元組合的具體身份（摘要 + 未來第五章會用到）

**確認可寫：** attractor = **`baseline_manipulation + color_manipulation + truncated_axis`**（三元）。
- exp5b seed42 L2 占比 58.0%、seed123 L2 占比 50.7%（同一組合，跨 seed 穩健）。
- ⚠️ 注意：加 action vocabulary 後（exp10/v10），二元版 `color+truncated` 變 top-1（43.5%），三元版跌到 4.0%。論文若要寫「attractor 身份不變」要小心限定在哪些實驗。

**依據：**
- [exp5_combo_concentration_check.md](../analysis/exp5_combo_concentration_check.md)
- [exp5b_dual_seed_report.md](../analysis/exp5b_dual_seed_report.md)
- [2026-05-13-exp10-combo-dump.md](../analysis/2026-05-13-exp10-combo-dump.md)（二元/三元翻轉）

---

## 🔴 C. 第二章 capacity ceiling 描述需更新

### C-1. 2.3.3「首次 Vision Encoder LoRA」+ 1.4.3 技術貢獻第 3 點（p.24, p.8）

**現在寫的：** 兩處都宣稱「據作者所知，這是首次在視覺化偵測任務中採用 Vision Encoder LoRA 聯合微調」，並把 vision-LoRA 列為核心技術貢獻。

**問題（依使用者決定 → 改以 classifier head 為主）：**
- 真正讓 model-only 突破 0.70 的是 **classifier head（凍結 encoder + sigmoid head, 3.7M 參數）**，不是 vision-LoRA。
- vision-LoRA 在 **online** 還會 over-flagger drift（FPR 0.52→0.73），無法 sustain 0.80。
- offline vision-LoRA 確實有再 +少量（fused 0.8255→0.8328），但屬於錦上添花，不是主突破。

**建議改法：**
- 技術貢獻第 3 點主角改成 **classifier head**：「以凍結 vision encoder + 28-way sigmoid 分類頭取代 generative-JSON 解碼，結構性破解雙峰坍縮（model-only BalAcc 0.57→0.70）」。
- vision-LoRA 降為「進一步的離線增益（fused 0.8328），但 online 微調受 over-flagger drift 限制」。
- 「據作者所知首次」這種 strong novelty claim：要嘛刪、要嘛弱化成「本研究在視覺化誤導偵測中採用了 X」。

**依據：**
- [2026-05-28-v25cls-breakthrough.md](../analysis/2026-05-28-v25cls-breakthrough.md)（classifier head 是突破來源）
- [2026-05-29-option-a-step3-result.md](../analysis/2026-05-29-option-a-step3-result.md)（vision-LoRA offline +增益）
- [2026-06-03-exp1-warmstart-holdregress-result.md](../analysis/2026-06-03-exp1-warmstart-holdregress-result.md)（online drift）

---

### C-2. vLLM 旗標描述 vs 實際 pipeline（p.24, p.33）

**現在寫的：** 「vLLM v0.14.0（2026年1月，PR #26674）首次引入 Tower/Connector LoRA」「`--enable-tower-connector-lora` 旗標」當作基礎設施。

**問題：** 突破階段的實作明確寫 **「vLLM is not needed（Red rollout = HF generate；Blue = HTTP head server）」**。classifier head 走的是 cached-feature + head server，不是 vLLM tower-LoRA 推論。論文描述的推論架構跟最終實際跑的可能對不上。

**⚠️ 行動：** 確認論文要描述「設計階段曾規劃的架構」還是「最終實際跑的架構」。若是後者，p.24/p.33 的 vLLM tower-LoRA 段落要改成 head-server 架構。

**依據：**
- [2026-06-02-red-combo-stepD-pilot-result.md](../analysis/2026-06-02-red-combo-stepD-pilot-result.md)（"vLLM is not needed"；Blue = HTTP head server）

---

## 🟡 D. 措辭過時 / 會被口委挑戰

### D-1. 1.2.2 研究假設 a（p.5）——外部 F1 顯著高於監督基線

**問題：** 假設 a 宣稱「在 MisViz / Misleading ChartQA 上 F1 顯著高於監督基線」。但 v25cls 在 **real** Misviz 上還沒測，預期 synth→real 約掉 25pp（real BalAcc 可能 ~0.50）。

**建議：** 第五章報告時要區分 synth（已突破 0.70/0.82）vs real（仍 open），假設 a 在 real 上可能無法成立，要誠實處理。

**依據：** [2026-05-28-v25cls-breakthrough.md](../analysis/2026-05-28-v25cls-breakthrough.md) open question #5（Misviz-real generalization 未測）

---

### D-2. 「玻璃天花板 BalAcc 0.46–0.48」舊說法（若有殘留在草稿）

**問題：** memory 與早期 venue 調研把結果描述成「外部 real 偵測 BalAcc 0.46–0.48 撞玻璃天花板、FPR 0.60–0.87」。這個說法後來被**兩次推翻**：
1. v22 階段：發現是 **固定閾值 0.5 的校準 artifact**，閾值掃描後 11/12 adapter 有正 Youden J。
2. v25cls：classifier head 直接把 model-only 拉到 0.70。

**建議：** 論文任何地方都**不要**寫「VL-7B 撞 0.46/0.78 capacity ceiling」。正確說法見 [exp1 結果](../analysis/2026-06-03-exp1-warmstart-holdregress-result.md) §8 的「兩問題拆分」：
- 「0.78 是 capacity 牆？」→ **已證偽**（warm-start 達 0.80）
- 「0.80 本身是 VL-7B+LoRA capacity？」→ **仍開放**（offline 只用了 12% 訓練資料、曲線還在升，需 EXP-3）

**依據：**
- [2026-05-21-v22c-FINAL-synthesis.md](../analysis/2026-05-21-v22c-FINAL-synthesis.md)（校準 artifact 推翻）
- [2026-06-03-stepE2-ceiling-real-or-data.md](../analysis/2026-06-03-stepE2-ceiling-real-or-data.md) §8（capacity 仍 uncertain）
- [2026-06-03-exp1-warmstart-holdregress-result.md](../analysis/2026-06-03-exp1-warmstart-holdregress-result.md)（capacity 證偽）

---

### D-3. venue 定位（非論文文字，但影響 framing）

**提醒：** [2026-05-22-paper-venues.md](../research/2026-05-22-paper-venues.md) 把論文定位成「負面結果為主」，並推薦 "Insights from Negative Results @ EMNLP"。這是 5/28 突破**之前**的定位。主結論轉正面後，venue 策略可能要重評（正面結果可投的場域更廣）。

---

## 🟢 E. 新發現 / 新文獻還沒寫進去

### E-1. 第四、五、六章尚未動筆（最大缺口）

目前論文只到第三章 3.4。以下累積的結果都還沒進論文，建議規劃章節時納入：

| 結果 | 一句話 | 檔案 |
|---|---|---|
| v25cls 突破 | model-only 0.57→0.70、fused 0.8255、雙峰結構性解 | [v25cls-breakthrough](../analysis/2026-05-28-v25cls-breakthrough.md) |
| 0.81 ceiling 拆解 | binary 0.5731 → +calib → +11-rule linter = 0.8120；linter 貢獻 ~90% lift 且恆定 | [final-synthesis-0.81-ceiling](../analysis/2026-05-28-final-synthesis-0.81-ceiling.md) |
| Option A Step3 | offline vision-LoRA STRONG PASS：0.7223 / AUC 0.8007 / fused 0.8328 | [option-a-step3-result](../analysis/2026-05-29-option-a-step3-result.md) |
| Option B online | online Blue 無法超越凍結天花板，best-Youden TIES @ 0.7211 | [option-b-online-step1b-confirm](../analysis/2026-05-31-option-b-online-step1b-confirm.md) |
| EXP-1 warm-start | capacity ceiling 證偽：warm-start 達並 hold 0.80 ~5 epoch；late drift 是 dynamics 非 capacity | [exp1-warmstart](../analysis/2026-06-03-exp1-warmstart-holdregress-result.md) |
| Red combo 3-seed | combo-Red 不 mode-collapse（top1≤0.62），多 type，跨 seed 42/123/456 穩健 | [red-combo-stepD-pilot](../analysis/2026-06-02-red-combo-stepD-pilot-result.md) |
| Red transfer | combo-Red 學到的 `aspect_ratio_distortion` 對**獨立** critic 也最難偵測（真難攻擊，非 exploit） | [red-combo-task2-transfer](../analysis/2026-06-02-red-combo-task2-transfer-detectability.md) |
| per-chart calibration | per-chart-type 校準 GATE FAIL：pie 飽和是 frozen-critic 表徵限制，非閾值問題 | [per-chart-type-calibration-scout](../analysis/2026-06-03-per-chart-type-calibration-scout.md) |

### E-2. Red combo transfer 正面回應子問題 1（攻擊自動升級）

[transfer-detectability](../analysis/2026-06-02-red-combo-task2-transfer-detectability.md) 證明 combo-Red 學到的最強攻擊 `aspect_ratio_distortion`（Red #1，125 次）對 base head 與獨立 vlora critic **都最難偵測**（0.358 / 0.250），且 Red 主動放棄唯一可靠被抓的 `inverted_axis`。這正面回答論文 1.2 子問題 1「Red 能否自動升級攻擊複雜度」。
- 誠實 caveat：label-aware reward 是 `1 − head_score(TRUE type)`，獎勵「叫不出名字」非「沒被 flag」，導致 `framing_bias` 被過度獎勵（reward artifact）。若第五章寫，要附這個 caveat。

### E-3. 新增參考文獻

git status 顯示新增了 `docs/research/2026-05-22-paper-venues.md` 等。目前論文參考文獻停在 39 筆、第二章引用的還是舊集合。需確認新文獻是否要進文獻探討（特別是若主結論轉正面，可能要補 classifier-head / RM-variance 相關文獻，如 v25cls 提到的 Pan et al. 2410.06554「reward variance matters more than accuracy」）。

---

## 摘要：優先順序

1. **🔴 先拍板主結論文字（A-1, A-2）** — 牽動全文，已決定走正面但實際句子要寫出來。
2. **🔴 修掉查無佐證的數字（B-1 七次、B-2 0.90門檻/28epoch）** — 口委最容易抓，且現在就能改。
3. **🔴 技術貢獻改以 classifier head 為主（C-1）+ 確認 vLLM 架構描述（C-2）**。
4. **🟡 假設 a 的 synth/real 誠實處理（D-1）、清掉舊 capacity ceiling 說法（D-2）**。
5. **🟢 規劃四五六章、補新文獻（E）** — 最大工作量，但與既有文字不衝突。

> **兩個需要你回頭查證的待辦：**
> - B-2：「curriculum 固定門檻 0.90」與「第 28 epoch 提前停止」的原始出處（實驗記錄查無）。
> - C-2：論文要描述「設計規劃的 vLLM tower-LoRA 架構」還是「最終實際的 head-server 架構」。
