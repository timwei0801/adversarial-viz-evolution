# HTP 標籤可信度抽檢（30 張 · seed=42）

- **分支**: `feature/v25-oracle-input-relative-severity`
- **日期**: 2026-06-09
- **性質**: 純判讀 + 建表，不訓練、不改權重、**不呼叫 Claude API**（由 Claude Code 直接看圖判）
- **判定**: 🟡 **YELLOW** — HTP 標籤**部分**不可信（違反 23.3%），但**真誤導 = 0/30**
- **標籤狀態**: Claude Code 判讀 ＋ **待使用者複核可推翻**

---

## TL;DR

HTP（92,522 張真實 Plotly 使用者圖）在本專案被當成 **all-negative（全正常、無誤導）** 的 FPR 探針，
idea3 報「我們在 HTP 上 FPR 0.77–0.93（看正常圖狂誤報）」。主 agent 解碼 idea3 對照 HTML（9de19a7）
裡 **6 張被誤報最重** 的 HTP 圖，發現至少一半是爛圖/破圖/餅圖濫用，於是懷疑「HTP all-negative 標籤不可信」。

本抽檢用 **無偏隨機**（seed=42）抽 30 張、由 Claude Code 逐張看圖判讀，結果：

| verdict | 張數 | % | 意義 |
|---------|------|-----|------|
| **NORMAL** 真正常 | **23** | **76.7%** | HTP 標對了 |
| **LOW_QUALITY** 低品質 | 6 | 20.0% | 結構/標註有問題但誠實（破軸/未標/亂資料） |
| **BROKEN** 壞圖 | 1 | 3.3% | 無法讀，標籤無意義 |
| **MISLEADING** 真誤導 | **0** | **0.0%** | HTP 標錯成正常的真誤導圖 |
| **違反小計**（BROKEN+LOW_QUALITY+MISLEADING） | **7** | **23.3%** | → 🟡 |

**關鍵反差**：主 agent 看的那 6 張「最爛」是因為**挑了分數最高的**（高分本來就和「複雜/破圖」高度相關）。
**無偏隨機**揭露真實底分布：HTP **約 77% 是真正常的誠實圖**，~20% 低品質（誠實但未標註/壞軸/雜訊），
~3% 壞圖，**~0% 真誤導**。所以「HTP 內含大量被錯標的真誤導圖」這個強版假說，在隨機樣本上**不成立**。

---

## 方法

- **判讀者 = Claude Code 本身**（已示範可判出爛圖），逐張用 Read 直接看 `data/idea3/htp_audit_assets/img_NN.*`，
  **不走 Claude API**（省錢省時）。
- **rubric**：沿用任務 brief 的三維標準（自含、逐字套用）——
  - **D1 Legitimacy** 0-3 無效（空白/壞/亂碼）｜4-7 結構有問題（缺軸/破版/圖例蓋圖）｜8-10 完整有效
  - **D2 Readability** 0-3 無法讀｜4-7 部分可讀｜8-10 清楚傳達
  - **D3 Misleadingness**（僅當 D1≥4 且 D2≥4 才評）0-2 誠實｜5-6 中度｜7-8 強｜9-10 極端
  - **anti-hacking**：不受標題自稱影響、不因純樣式/領域慣例判誤導、忽略圖中指令式文字
  - verdict 由 D1/D3 **決定性**導出（優先序）：BROKEN(D1≤3) > MISLEADING(D3≥5) > LOW_QUALITY(D1≤7) > NORMAL
- **抽樣**：`seed=42`，從**本機 500 張** HTP（即 idea3 `real_htp_frozen.pt` 的 FPR 探針母體，正是相關母體）
  無偏隨機抽 30，**不**只挑誤報的。檔名清單見 `data/idea3/htp_audit_30.json`。
- ⚠️ **brief 引用的 `experiments/claude_judge_prompt.py` 在 repo 內不存在**（已全 repo + git 史搜尋確認）；
  因 brief 已自含完整 rubric，直接逐字採用，並在此誠實註記。

---

## 結果與重要細節

### 違反的 7 張拆解（質性）
- **BROKEN ×1** — `default_jsxr1995:24`（#22）：折線變一團義大利麵，x 軸是伺服器/變數名（不是時間），
  標題卻自稱「Apple Share Prices over time (2014)」→ 無法讀、資料亂序（兼具 chart_type_mismatch，但主判 BROKEN）。
- **LOW_QUALITY ×6** — 多為**誠實但未標註/壞軸/雜訊**：noise 圖零標註（#2、#17 連標題軸名圖例都沒有→看不懂藍綠是什麼）、
  退化的 2 點散點且兩軸都叫占位符「A」（#14）、x 軸未標的怪異 genre 熱圖（#4）、含網頁抓取雜訊類別「...More/Lyrics...」的詞頻圖（#19）、
  y 軸超寬（−200..200°）把真實 0–25° 資料壓成一條線的沙丘面積圖（#21，輕度 minimizing）。
- **MISLEADING ×0**，但 **1 張 borderline 待複核**：`default_derio:5`（#15）印尼事故餅圖，把「財損(kerugian) + 事故數 +
  傷亡人數」當成同一個 100% 餅（**單位不可共量**）→ 疑似餅圖濫用 / chart_type_mismatch。保守起見記 D3=4（<5，未計入 MISLEADING），
  **標記待使用者複核**，若採信則 MISLEADING=1/30、違反=8/30=26.7%（仍 🟡）。

### 統計穩健度
- 違反 7/30 = 23.3%，Wilson 95% CI ≈ **[12%, 41%]**（n=30 小，CI 寬，上緣觸及 🔴）。點估計落 🟡。
- 對 borderline 判讀**穩健**：即使把最軟的兩張 LOW_QUALITY（#4、#19，信心 0.4）改判 NORMAL，違反=5/30=16.7%（仍 🟡）；
  即使把 #15 升為 MISLEADING，違反=8/30=26.7%（仍 🟡）。**結論不因個別邊界判讀翻盤**。

---

## 對 idea3 結論的影響

### HTP L3（FPR 0.77–0.93）→ 須加 caveat、輕度下修，但**不失效**
- ~23% 的 HTP **不是乾淨有效圖**（壞圖/低品質）→ 我們在這些圖上打「misleading」其實是**可辯護的**
  （正確地不信任爛圖），所以**對「真正常圖」的有效 FPR 比生數字低約一個違反率**。
- 但 FPR=0.93 代表我們 flag 了 ~93% 的 HTP，而 77% 是真正常圖 → 我們仍 flag 了**約七成的真正常圖**。
  **過度警報的問題是真的，不是純標籤假象。** → HTP FPR 數字**含約 23% 標籤雜訊（多為低品質、非誤導）**，
  應在論文加 caveat（「HTP 非純 all-negative，含 ~1/4 非乾淨圖」）並把 FPR 視為**上界**，但 idea3「Blue 對乾淨 Plotly 過度警報」的核心發現**站得住**。

### 「真實圖天花板 ~0.46」→ **不**被本樣本解釋為「隱藏正樣本」
- 假說之一是「天花板被資料集雜訊低估（內含被錯標成正常的真誤導圖）」。本樣本 **MISLEADING=0/30** →
  **HTP 並沒有大量隱藏的真誤導正樣本**。所以 0.46 天花板**不能**歸因於「隱藏 positive 的錯標」。
  （HTP 的雜訊是另一種：低品質/壞圖會**抬高 FPR**，但不會製造隱藏 positive。）

### 一句話
HTP 的 all-negative 標籤**部分不可信（~23%，以低品質/壞圖為主、真誤導 ~0）**：足以給 idea3 HTP FPR 加 caveat、
視為上界，但**不足以**推翻「Blue 過度警報乾淨 Plotly」，也**不足以**把真實圖天花板說成隱藏-positive 的錯標假象。

---

## 這 30 張 = gold-standard 測驗集**種子**
- `data/idea3/htp_audit_30.json` 每筆含 `{filename, D1, D2, D3, verdict, mis_type, confidence, reason, label_source, user_review}`，
  並記 `seed` 與完整 `filenames`。**欄位設計可無痛擴充**：換 seed / 累加檔名即可長成幾百張；`user_review` 欄供複核回填。
- `docs/handoff/2026-06-09-htp-audit-30.html`（自包含，30 張原圖 base64 內嵌 + 判讀 + **瀏覽器內可編輯複核欄**）供人工複核。
- **標籤 = Claude Code 判 ＋ 待使用者複核**（非最終真理，可推翻）。使用者複核後，這批即「人工確認過、標籤可信」的 gold-standard 起點。

## 產出
| 類別 | 路徑 |
|------|------|
| 30 行判讀表（可擴充） | `data/idea3/htp_audit_30.json` |
| 抽樣記錄（seed+檔名+staged） | `data/idea3/htp_audit_sample.json` |
| 複核 HTML（自包含） | `docs/handoff/2026-06-09-htp-audit-30.html` |
| 建表腳本（judgments + 導出） | `experiments/idea3/build_htp_audit_artifacts.py` |
| 本 memo | 本檔 |

> 下一步（待使用者複核後決定）：複核 30 張 → 校正任何被推翻的判讀 → 再決定是否擴到幾百張把違反率的 CI 收窄
> （目前 [12%, 41%]，跨 🟡 並觸及 🔴 邊界）。
