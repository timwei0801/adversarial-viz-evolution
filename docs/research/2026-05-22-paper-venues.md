# 投稿 Venue 調研報告

- 調研日期: 2026-05-22
- 調研人員: Research Analyst
- 調研目的: 為 2026 年 7 月口試碩士生尋找適合的 workshop / short paper 投稿 venue
- 論文性質: 負面結果為主 + 工程貢獻 (4-8 頁, 英文)
- 投稿時間窗口: 2026 年 11 月 - 2027 年 1 月

---

## Shortlist 表格

| Venue | 類型 | Deadline | 結果通知 | 接受率 | 頁數 | Fit 度 | 備註 |
|---|---|---|---|---|---|---|---|
| **Insights from Negative Results in NLP @ EMNLP 2026** | 頂會 Workshop | ~Aug 7, 2026 (歷史推測) | ~Sep 2026 | ~50% (歷史) | 4 頁 | ★★★★★ | 已截止但 2026 年版還在接受；此 venue 專為負面結果設計 |
| **DocInsights @ EMNLP 2026** | 頂會 Workshop | Aug 2, 2026 (Direct) | Sep 13, 2026 | unknown | 未明 | ★★★★ | 涵蓋 chart/figure 文件理解，multimodal document AI |
| **NeurIPS 2026 Workshop (TBD — Trustworthy/Multimodal)** | 頂會 Workshop | ~Aug 29, 2026 (建議) | Sep 29, 2026 (強制) | unknown | 4-8 頁 | ★★★★ | Workshop 7 月 11 日公告，需屆時確認適合的 workshop |
| **EMNLP 2026 Short Paper (main conference)** | 頂會 Short Paper | May 25, 2026 (ARR) | Aug 20, 2026 | ~30% | 4 頁 | ★★★ | 已錯過 ARR deadline；下一個 ARR cycle 才能 commit |
| **IEEE VIS 2026 Short Paper** | 專業會議 Short Paper | Apr 30, 2026 (已截止) | Jun 17, 2026 | unknown | 4+1 頁 | ★★★★ | 2026 已截止；可考慮 VIS 2027 (2027 年 4-5 月 deadline) |
| **Findings of EMNLP 2026** | 頂會 Findings | Aug 2, 2026 (commitment) | Aug 20, 2026 | ~35-40% | 4/8 頁 | ★★★ | 從 ARR main pool 自動流轉，非獨立投稿；2026 cycle 已過 |
| **CHI 2027 Short Paper** | 專業會議 Short Paper | Sep 10, 2026 | Dec 17, 2026 | ~25-35% | <5000 字 | ★★★ | 週期配合，但 HCI 偏人本設計而非純 ML |
| **ICML 2026 Workshop: Impact of Memorization on Trustworthy FMs** | 頂會 Workshop | May 8, 2026 (已截止) | May 15, 2026 | unknown | 4-9 頁 | ★★ | 2026 已截止；memorization focus 偏離主題 |
| **TVCG (IEEE Trans. Visualization & Computer Graphics)** | 期刊 | 滾動投稿 (無固定 deadline) | ~6-9 個月 | ~20-25% | 9+2 頁 | ★★★ | 品質要求高，適合論文定稿後長期投稿 |
| **Visual Informatics (Elsevier)** | 期刊 | 滾動投稿 (無固定 deadline) | ~3-6 個月 | unknown | 無頁數限制 | ★★ | IF ~3.9-5.78，但曝光度低於 TVCG |

---

## Fit 度 4 星以上 Venue 詳細分析

### 1. Insights from Negative Results in NLP @ EMNLP 2026 (★★★★★)

**為什麼適合**

這個 workshop 是整個 NLP / ML 社群中極少數「明確歡迎負面結果」的場域，每年從 EMNLP 搭車舉辦，2026 年版預計在布達佩斯 10 月 24-29 日期間舉行（第七屆）。論文的五大貢獻中，至少三項天然對齊 workshop 主旨：

- benchmark 評估方法論批判（binary label match 的 methodological flaw）正是 workshop 徵求的「點出業界壞習慣」類型
- 23 個 ablation 版本系統性失敗紀錄 + glass ceiling at BalAcc 0.45 是典型「有意義的負面結果」
- 4 個 OOD 阻礙因子分析（garbage rendering / shortcutting / renderer shift / over-rule）具有社群警示價值

Workshop 過去接受率約 50%，寫作要求中等，頁數 4 頁，非常符合「第一次投稿、寫作經驗有限」的需求。

**投稿建議**

Angle 建議：以「為什麼對抗訓練無法讓 VLM critic 在 cross-renderer 泛化」為主軸，而不是以系統成功為賣點。Title 可考慮：*"Why Adversarial Co-Training Fails to Generalize: Four OOD Barriers for VLM-Based Misleading Chart Detection"*。

重點放在：(1) in-renderer vs. cross-renderer decoupling 現象的可重現性，(2) benchmark 評估方法論漏洞的具體案例，(3) 社群應採取的實踐建議。TRL bug fix (huggingface/trl#5783) 可作為附錄或 footnote，說明工程面陷阱。

過往類似接受案例：workshop 過去接受過分析 fine-tuning 失效（"Why does fine-tuning fail?"）、探討 benchmark 偏差（"GLUE is not enough"衍生研究）等問題導向論文。

**風險**

- 2026 年版 CFP 截止日期尚未正式公告（官網正在更新中），歷史規律大約在 EMNLP 提交截止後 6-8 週開放；若 2026 deadline 落在 8 月上旬，學生 8-10 月才開始寫作會非常緊。
- Workshop proceedings 收錄在 ACL Anthology，影響力不如 main conference，但對碩士生而言曝光度已足夠。
- 若主軸講得太像「我們失敗了」而沒有清晰的 takeaway，評審可能認為貢獻不足。建議把 4 個 OOD 因子包裝成可操作的 checklist。

---

### 2. DocInsights @ EMNLP 2026 (★★★★)

**為什麼適合**

DocInsights 2026 是 EMNLP 2026 接受的 31 個 workshop 之一，專注於「移動至純文字之外、深度理解複雜文件結構、內容與用途」。Workshop 明確提及 charts、figures、tables 作為核心研究對象，要求方法能處理視覺組織和跨元素關係。

論文的 MisleadingChartQA benchmark 批判 + Blue agent 在 chart image 上的偵測失敗分析，在主題上屬於「chart 文件理解的挑戰」，可從「為什麼現有 VLM 在 misleading chart 上的理解仍然不足」這個角度切入。

截止日期 Aug 2, 2026（Direct submission），通知 Sep 13，2026，**完全符合「8-10 月寫作，11 月-1 月等結果」的時程**（Direct 投的話需要 8 月初前完成）。ARR commitment pathway 截止更晚（Aug 30），若透過 ARR 路線投 EMNLP main 沒中，可 commit 過來。

**投稿建議**

Angle 建議：不要以「訓練 VLM critic」為主軸，改以「為什麼 VLM 在 misleading chart document 理解上有系統性盲點？」為主軸，將 OOD failure 分析重新包裝為 document understanding challenge paper。

寫法：前半段描述 MisleadingChartQA 的 benchmark 侷限（binary label、in-distribution bias），後半段以實驗證據支撐 4 個 OOD 阻礙因子，結尾給出對 document intelligence 社群的建議。tent-shape reward 設計可保留為方法論貢獻，但需放在輕描淡寫的位置。

**風險**

- 若透過 Direct submission 路線，需在 8 月 2 日前完成草稿，學生 7 月底才剛口試，時間非常緊。建議優先考慮 ARR commitment 路線（Aug 30），但前提是需在 ARR May cycle（已截止）或 July cycle 有稿子。
- Workshop 接受率未知，且 2026 年是首屆（or 早期屆次），審稿標準不確定。
- Chart understanding 社群的主要陣地在 VIS / CHI，EMNLP 投稿者不一定熟悉 visualization 領域的評估標準。

---

### 3. NeurIPS 2026 Workshop — Trustworthy / Multimodal 主題 (★★★★)

**為什麼適合**

NeurIPS 2026 workshop 接受 list 將在 2026 年 7 月 11 日公告。根據 NeurIPS 2025 的先例，每年都有 1-3 個 workshop 聚焦在 trustworthy VLM / multimodal hallucination / foundation model robustness 主題（如 2025 年的 ResponsibleFM workshop，接受了紅隊測試和幻覺偵測相關論文）。

NeurIPS workshop 的標準時程：suggested deadline ~Aug 29，強制通知截止 Sep 29，workshop 舉辦 Dec 11-12（Atlanta）。這個時程與學生的「8-10 月寫作，11 月結果」的規劃完全吻合，是**時程吻合度最高**的 venue 類型。

VLM critic 對抗訓練 + 訓練動態失敗分析 + TRL bug fix，對 trustworthy / hallucination / robustness 社群都有直接的工程貢獻價值。NeurIPS 2025 ResponsibleFM 接受了 9 頁論文，格式靈活。

**投稿建議**

7 月 11 日 NeurIPS 2026 workshop 名單公告後，優先確認以下類型 workshop 是否存在：
- Trustworthy Foundation Models / Responsible AI
- Multimodal Hallucination / Robustness
- Negative Results / Critiques of ML benchmarks

若有合適 workshop，以「VLM critic failure modes in adversarial training」為主軸投稿，強調 TRL sampling bug（可重現的工程發現）+ 對抗訓練 co-evolution 的 decoupling 現象作為社群警示。

**風險**

- 2026 年 7 月 11 日前無法確認是否有合適 workshop，存在選擇風險。
- NeurIPS workshop 競爭激烈，即使是 workshop 接受率也在 30-50% 之間，取決於具體 workshop。
- 若適合的 workshop 個別 deadline 早於 Aug 29（有些 workshop 在 Aug 初就截止），時程可能比預期緊。

---

### 4. IEEE VIS 2026 Short Paper (★★★★，但 2026 年已截止)

**2026 版本現狀**：短論文截止 2026 年 4 月 30 日，通知 6 月 17 日，已截止。

**VIS 2027 規劃建議**：VIS 是視覺化領域最頂尖的會議，short paper 接受率估計約 30-40%，頁數 4+1 頁，格式友善，且 visualization deception / misleading chart 是 VIS 社群的傳統主題。若 11 月-1 月的 NeurIPS workshop 或 EMNLP workshop 路線都不成功，強烈建議以 VIS 2027 short paper 為備案（預計 2027 年 3-4 月 deadline）。

**投稿建議（VIS 2027 適用）**：以 visualization 社群語言重新包裝，強調 chart deception taxonomy + cross-renderer OOD failure 對 visualization design guideline 的啟示，而非純 ML 訓練技術細節。

---

## 排序推薦（前 3 名）

### 第 1 名：NeurIPS 2026 Workshop（衝高機率）

**時程**：7 月 11 日 workshop 名單公告 → 確認適合 workshop → 8 月底投稿 → 9 月 29 日通知

**推薦理由**：NeurIPS 是 ML/AI 社群最有影響力的頂會，workshop 在 proceedings 中有完整收錄，曝光度遠高於其他選項。時程與學生的寫作規劃（8-10 月）完美對齊，且每年必有 trustworthy / multimodal robustness 主題 workshop。論文的 TRL bug fix + adversarial training failure analysis 在 ML engineering 社群高度相關。

**策略**：7 月 11 日立刻檢視 workshop 名單，鎖定 2-3 個主題吻合的 workshop（trustworthy foundation models / multimodal hallucination / benchmark critique），8 月中旬完成初稿，月底提交。

**接受率預期**：NeurIPS 2025 同類 workshop（ResponsibleFM）接受率約 46%（144/312 papers），比主 conference 高很多。若選對 workshop，接受機率合理。

**主要風險**：workshop 在 7 月才公告，若該年沒有合適的 workshop，需臨時換 venue。

---

### 第 2 名：Insights from Negative Results in NLP @ EMNLP 2026（保底）

**時程**：~8 月上旬 deadline（待官方公告）→ ~9 月通知 → 10 月 24-29 大會

**推薦理由**：這是整個 ACL/NLP 社群中最「歡迎這類論文」的場域。論文的核心性質（系統性失敗記錄 + benchmark 批判）與 workshop 定位天然吻合，不需要刻意包裝成「成功的研究」。歷史接受率約 50%，寫作要求中等，頁數 4 頁（對第一次投稿者友善）。即使 NeurIPS workshop 沒中，這條路線可作為保底。

**策略**：Angle 以「四個系統性 OOD 阻礙因子」為主線，清晰呈現 why the approach failed + what the community can learn。benchmark 評估方法論批判作為核心貢獻而非附加討論。

**主要風險**：2026 CFP 截止日期尚未公告，若落在 8 月初可能與學生剛口試時程衝突。需密切關注 insights-workshop.github.io 更新。

---

### 第 3 名：DocInsights @ EMNLP 2026（備案）

**時程**：Direct submission Aug 2 / ARR commitment Aug 30 → Sep 13 通知 → Oct 24-29 大會

**推薦理由**：時程確定（deadline 已知），主題與 chart / misleading visualization 直接相關，且是 EMNLP 官方 workshop，proceedings 收錄在 ACL Anthology。若前兩個 venue 的時程或主題不如預期，DocInsights 提供一個確定性更高的備案，尤其 ARR commitment 路線（Aug 30）可爭取到更多寫作時間。

**策略**：以 document understanding 社群語言重新 frame，聚焦在「VLM 為什麼無法可靠理解 misleading chart documents」，把訓練失敗分析轉化為對 document AI 社群的警示。

**主要風險**：首屆或早期屆次 workshop，審稿標準不明確；chart understanding 在 EMNLP 社群的接受程度不如 VIS/CHI；Direct submission 路線的 deadline（Aug 2）對剛口試的學生非常緊張。

---

## 補充說明

**Findings of EMNLP 2026 的說明**：ACL 系列的 Findings track 並非獨立投稿，而是從 main conference review pool 自動流轉——即先投 ARR（deadline 已過 May 25），main 沒中再由 PC 決定是否轉到 Findings。無法從 11-1 月的時程配合這條路線，除非使用 2027 年的 ARR cycle 投 EMNLP 2027 Findings。

**TVCG 期刊路線**：若論文寫完後希望有更長遠的發表，TVCG 是視覺化領域的旗艦期刊（IF ~4-5），滾動投稿，但審稿週期 6-9 個月，且要求系統性貢獻而非純粹負面結果。建議在 workshop 論文發表後，擴充為完整期刊版本，2027 年中再投。

**VIS 2027**：作為中長期備案，視覺化社群熟悉 misleading chart 議題，short paper 4+1 頁，接受率比主 paper 高。預計 2027 年 3-4 月截止，通知 6 月，適合作為下一個學年度的投稿計畫。

---

## 參考資料

- [NeurIPS 2026 Dates and Deadlines](https://neurips.cc/Conferences/2026/Dates)
- [NeurIPS 2026 Call for Workshops](https://neurips.cc/Conferences/2026/CallForWorkshops)
- [NeurIPS 2026 Workshops Guidance](https://neurips.cc/Conferences/2026/WorkshopsGuidance)
- [EMNLP 2026 Call for Main Conference Papers](https://2026.emnlp.org/calls/main_conference_papers/)
- [EMNLP 2026 Call for Workshops](https://2026.emnlp.org/calls/workshops/)
- [DocInsights 2026 Workshop](https://docinsights-workshop.github.io/docinsights-2026/)
- [EMNLP 2026 DocInsights OpenReview](https://openreview.net/group?id=EMNLP%2F2026%2FWorkshop%2FDocInsights)
- [Insights from Negative Results in NLP Workshop](https://insights-workshop.github.io/)
- [IEEE VIS 2026 Short Papers Call](https://ieeevis.org/year/2026/info/call-participation/shortpapers/)
- [ResponsibleFM @ NeurIPS 2025](https://responsible-fm.github.io/)
- [ICML 2026 Workshops Announcement](https://blog.icml.cc/2026/04/06/announcing-the-icml-2026-workshops-and-affinity-workshops/)
- [CHI 2027 Papers](https://chi2027.acm.org/authors/papers/)
- [ICLR 2026 Trustworthy AI Workshop](https://trustworthy-ai-workshop.github.io/iclr2026/)
- [Visual Informatics Journal](https://www.sciencedirect.com/journal/visual-informatics)
- [IEEE TVCG](https://www.computer.org/csdl/journal/tg)
- [MINT @ EMNLP 2026](https://www.aclweb.org/portal/content/workshop-multimodal-interaction-face-face-dialogue-mint-emnlp-2026)
