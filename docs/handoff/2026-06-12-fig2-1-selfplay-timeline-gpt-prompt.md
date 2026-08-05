# 圖 2-1 自我對弈演進時間軸 — GPT/AI 生圖 Prompt

> 用途：拿去 GPT-4o / DALL·E / Gemini 等生一張精緻的「自我對弈演進時間軸」，取代現有的圖 2-1。
> ⚠️ 生完務必逐字檢查文字（AI 生圖常把中文/專有名詞打錯或亂碼）。
> ✨ 內容已同步最新架構：「本研究」欄改為 Dual-GRPO + Combo 結構化攻擊 + 分類頭（舊版寫 Vision Encoder LoRA 微調，已過時）。

---

## 中文版 Prompt（給 GPT-4o 圖像生成）

```
請畫一張學術論文用的「自我對弈（Self-play）技術演進時間軸」，乾淨、專業、扁平化設計風格（flat design），白底，適合放進碩士論文。

頂部是一條由左到右的水平時間軸（深色細線，右端有箭頭），上面依序標記四個年份節點：2017、2019、2025、2026。每個年份節點下方垂直連接一張直立的資訊卡片，四張卡片等寬並排，每張卡片有彩色的標題列與淺色的內容區。

【卡片一：2017 — AlphaGo Zero / AlphaZero】（紫藍色標題列）
- 副標：Silver et al., Nature 2017 / Science 2018
- 領域：棋類遊戲（圍棋、西洋棋、將棋）
- 方法：MCTS + Self-play，零人類棋譜
- 關鍵突破：純自我對弈達到超人類水準
- 底部小標籤（紫藍底白字）：純自我對弈・零外部資料

【卡片二：2019 — AlphaStar】（橘黃色標題列）
- 副標：Vinyals et al., Nature 2019
- 領域：即時戰略遊戲（StarCraft II）
- 方法：League Training + PFSP 優先虛擬自我對弈
- 關鍵突破：歷史對手庫解決對抗訓練不穩定；三類 Agent 分工
- 底部小標籤（橘黃底白字）：多對手・動態課程

【卡片三：2025 — LLM Self-play】（綠色標題列）
- 副標：Self-RedTeam, AZR, SPIRAL, MAE, R-Zero, SeRL (2025)
- 領域：數學推理、程式碼、LLM 安全性
- 方法：Proposer-Solver / Attacker-Defender + RL (GRPO / REINFORCE) + LoRA
- 關鍵突破：可驗證環境（Verifiable Environment）、Hidden CoT、RAE 梯度穩定化、Quality Filtering
- 底部小標籤（綠底白字）：語言推理對弈・可驗證環境

【卡片四：2026 — 本研究（首創）】（紅色標題列，右上角加一個醒目的紅色「NEW」小徽章）
- 副標：Adversarial Self-Evolving Visualization System
- 領域：視覺化誤導偵測（首次將 Self-play 引入視覺化領域）
- 方法：紅藍 Dual-GRPO 對抗訓練 + Combo 結構化攻擊管線 + 分類頭偵測介面（凍結視覺編碼器 + 28 維 Sigmoid）
- 關鍵突破：可驗證攻擊管線保證標籤正確；分類頭破解雙峰坍縮；上下文感知偵測
- 底部小標籤（紅底白字）：多模態對抗・視覺化首創
- 此卡片整體用稍粗的紅色邊框強調，與前三張「既有文獻」卡片區隔

配色：卡片一紫藍、卡片二橘黃、卡片三綠、卡片四紅。線條簡潔、字體清晰可讀（繁體中文 + 英文專有名詞）、卡片圓角、留白適度。橫向長方形比例約 16:7。圖中不要畫圖表標題文字（標題由論文的 caption 提供）。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用；亦可救中文亂碼）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。給英文版 README / 英文論文使用。

```
Create a clean, professional flat-design "Self-play technology evolution timeline" diagram for an academic thesis. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere. White background. A horizontal timeline (thin dark line with right arrow) on top with four year markers: 2017, 2019, 2025, 2026. Below each year, a vertical info card; four equal-width cards side by side, each with a colored header bar and light content area.

CARD 1 — 2017 "AlphaGo Zero / AlphaZero" (indigo header):
- Subtitle: Silver et al., Nature 2017 / Science 2018
- Domain: Board games (Go, Chess, Shogi)
- Method: MCTS + Self-play, zero human game records
- Breakthrough: superhuman level via pure self-play
- Bottom tag (indigo): "Pure self-play · Zero external data"

CARD 2 — 2019 "AlphaStar" (amber header):
- Subtitle: Vinyals et al., Nature 2019
- Domain: Real-time strategy (StarCraft II)
- Method: League Training + PFSP
- Breakthrough: historical opponent pool stabilizes adversarial training; three agent roles
- Bottom tag: "Multi-opponent · Dynamic curriculum"

CARD 3 — 2025 "LLM Self-play" (green header):
- Subtitle: Self-RedTeam, AZR, SPIRAL, MAE, R-Zero, SeRL (2025)
- Domain: Math reasoning, code, LLM safety
- Method: Proposer-Solver / Attacker-Defender + RL (GRPO / REINFORCE) + LoRA
- Breakthrough: Verifiable Environment, Hidden CoT, RAE gradient stabilization, Quality Filtering
- Bottom tag: "Language game self-play · Verifiable env"

CARD 4 — 2026 "This Work (First)" (red header, with a red "NEW" badge top-right, thicker red border to distinguish from prior work):
- Subtitle: Adversarial Self-Evolving Visualization System
- Domain: Misleading visualization detection (first self-play in the visualization field)
- Method: Red-Blue Dual-GRPO adversarial training + structured combo attack pipeline + classifier-head detection interface (frozen vision encoder + 28-dim sigmoid)
- Breakthrough: verifiable attack pipeline guarantees correct labels; classifier head breaks bimodal collapse; context-aware detection
- Bottom tag: "Multimodal adversarial · First in visualization"

Colors: indigo / amber / green / red headers. Clean lines, rounded cards, legible text, moderate whitespace. Wide aspect ratio ~16:7. Do NOT draw a figure title inside the image (the thesis caption provides it).
```

---

## 注意事項
- AI 生圖**文字常出錯**：生完一定逐字對照上面的名詞（AlphaGo Zero、PFSP、GRPO、Dual-GRPO、Sigmoid、SeRL…），錯了就重生或請 AI 修。
- 與舊版圖 2-1 的差異（刻意更新，不是漏抄）：
  1. 2017 欄改稱 AlphaGo Zero / AlphaZero（Silver 2017 Nature 是 AlphaGo Zero；西洋棋將棋是 2018 Science 的 AlphaZero）——與論文 2.2.2 內文一致。
  2. 「本研究」欄方法改為 **Dual-GRPO + Combo + 分類頭**（舊版的「Red-Blue 對抗 + VLM Vision Encoder LoRA 微調」已過時）。
  3. LLM Self-play 副標補 R-Zero、SeRL。
- 生好後把圖給 Claude Code：會裁掉內嵌標題（若有）、存成 `thesis-latex/figures/fig2-1.png` 覆蓋現有檔案、重新編譯確認版面（圖位於 PDF 第二章 2.2.2 節末，現約 p.30）。
- 原始 PNG 同時存一份到 `論文圖片_命名整理/`（建議命名 `圖2-1_自我對弈演進時間軸_GPT生成.png`）。
