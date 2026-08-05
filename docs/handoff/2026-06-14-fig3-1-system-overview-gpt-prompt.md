# 圖 3-1 對抗式自進化視覺化系統整體架構 — GPT/AI 生圖 Prompt（正確版）

> 用途：取代現有 `figures/fig3-1.png`。**舊圖已過時**——舊圖 Red 畫「UCB1 Bandit / 策略組合+Freeform」、Blue 畫「分類頭融合 + LLM 推理」，這些都已棄用。本 prompt 已同步最新架構：Combo 結構化攻擊 + 分類頭 + Dual-GRPO。
> ⚠️ 生完逐字檢查中文/專有名詞（AI 生圖常打錯）。
> ⚠️ 基礎模型標示：實際 Red=Qwen2.5-VL-3B、Blue=Qwen2.5-VL-7B（非對稱）。若論文最終統一寫 7B，再把圖中標示改成 7B。本 prompt 先按實際標 3B/7B。

---

## 中文版 Prompt（給 GPT-4o 圖像生成）

```
請畫一張學術論文用的「系統整體架構圖」，乾淨、專業、扁平化設計（flat design），白底，繁體中文＋英文專有名詞，橫向約 16:10，適合放進碩士論文。整體由上而下分三個區塊，用淺色圓角外框分隔，左上各有區塊標題。

【區塊一：Phase 1 — 紅藍對抗訓練】（藍綠色外框）
左側輸入：兩個小卡片「資料來源（Dataset + 基礎圖表）」與「固定混合課程（L1/L2/L3 = 30%/50%/20%，5 級）」。
中間上排是 Red Agent（紅色系，標「攻擊方」），內含一條由左到右的流程箭頭：
  攻擊面分析 → Combo 結構化攻擊決策（輸出 JSON：{attacks:[{誤導類型, 嚴重度}]}）→ RedComboPipeline（12 種可驗證操縱，保證標籤正確）→ Oracle 嚴重度門檻
Red 之後接「渲染引擎（Matplotlib）」方塊，標註「可驗證環境（Verifiable Environment）」，輸出「誤導圖表 PNG」。
中間下排是 Blue Agent（藍色系，標「防禦方」），核心方塊「分類頭偵測介面」：凍結視覺編碼器 → 3584 維平均池化 → MLP(1024) → 28 維 Sigmoid（輸出每類誤導機率）。Blue 旁邊有三個小輔助方塊：「規則式配置分析（灰盒）」「統計式資料一致性（白盒）」「未知模式偵測」，標明為輔助證據。
底部橫條「Dual-GRPO 對抗訓練」：左寫「Red 獎勵：合法性／可學習性／嚴重度／多樣性」，右寫「Blue：分類頭 BCE 更新」，中間標「SPIRAL RAE 角色條件化基線」與「LoRA 適配器熱抽換」。
渲染圖表 PNG 用箭頭送進 Blue 的分類頭；Blue 的信心度用虛線箭頭回饋給 Red 的「可學習性獎勵」，形成對抗迴圈。

【區塊二：Phase 2 — 自進化生成】（綠色外框）
一條左到右流程：「進化後的 Blue Agent（作為 Critic）」→（評分與修正建議）→「Generator Agent」→「高品質視覺化（六維品質：無誤導/類型適配/清晰度/資料墨水比/美學/無障礙）」。Critic 與 Generator 之間用回饋迴圈雙箭頭。

【區塊三：基礎設施層】（灰色外框，最底一排五個小圖示方塊）
「Qwen2.5-VL 基礎模型（Red: 3B / Blue: 7B）」、「Head Inference Server（分類頭推論）」、「LoRA 適配器（Red/Blue 各自進化）」、「Unsloth + TRL（含 Vision Encoder LoRA）」、「Matplotlib（渲染引擎）」。

配色：Phase 1 藍綠、Red 區紅、Blue 區藍、Phase 2 綠、基礎設施灰。線條簡潔、箭頭清楚、方塊圓角、留白適度。圖中不要出現「UCB1」「Bandit」「Freeform」「LLM Reasoner / LLM 推理」這些字（皆已棄用）。圖中不要畫整體圖標題（標題由論文 caption 提供）。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用；亦可救中文亂碼）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。這是英文版 README 的 Figure 1（取代中文的 `figures/fig3-1.png`）。

```
Create a clean, professional flat-design system architecture diagram for an academic thesis. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere. White background, ~16:10 landscape. Three stacked sections with light rounded borders, each labeled top-left.

SECTION 1 — "Phase 1: Red-Blue Adversarial Training" (teal border):
Left inputs: "Data source (Dataset + base chart)" and "Fixed-mix curriculum (L1/L2/L3 = 30/50/20, 5 levels)".
Top row = Red Agent (red, "Attacker") with a left-to-right flow: Attack-surface analysis -> Structured Combo attack decision (JSON {attacks:[{misleader_type, severity}]}) -> RedComboPipeline (12 verifiable manipulators, label-correct) -> Oracle severity gate. Then a "Render engine (Matplotlib)" box labeled "Verifiable Environment", output "Misleading chart PNG".
Bottom row = Blue Agent (blue, "Defender"), core box "Classification-head detector": Frozen vision encoder -> mean-pool 3584-d -> MLP(1024) -> 28-way Sigmoid. Three small auxiliary boxes beside it: "Rule-based config analysis (grey-box)", "Statistical data-consistency (white-box)", "Unknown-pattern detection", marked as auxiliary evidence.
Bottom bar "Dual-GRPO": left "Red reward: legality / learnability / severity / diversity", right "Blue: classification-head BCE update", center "SPIRAL RAE per-role baseline" and "LoRA adapter hot-swap".
PNG flows into Blue's head; Blue's confidence feeds back (dashed) to Red's learnability reward, forming the loop.

SECTION 2 — "Phase 2: Self-Evolving Generation" (green border):
Left-to-right: "Evolved Blue Agent (as Critic)" -> (score + revision feedback) -> "Generator Agent" -> "High-quality visualization (6 quality dims)". Feedback loop arrows between Critic and Generator.

SECTION 3 — "Infrastructure" (grey border, bottom row of 5 icon boxes):
"Qwen2.5-VL base (Red 3B / Blue 7B)", "Head Inference Server (head inference)", "LoRA adapters (Red/Blue co-evolve)", "Unsloth + TRL (with Vision Encoder LoRA)", "Matplotlib (render engine)".

Colors: Phase1 teal, Red red, Blue blue, Phase2 green, infra grey. Clean lines, clear arrows, rounded boxes. Do NOT include the words "UCB1", "Bandit", "Freeform", "LLM Reasoner" (all deprecated). No overall figure title inside the image (caption provided by the thesis).
```

---

## 與舊圖的關鍵差異（檢查清單）
- ❌ 移除：UCB1 Bandit、策略組合 + Freeform、分類頭「融合 + LLM 推理」
- ✅ 改為：Combo 結構化攻擊決策 + RedComboPipeline(12) + Oracle 門檻；Blue 分類頭(28 維 Sigmoid) + 規則式/統計式/未知模式為**輔助**；Dual-GRPO + SPIRAL RAE
- ✅ 基礎設施改 Head Inference Server（非 vLLM 適配器載入）
