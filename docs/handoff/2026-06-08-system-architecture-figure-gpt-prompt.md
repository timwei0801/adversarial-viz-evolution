# 圖 3-1 系統整體架構圖 — GPT/AI 生圖 Prompt

> 用途：拿去 GPT-4o / DALL·E / Gemini 等生一張精緻的系統架構圖。
> ⚠️ 生完務必逐字檢查文字（AI 生圖常把中文/模組名打錯或亂碼）。

---

## 中文版 Prompt（給 GPT-4o 圖像生成）

```
請畫一張學術論文用的「系統整體架構圖」，乾淨、專業、扁平化設計風格（flat design），白底，適合放進碩士論文。整體由上到下分成三個區塊，每個區塊用淺色圓角虛線框包起來：

【區塊一：Phase 1 — 紅藍對抗訓練】（青色虛線框，左上角有青色標籤「Phase 1：紅藍對抗訓練」）
- 頂部兩個輸入框：左邊「資料來源 (Dataset + Base Chart)」、右邊「課程排程器 (5 級自適應 Curriculum)」
- 中間左側一個紅色大模組「Red Agent（攻擊方）」，內含四個小框：「攻擊面分析」「UCB1 Bandit 策略選擇」「策略組合 + Freeform」「Manipulator 執行」，底部輸出框「MisleadingChart 配置」
- 中間右側一個藍色大模組「Blue Agent（防禦方）」，內含四個小框：「視覺分析（黑盒）」「配置分析（灰盒）」「資料一致性分析（白盒）」「未知模式偵測」，底部輸出框「分類頭融合 + LLM 推理」
- 紅色模組與藍色模組中間下方有一個橘色框「渲染引擎 (ChartConfig → PNG)」，紅色模組用紅色箭頭指向它（標註「誤導配置」），它再用藍色箭頭指向藍色模組（標註「影像 + 配置 + 資料」）
- 最底部一條黃色長框「獎勵計算與學習更新」（含：獎勵計算、Episode 收集、品質過濾、LoRA 微調、Ref Pool）

【中間箭頭】Phase 1 區塊用一個綠色小框「Evolved Blue Agent（進化後的偵測器）」向下連到 Phase 2

【區塊二：Phase 2 — 自進化生成】（綠色虛線框，標籤「Phase 2：自進化生成」）
- 三個框由左到右用箭頭串接成循環：「Evolved Critic（Phase 1 產出的 Blue Agent）」←→「Generator Agent」→「高品質視覺化」
- Generator 與 Critic 之間是雙向箭頭（Generator 送「候選圖表」給 Critic，Critic 回「評分與修正建議」）

【區塊三：基礎設施層】（灰色框，標籤「基礎設施層」）
- 一排五個灰色小框：「Qwen2.5-VL-7B（基礎模型）」「Head Server（分類頭推論）」「LoRA 適配器（Red/Blue 各自進化）」「Unsloth 微調（Vision LoRA）」「Matplotlib（渲染引擎）」

配色：Red Agent 用紅色、Blue Agent 用藍色、Phase 2 用綠色、渲染引擎用橘色、獎勵層用黃色、基礎設施用灰色。線條簡潔，箭頭清楚，文字務必清晰可讀（繁體中文）。比例為橫向約 4:3 或正方形偏長。
```

---

## English Prompt（若中文生圖文字會亂碼，改用英文版）

```
Create a clean, professional flat-design system architecture diagram for an academic thesis, white background. Top-to-bottom three sections, each in a rounded dashed border box:

SECTION 1 — "Phase 1: Red-Blue Adversarial Training" (cyan dashed box):
- Two input boxes on top: "Data Source (Dataset + Base Chart)" and "Curriculum Scheduler (5-level adaptive)"
- Left: a RED module "Red Agent (Attacker)" containing: "Attack Surface Analysis", "UCB1 Bandit Selection", "Strategy Combo + Freeform", "Manipulator Execution", output box "MisleadingChart Config"
- Right: a BLUE module "Blue Agent (Defender)" containing: "Visual Analysis (black-box)", "Config Analysis (gray-box)", "Data Consistency (white-box)", "Unknown Pattern Detection", output box "Classifier Head Fusion + LLM Reasoning"
- Center-bottom ORANGE box "Render Engine (ChartConfig → PNG)"; red arrow from Red module labeled "misleading config", blue arrow to Blue module labeled "image + config + data"
- Bottom YELLOW bar "Reward & Learning Update" (Reward, Episode Collection, Quality Filter, LoRA Fine-tune, Ref Pool)

A green box "Evolved Blue Agent" connects Phase 1 down to Phase 2.

SECTION 2 — "Phase 2: Self-Evolving Generation" (green dashed box):
- Three boxes connected in a loop: "Evolved Critic" ←→ "Generator Agent" → "High-Quality Visualization"
- Bidirectional arrows between Generator and Critic ("candidate chart" / "score & feedback")

SECTION 3 — "Infrastructure Layer" (gray box):
- Row of five gray boxes: "Qwen2.5-VL-7B", "Head Server", "LoRA Adapters", "Unsloth Fine-tuning", "Matplotlib"

Colors: Red Agent=red, Blue Agent=blue, Phase 2=green, render=orange, reward=yellow, infra=gray. Clean lines, clear arrows, legible text. Aspect ratio ~4:3.
```

---

## 注意事項
- AI 生圖**文字常出錯**：生完一定逐字對照上面的模組名稱，錯了就重生或請 AI 修。
- 若要放進 LaTeX 論文：存成高解析度 PNG（≥300dpi），放到 `thesis-latex/figures/`，改英文檔名（如 `fig3-1.png`），**裁掉圖片內嵌的標題**（用 LaTeX caption），參考既有做法。
- 對照組：TikZ 精確版在 `thesis-latex/figures/fig3-1-tikz.tex`，文字保證正確、向量清晰，可隨時微調。兩版比較後擇優。
