# 圖 3-3 Phase 2 Generator 自進化迴圈示意圖 — GPT/AI 生圖 Prompt

> 用途：產生目前**仍缺**的 3.1.2 節配圖（3.1.1 有圖 3-2，3.1.2 沒有對應圖）。
> 風格比照圖 3-2（扁平化、白底、環形迴圈＋左右側註＋底部圖例）；配色比照圖 3-1
> （Phase 2 / Generator = 綠色系、Critic/Blue = 藍色系）。
> 內容依論文 3.1.2 節：Generator 產出候選 → Evolved Critic 評分回饋 → 修正 → 迭代達標。
> 檔名建議 `fig3-3.png`（fig3-3 編號目前空著），label 建議 `fig:generator-loop`。
> ⚠️ 生完逐字檢查中文/專有名詞。

---

## 中文版 Prompt

```
請畫一張學術論文用的「Generator 自進化迴圈示意圖」，扁平化設計（flat design）、白底、繁體中文＋英文專有名詞，橫向約 16:9，適合放進碩士論文。

主視覺是一個由箭頭串成的「環形迴圈」（順時針），代表 Generator 的一次自進化迭代，依序 4 個節點：
1.「資料輸入」（灰色中性節點）— 給定的資料集（小圖示：資料表）
2.「Generator 產出候選圖表」（綠色節點）— Generator Agent 依資料產生圖表配置並渲染為候選圖表（小圖示：調色盤/畫筆 + 一張乾淨的長條圖 + PNG 標籤）
3.「Evolved Critic 評分」（藍色節點，框上角放一個雪花❄小圖示標「凍結 Frozen」）— Phase 1 進化後的 Blue 偵測器轉任 Critic，接收渲染影像，輸出誤導機率與品質回饋（小圖示：藍色盾牌 + 放大鏡 + 機率條「P(誤導) = 0.12」）
4.「Generator 根據回饋修正」（綠色節點）— 依 Critic 的評分與回饋調整產出策略（小圖示：扳手/循環箭頭）
箭頭從 4 回到 2 形成閉環（節點 1 的資料只進入迴圈一次）。從節點 3 另外分出一條向右的出口箭頭，標「品質達標 → 輸出高品質視覺化」，指向迴圈外一張帶勾號✓的乾淨圖表。

在出口箭頭旁邊或下方放一排 6 個小圖示＋文字，代表六個品質維度：「無誤導性」「圖表類型適配度」「視覺清晰度」「資料墨水比」「美學性」「無障礙性」（風格：綠色小圓形圖示，例如盾牌勾、標靶、眼睛、墨水滴、星星、無障礙符號）。

迴圈的左上方放一個由左側進入的藍色單向箭頭，標「Phase 1 產出：進化後的 Blue Agent → 角色轉換為 Critic」，指向節點 3，表示 Critic 來自 Phase 1 的訓練成果。

環的左側放一個綠色向上箭頭標「Generator 升級：學會產生無誤導的圖表」；右側放一個藍色標籤（不是向上箭頭，配雪花❄圖示）標「Critic 凍結：評分標準穩定不變」，形成「一方學習、一方作為固定裁判」的對比。

環的中央放一個淺色圓，寫「核心假設：偵測誤導所學到的判別能力，可重用為引導生成避免誤導的訊號」。

底部放一條橫向圖例（legend bar），三項：綠色圖示「Generator：學習方，持續更新」、藍色盾牌加雪花「Critic：凍結的評分器（來自 Phase 1）」、循環箭頭「迭代直到品質達標」。

配色：Generator 節點與箭頭綠色系、Critic 節點藍色系、中性節點灰色、迴圈箭頭深灰。線條簡潔、圓角、留白適度。圖中不要出現 Red Agent、紅色元素、任何具體實驗數字（如 0.419、best-of-8、epoch 數）。不要畫整體標題文字（由論文 caption 提供）。⚠️ 注意：Critic 是「凍結」的，只有 Generator 在學習更新，不要畫 Critic 被訓練或更新的箭頭。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。

```
Create a clean flat-design "Generator self-evolution loop" diagram for an academic thesis, white background, ~16:9 landscape. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere.

Main visual: a clockwise ring loop of arrows representing one self-evolution iteration, with 4 nodes in order:
1. "Data input" (neutral grey) - the given dataset (icon: data table)
2. "Generator produces candidate chart" (green) - Generator Agent creates a chart config and renders a candidate chart (icon: palette/brush + a clean bar chart + PNG tag)
3. "Evolved Critic scores" (blue, with a snowflake icon labeled "Frozen" on the corner) - the Phase-1 evolved Blue detector, repurposed as Critic, takes the rendered image and outputs misleading probability + quality feedback (icon: blue shield + magnifier + probability bar "P(misleading) = 0.12")
4. "Generator revises from feedback" (green) - adjusts generation based on the Critic's scores (icon: wrench / cycle arrows)
Arrow from 4 back to 2 closes the loop (node 1 feeds in only once). From node 3, a separate exit arrow to the right labeled "Quality met -> output high-quality visualization", pointing to a clean chart with a checkmark outside the loop.

Next to the exit arrow, a row of 6 small green icons + labels for the six quality dimensions: "No misleading", "Chart-type fit", "Visual clarity", "Data-ink ratio", "Aesthetics", "Accessibility" (icons: shield-check, target, eye, ink drop, star, accessibility symbol).

Upper-left: a blue one-way arrow entering from outside, labeled "From Phase 1: evolved Blue Agent -> repurposed as Critic", pointing at node 3.

Left of the ring: a green upward arrow "Generator upgrades: learns to avoid misleading designs". Right: a blue tag with a snowflake (NOT an upward arrow) "Critic frozen: stable scoring standard" — contrasting "one side learns, the other is a fixed judge".

Center of the ring: a light circle "Core hypothesis: discrimination learned from detecting deception can be reused as a signal to steer generation away from it".

Bottom: a horizontal legend bar with three items: green icon "Generator: the learner, keeps updating", blue shield + snowflake "Critic: frozen scorer (from Phase 1)", cycle arrow "iterate until quality target met".

Colors: Generator nodes/arrows green, Critic node blue, neutral nodes grey, loop arrows dark grey. Clean lines, rounded corners. Do NOT include any Red Agent, red elements, or specific experiment numbers (e.g., 0.419, best-of-8, epoch counts). No overall title text inside (caption from thesis). IMPORTANT: the Critic is FROZEN — only the Generator learns; do not draw any training/update arrow into the Critic.
```

---

## 放進論文時的注意
- 生完存成 `thesis-latex/figures/fig3-3.png`（fig3-3 編號目前空著，剛好接在 fig3-2 之後）。
- 置入位置：`06-ch3-method.tex` 3.1.2 節，「Generator 的自進化迴圈如下：…」該段之後，加：

```latex
\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/fig3-3.png}
\caption{Phase 2 Generator 自進化迴圈示意圖}
\label{fig:generator-loop}
\end{figure}
```

並在該段句尾補「，如圖~\ref{fig:generator-loop} 所示」。需要我加可再說。
- ⚠️ 誠實原則檢查點：圖中 Critic 必須標「凍結」；不可出現 Critic 被更新的箭頭
  （論文 3.1.2 明講兩階段是分離軌道、Critic 凍結）；不可放第五章的實驗數字。
