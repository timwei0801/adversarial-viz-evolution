# 圖 3-2 紅藍對抗訓練示意圖 — GPT/AI 生圖 Prompt

> 用途：產生目前**仍缺**的圖 3-2，放在第三章 3.1.1 Phase 1。風格比照圖 2-1/3-1（扁平化、白底）。
> 與圖 3-1 的分工：圖 3-1 是「完整靜態架構」；圖 3-2 著重「對抗博弈**動態迴圈**＋軍備競賽」，較概念化。
> 內容依論文 3.1.1 節的單一 Episode 流程與共同進化敘述。
> ⚠️ 生完逐字檢查中文/專有名詞。

---

## 中文版 Prompt

```
請畫一張學術論文用的「紅藍對抗訓練迴圈示意圖」，扁平化設計（flat design）、白底、繁體中文＋英文專有名詞，橫向約 16:9，適合放進碩士論文。

主視覺是一個由箭頭串成的「環形迴圈」（順時針），代表單一回合（Episode）的對抗流程，依序 5 個節點：
1.「資料抽樣」（依固定混合課程決定難度）— 小圖示：資料表 + 課程級別標籤
2.「Red Agent 攻擊」（紅色）— Combo 結構化攻擊決策 → 可驗證操縱管線 → 渲染為誤導圖表（小圖示：紅色盾牌/劍 + 一張被扭曲的長條圖）
3.「圖表渲染」（Matplotlib，可驗證環境）— 小圖示：圖表 PNG
4.「Blue Agent 偵測」（藍色）— 分類頭輸出是否誤導 + 信心度（小圖示：藍色盾牌 + 放大鏡 + 機率條）
5.「獎勵計算與雙方更新」— 依 Red 是否騙過 Blue 計算雙方獎勵；Red 以 GRPO 更新 LoRA、Blue 以 BCE 更新分類頭（非對稱設計。小圖示：天平 + 左「LoRA (Red)」紅色模組 + 右「分類頭 (Blue)」藍色模組）
箭頭從 5 回到 1 形成閉環。

在環的左側放一個紅色向上箭頭標「Red 升級：尋找更隱蔽的攻擊組合」，右側放一個藍色向上箭頭標「Blue 升級：學會更精細的偵測」，兩個箭頭中間用一個雙向的「軍備競賽 Arms Race」標籤連接，象徵兩者在壓力下共同進化（一方變強 → 逼另一方變強）。

環的中央放一個淺色圓，寫「零和博弈 Zero-sum Game：Red 想騙過 Blue，Blue 想識破誤導」。

配色：Red 節點與箭頭紅色系、Blue 節點與箭頭藍色系、中性節點灰色、迴圈箭頭深灰。線條簡潔、圓角、留白適度。圖中不要出現「UCB1」「Freeform」「LLM Reasoner」字樣。不要畫整體標題文字（由論文 caption 提供）。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。

```
Create a clean flat-design "Red-Blue adversarial training loop" diagram for an academic thesis, white background, ~16:9 landscape. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere.

Main visual: a clockwise ring loop of arrows representing one Episode, with 5 nodes in order:
1. "Data sampling" (difficulty by fixed-mix curriculum) - icon: data table + level tag
2. "Red Agent attack" (red) - Combo structured decision -> verifiable manipulation pipeline -> rendered misleading chart (icon: red shield/sword + a distorted bar chart)
3. "Chart rendering" (Matplotlib, verifiable environment) - icon: chart PNG
4. "Blue Agent detection" (blue) - classification head outputs is-misleading + confidence (icon: blue shield + magnifier + probability bar)
5. "Reward & dual update" - reward both sides by whether Red fooled Blue; Red updates its LoRA via GRPO, Blue updates its classifier head via BCE (asymmetric design; icon: balance scale + red "LoRA (Red)" module + blue "Classifier head (Blue)" module)
Arrow from 5 back to 1 closes the loop.

Left of the ring: a red upward arrow "Red upgrades: find stealthier attack combos". Right: a blue upward arrow "Blue upgrades: learn finer detection". Connect them with a bidirectional "Arms Race" label, showing co-evolution (one stronger -> forces the other stronger).

Center of the ring: a light circle "Zero-sum Game: Red tries to fool Blue, Blue tries to catch the deception".

Colors: Red nodes/arrows red, Blue nodes/arrows blue, neutral nodes grey, loop arrows dark grey. Clean lines, rounded corners. Do NOT include "UCB1", "Freeform", "LLM Reasoner". No overall title text inside (caption from thesis).
```

---

## 放進論文時的注意
- 生完存成 `thesis-latex/figures/fig3-2.png`，並在第三章 3.1.1 Phase 1 流程敘述處（06-ch3-method.tex，5 步 enumerate 之後）加一句「上述單一回合的對抗流程與紅藍共同進化關係，如圖~\ref{fig:redblue-loop} 所示。」並補圖環境（\label{fig:redblue-loop}）。需要我加可再說。
