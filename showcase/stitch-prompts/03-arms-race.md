# Stitch Prompt 3 — Screen ④ 紅藍軍備競賽 (Arms race)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第④頁。沿用已定版的設計系統。

---

Design **Screen ④ — "紅藍軍備競賽 (Red–Blue arms-race replayer)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, off-white surfaces, white bordered cards, Inter + JetBrains Mono for numbers, soft 4px corners, same top nav / language toggle / footer). **Accent color = the teal-green (methods).** Bilingual: Traditional Chinese primary + lighter English in parentheses.

## Section header
- kicker: "方法 · Phase 1 (Method · Phase 1)"
- title: "紅藍軍備競賽 (Red–Blue arms race)"
- lead: "Red 不斷生出新攻擊、Blue 不斷學會偵測 —— 共演化的目的不是讓 Red 贏，是讓 Blue 在變化的攻擊下長出泛化偵測力。(Red keeps inventing attacks, Blue keeps learning to catch them — co-evolution exists to grow a generalizing detector, not to let Red win.)"

## Main interactive — "Epoch Replayer"
A large panel:
- At the top, a **horizontal epoch timeline slider** labeled "訓練回合 Epoch" from 0 to 29, with a draggable handle (show it positioned around epoch 18).
- A **dual-metric line chart** below the slider (placeholder), plotting across epochs:
  - **Red line — "Red 攻擊組合最高佔比 (top-1 attack-combo share)"** trending DOWN (more diversity over time),
  - **Blue line — "Blue 解析/偵測成功率 (Blue parse/detect rate)"** trending UP.
- Two **Data stat cards** showing the value at the current epoch:
  - "解析成功率 (parse rate): 0.13 → 0.90" (highlight this dramatic climb)
  - "Top-1 攻擊識別 (top-1 detect): 0.408"
- A **"當前回合攻擊組合 (attack combo at this epoch)" card**: shows the Red agent's current favorite attack combination as mono tags, e.g. `truncated_axis` + `context_omission`, with a tiny severity bar.

(Slider scrubbing is wired later; design the static appearance with the handle mid-timeline.)

## "三個機制 (Three mechanisms)" — 3 cards
1. **可學習性獎勵 (Learnability reward):** 騙過 Blue、但 Blue 學得起來的攻擊才有分 —— 避免垃圾攻擊。
2. **多樣性壓力 (Diversity pressure):** 組合頻率懲罰，逼 Red 探索而非死守一招。
3. **課程學習 (Curriculum):** 攻擊由淺入深，依偵測難度排序。
(Each: bold Chinese headline + one-line English subtitle.)

## A compact note line
"資料來源：v15 雙 GRPO 共演化 (Red + Blue 同時更新)。(Source: v15 dual-GRPO co-evolution, Red and Blue updated jointly.)"

## Takeaway bar (bottom)
"軍備競賽把 Blue 推向泛化：每一輪 Red 換新招，Blue 就被迫學得更廣。(The arms race pushes Blue toward generalization — every new Red trick forces a broader Blue.)"

## Responsive
On tablet/mobile, the stat cards stack, the line chart stays full-width above the mechanism cards (1 column).

Deliver consistent with the established design system.
