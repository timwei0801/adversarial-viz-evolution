# Stitch Prompt 1 — Critic 評分台 (Critic bench) 畫面

> 用法：先在 Stitch 跑完 Prompt 0（建立設計系統）後，在同一個專案裡貼下面分隔線以下整段，
> 生成第③頁「Critic 評分台」。這是全站最複雜、最有「工具感」的畫面，先用它試 Stitch 的品質。
> 沿用 Prompt 0 的設計系統、導覽、語言切換、配色一致性。

---

Design **Screen ③ — "Critic 評分台 (Critic bench)"** for the same multi-screen research dashboard from Prompt 0. **Reuse the same design system, top navigation, language toggle, and components.** This screen's accent color is the **teal-green** (the methods/critic accent). Bilingual: show Traditional Chinese with English in parentheses. This is the most **tool-like / interactive** screen — make it feel like a real analysis tool, not a slide.

## Section header
- kicker: "工具核心 (The core tool)"
- title: "Critic 評分台 (Critic bench)"
- lead: "點任一張圖，看誤導鑑識 Critic 給的真實判定。所有分數都是專案評測的真值，非示意。(Click any chart to see the real verdict from the misleadingness Critic — every score is a real eval output.)"

## Tab bar (3 tabs, the active one highlighted in the teal accent)
1. 複雜版面成對圖 (Complex-layout pairs) — active by default
2. 早期 Critic 的誤報 (Early-critic false alarms)
3. 攻擊示範對照 (Attack demonstrations)

Under the tab bar, a one-line description of the active tab, e.g. for tab 1:
"同一筆資料的『誠實版 vs 誤導版』。新 Critic 在複雜多序列版面 AUC 0.971。(Honest vs misleading versions of the same data; the new Critic reaches AUC 0.971 on complex layouts.)"

## Main area — a two-column "gallery + inspector" layout

### Left column (≈60%): a responsive grid of chart thumbnails
- Show **12 thumbnail cards** in a grid (placeholder chart images).
- Each thumbnail has:
  - a **corner badge** (top-left): red "判為誤導 (flagged)" or green "判為誠實 (passed)".
  - a small **ground-truth tag** (bottom-right): "誤導 (misleading)" or "誠實 (honest)".
  - a selected/highlighted state (teal ring) when clicked.
- Populate with a realistic mix, for example:
  - honest chart, badge green "passed", tag "honest"
  - misleading chart, badge red "flagged", tag "misleading"
  - …repeat to fill 12, mixing honest/misleading.

### Right column (≈40%): a sticky **"Inspector" panel** that updates when a thumbnail is clicked
Show it in the **populated state** for one selected misleading chart, containing:
- A label "誤導機率 P(mis) (Misleadingness)" with a **large number "0.787"** (colored red because it's flagged).
- A **horizontal gradient gauge** (green → amber → red, left to right) with:
  - a thin white **threshold marker** at position 0.232 labeled "閾值 (threshold) 0.232",
  - a **needle** pointing at the current score (0.787).
- A **verdict pill**: red "判為誤導 (flagged) · ✓ 判斷正確 (correct)".
- A key-value list:
  - 真實標籤 (Ground truth): 誤導 (misleading)
  - 圖表類型 (Chart type): line
  - 序列數 (Series): 3
  - 攻擊手法 (Attack): truncated_axis
  - 判定閾值 (Threshold): 0.232
  - 使用的 Critic (Critic used): v25 vision-LoRA critic
- Also design the **empty state** of this panel (shown before any chart is clicked): a muted centered hint "← 點左側任一張圖查看 Critic 判定 (Click any chart to see the Critic verdict)".

(For tab 2 "早期 Critic 的誤報", the same layout but the examples are real **honest** charts that the early critic wrongly scored ~0.99 — badge red "flagged", tag "honest", verdict pill red "✗ 判斷錯誤 (wrong)". This illustrates the project's negative result. You can show this as an alternate state.)

## Below the gallery — **Live mode** block (an interactive tool panel)
A bordered panel (dashed border to feel like an interactive zone):
- A **Live status indicator** at the top: amber dot + "靜態畫廊 (Static gallery)" (its alternate state is a green dot + "Live ✓").
- Title: "上傳你自己的圖（Live 模式）(Upload your own chart — Live mode)".
- A **drag-and-drop upload zone** ("拖放或點擊上傳圖表 / Drop or click to upload a chart").
- A **result card** area (to the side or below the drop zone) that, after upload, shows the same verdict layout as the inspector (P(mis) number + gauge + verdict pill). Design it in an empty/ready state.
- A small helper line: "靜態展示永遠可用；Live 模式為選配，server 沒開會自動退回畫廊。(The static showcase always works; Live mode is optional and falls back to the gallery if the server is offline.)"

## Takeaway bar (bottom)
Full-width strip: "可程式化驗證的誤導交給規則、語意層的交給學習式 Critic —— 融合後在外部基準達 Balanced Accuracy 0.8328。(Rule-checkable tricks go to the linter, semantic ones to the learned Critic — fused, they reach 0.8328 on the external benchmark.)"

## Responsive
On tablet/mobile, the inspector panel moves **below** the thumbnail grid (single column), and the gallery grid reflows to 2 columns / 1 column.

Deliver this screen consistent with the Prompt 0 design system, with both the populated inspector state and the empty state visible so the interaction is clear.
