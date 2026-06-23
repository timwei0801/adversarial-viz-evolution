# Stitch Prompt 0 — 全域設計系統 + App Shell + 總覽頁

> 用法：把下面分隔線以下整段貼進 Stitch（建議用 Web 模式）。這份先讓 Stitch 把
> **設計系統 + 導覽外殼 + 第①頁（總覽）** 定下來；後面每一頁都引用同一套系統以保持一致。
> 視覺風格（配色/字體）刻意交給 Stitch 自由發揮，只給最輕的一致性方向。
> 畫面文字以繁體中文為主、英文括號輔助（這個 app 是中英雙語）。

---

Design a responsive **web app** (desktop-first, also works on tablet and mobile). It is an **interactive multi-screen showcase / dashboard** for a master's thesis.

**Product:** "對抗式自進化視覺化系統 (Adversarial Self-Evolving Visualization)" — a research system where AI agents play a red-vs-blue adversarial game so the AI learns to **detect and avoid misleading data charts**. The site presents the results and the research journey as an explorable, tool-like dashboard.

**Audience:** thesis committee, ML researchers, and portfolio viewers. Tone: polished, modern, data-driven, credible — academic but well-designed. You have full freedom over the exact visual style (colors, typography, textures); just keep it cohesive and consistent across every screen.

**Bilingual:** the app is **Traditional Chinese (default) + English**, with a **language toggle in the top-right** (a compact pill showing "中 / EN"). In this mockup, show the Traditional Chinese content (English shown in parentheses for reference).

## Global navigation (persistent on every screen)
A sticky top navigation bar:
- Left: a small wordmark "ADVIZ" with a one-line subtitle underneath.
- Center: **9 navigation items** (the current one highlighted with its screen accent color):
  1. 總覽 (Overview)
  2. 圖會說謊 (Charts that lie)
  3. Critic 評分台 (Critic bench)
  4. 紅藍軍備競賽 (Arms race)
  5. 玻璃天花板 (Glass ceiling)
  6. 社群 Bug (Community bug)
  7. 突破鏈 (Breakthroughs)
  8. Critic 教生成器 (Critic teaches generator)
  9. 結語 (Conclusion)
- Right: the **language toggle (中 / EN)** + two small link buttons "GitHub" and "論文 PDF (Thesis PDF)".

On tablet/mobile the center nav collapses into a hamburger / dropdown menu.

## Per-screen accent system
Each of the 9 screens shares the SAME base design system but has its **own accent color** so screens feel distinct as the user navigates. Choose a cohesive palette where these screens read as: motivation = a blue, "charts that lie" = a cyan, methods/critic = a teal-green, "glass ceiling / wall" = a red, breakthroughs = an amber/orange, "critic teaches generator" = a green, bug = a purple. Pick the exact hues yourself; just keep them harmonious.

## Reusable components to design (used across all screens — design them once, consistently)
1. **Data stat card** — a large headline number + a short caption below. (e.g. big "0.8328" with caption underneath). These appear in rows of 3–4.
2. **Section header** — a small uppercase "kicker" chip (in the screen's accent color) + a big title + a one-paragraph lead text.
3. **Honest-vs-Misleading comparison** — two charts (or cards) side by side, one tagged with a green "誠實 (Honest)" label, the other a red "誤導 (Misleading)" label.
4. **Verdict pill** — a small rounded pill: red = "判為誤導 (flagged)", green = "判為誠實 (passed)".
5. **Caveat / 但書 box** — a visually distinct note box (different from normal cards) for honesty caveats, e.g. a left accent border + subtle background.
6. **Takeaway bar** — a full-width highlighted strip at the bottom of a screen containing one bold "key takeaway" sentence.
7. **Live status indicator** — a small dot + label that can read "Live ✓" (green dot) or "Static gallery (靜態畫廊)" (amber dot).
8. **Footer** — a thin footer with one line: "所有數字皆取自專案 eval 產物，未經美化。(All figures are real eval outputs, unedited.)" + GitHub / Thesis PDF links.

Charts and chart images throughout the app are **placeholders** (use neutral placeholder chart graphics / framed boxes labeled as charts) — real data visualizations get wired in later.

## Also design Screen ① — 總覽 (Overview / Hero) in this same style
This is the landing screen.
- Section header:
  - kicker: "碩士論文 · 互動式成果展示 (Master's thesis · interactive results showcase)"
  - title (large, hero): "對抗式自進化視覺化系統"
  - subtitle: "紅藍對抗訓練 · 讓 AI 產生高品質、不誤導的視覺化 (Red–Blue adversarial training for honest, high-quality charts)"
  - lead sentence (prominent): "對抗訓練煉出來的 Critic（誤導鑑識官），能因果性地教會 AI 生成器不畫誤導圖。(An adversarially-trained Critic causally teaches a generator to stop drawing misleading charts.)"
- A row of **4 Data stat cards** (use these exact numbers and captions):
  - **0.8328** — 最終 Critic 在 Misviz 外部基準 Balanced Accuracy（目標 0.65，超標 18pp）
  - **0.971** — 複雜版面「誠實 vs 誤導」AUC
  - **5.3%** — 真實誠實圖誤報率（原本 58.7%）
  - **0.349 / 0.506** — Critic 開 / 關 兩臂的終點誤導機率（因果驗證）
- An optional hero background or side visual evoking "red vs blue adversarial" — your design call.
- A subtle "往下捲動探索 / scroll to explore" cue, plus the global nav making the other 8 screens reachable.

Deliver: the App Shell (nav + language toggle + footer) and the Overview screen, as a cohesive design system that the other 8 screens will reuse.
