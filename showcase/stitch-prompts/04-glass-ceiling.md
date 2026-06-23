# Stitch Prompt 4 — Screen ⑤ 玻璃天花板 (Glass ceiling)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第⑤頁。沿用已定版的設計系統。
> 這頁是「負結果當貢獻講」，敘事要誠實、不美化。

---

Design **Screen ⑤ — "玻璃天花板與兩吸子 (Glass ceiling & the two attractors)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, Inter + JetBrains Mono, same nav/footer). **Accent color = the red (the "wall / negative result" chapter).** Bilingual: Traditional Chinese primary + lighter English in parentheses. The tone is an honest negative result presented as a research contribution — do not make it look like a win.

## Section header
- kicker: "撞牆與診斷 (The wall · diagnosis)"
- title: "玻璃天花板：內部全綠，真實世界比丟銅板還差 (The glass ceiling)"
- lead: "所有對抗訓練的內部指標一路改善，但第一次真實圖外部評測，10 個模型全部落在隨機附近。(Every internal adversarial metric improved — yet on the first external real-chart eval, all 10 models land near chance.)"

## Visual 1 — "外部基準長條圖 (External benchmark bar chart)" (a key panel)
A panel with a placeholder **bar chart**: y-axis = 外部基準 Balanced Accuracy (range 0.40–0.70), one bar per model version:
- v17 = 0.477, v18 = 0.469, v18(修 bug) = 0.448, v19d(全 stack) = 0.458, v20 = 0.500*, v21 = 0.500*
- Two horizontal reference lines: a **red dashed line at 0.50** labeled "隨機 = 丟銅板 (random)", and a **green dashed line at 0.65** labeled "論文目標 (target)".
- A footnote: "* = 常數預測器，無判別力 (constant predictor, no discrimination)."
- Caption highlighting: 10 個 adapter 橫跨所有方法全部落在 **0.42–0.49（mean 0.46 ± 0.025）**；Youden J 全部 ≤ 0；30-epoch 比 10-epoch 還略差。

## Visual 2 — "兩吸子散點圖 (Two-attractor scatter)" (the centerpiece)
A panel with a placeholder **scatter plot**: x-axis = FPR (誠實圖誤判率 / false-positive rate), y-axis = Recall, with a **diagonal dashed line** labeled "Youden J = 0 (隨機線 / random)".
- **Top-right red cluster** labeled "過度警報吸子 (over-flagger · RL 系)" around FPR 0.6–0.7, Recall 0.6–0.65.
- **Bottom-left blue cluster** labeled "沉默吸子 (silent · 資料介入系)" around FPR 0–0.03, Recall 0–0.02 — "什麼都說不誤導".
- **One green point above the diagonal** labeled "v24f — 首次脫離 (first escape)" at FPR 0.29, Recall 0.44.
- Caption: 12 個 adapter 全貼在 J=0 線上，介入只能換邊、不能離線 → 瓶頸是二元 policy 崩潰。

## Two "論文級發現 (paper-level finding)" cards (use the Caveat-box style, red left border)
1. **機制改善 ≠ 任務增益 (Mechanistic gain ≠ task-level gain):** 內部訓練動態的所有改善，都不保證外部任務有任何提升。
2. **兩吸子結構 (Two-attractor structure):** 過度警報 vs 沉默，兩個吸子都壓在 J=0 線上 —— 這給了「為什麼要改架構而非繼續調 RL」最硬的證據。

## A short honest quote block (pull-quote styling)
"我們做了一個在自己平行宇宙裡很會抓壞圖的 Blue，拿到真實世界它就抓不到了 —— 它從沒見過『大部分的圖其實是誠實的』。(We built a Blue that's great at catching bad charts in its own universe — and useless in the real one, because it never saw that most charts are honest.)"

## Takeaway bar (bottom)
"內部對抗指標全綠的系統，在真實世界可能比丟銅板還差。(A system green on every internal metric can still be worse than a coin flip in the real world.)"

## Responsive
On tablet/mobile, the two chart panels stack vertically; the finding cards and quote go single-column.

Deliver consistent with the established design system; keep the honest, non-celebratory tone.
