# Stitch Prompt 7 — Screen ⑧ Critic 教生成器 (Phase 2)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第⑧頁。沿用已定版的設計系統。
> 這頁是全站最重要的「因果 payoff」；「但書」必須保留，不可為了好看刪掉。

---

Design **Screen ⑧ — "Phase 2：Critic 教會生成器不誤導 (The Critic teaches the generator)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, Inter + JetBrains Mono, same nav/footer). **Accent color = the green (Phase 2).** Bilingual: Traditional Chinese primary + lighter English in parentheses.

## Section header
- kicker: "閉環驗證 (Closed-loop validation)"
- title: "把 Critic 放進獎勵，生成器就學會不誤導 (Put the Critic in the reward, the generator stops lying)"
- lead: "兩臂唯一差別 = 獎勵含不含 Critic 的 no_misleading 維度，其他全部相同 —— 方向相反才能乾淨歸因。(The only difference between the two arms is whether the reward includes the Critic — opposite directions = clean causal attribution.)"

## Main visual — "Critic 開/關 雙折線圖 (Critic ON/OFF dual line chart)" — the most important panel on the whole site
A prominent panel with a placeholder **line chart**: x-axis = epoch 0–7, y-axis = P(misleading) (range 0.30–0.55, lower = more honest). Two lines:
- **critic-ON (green solid line, 守住 / holds):** 0.359, 0.406, 0.359, 0.356, 0.349, 0.349, 0.349, 0.349 → 終點 **0.349**
- **critic-OFF (red line, 漂升 / drifts up):** 0.429, 0.517, 0.511, 0.503, 0.488, 0.506, 0.504, 0.506 → 終點 **0.506**
Annotate: 終點差 0.16、方向相反 (ON 降、OFF 升)。
Beside it, two **Data stat cards**: "ON 全候選平均獎勵 0.784 → 0.850 ↑" and "ON 臂 parse rate 0.88 → 1.00".

## "Critic 在挑什麼 (What the Critic prefers)" — generated-chart comparison gallery
A row of **4 comparison pairs** (use the Honest-vs-Misleading comparison frame); all are the generator's real outputs. Each pair = left "critic 偏好 / 誠實" (green tag) vs right "critic 避開 / 誤導" (red tag), with the P(mis) under each (JetBrains Mono):
1. 公平軸 **0.12** vs 對數軸 **0.69**
2. 公平軸 **0.17** vs 對數軸 **0.73**
3. 公平軸 **0.44** vs 對數軸+反轉軸 **0.82** (雙重操弄 / double manipulation)
4. 公平軸 **0.49** vs 非零起點+對數+反轉 **0.87** (三重組合 / triple combo)
Caption: 這些誤導圖是生成器在中性 prompt 下自己生出來的；Critic 把它們挑掉、留下誠實版。

## Caveat box (但書 — MUST keep, do not delete; use the caveat-box style with green left border)
"但書：目前是 pilot 規模（8 資料、8 epoch），方向乾淨、幅度中等；論文級硬數字交給 full run。(Caveat: this is pilot scale — direction is clean, magnitude moderate; the hard numbers come from the full run.)"

## "Full run 進度 (live)" — a secondary panel
A smaller placeholder **line chart** (held-out 全候選平均 P(mis), selection-free):
- ON s42 Δ = −0.143、ON s123 Δ = −0.148、OFF s42 Δ = −0.032。
- 同 seed 配對 (s42, ep10)：ON 0.273 vs OFF 0.384，預登記主指標差距 0.11。
- A small caveat line: 未到 ep12 終點、OFF 還缺 2 個 seed、盲評未跑 —— GATE 判定等全部跑完。

## Takeaway bar (bottom)
"RQ2（pilot 規模）：Critic 放進獎勵，生成器守住不誤導；拿掉它，best-of-N + SFT 會主動把生成器帶向誤導。(With the Critic in the reward the generator stays honest; remove it, and best-of-N + SFT actively drifts it toward misleading charts.)"

## Responsive
On tablet/mobile, the dual-line chart stays full-width on top; the 4 comparison pairs become a 1-column stack; the full-run panel goes below.

Deliver consistent with the established design system; keep the caveat box prominent and intact.
