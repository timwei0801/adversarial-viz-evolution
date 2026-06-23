# Stitch Prompt 2 — Screen ② 圖會說謊 (Charts that lie)

> 用法：在同一個 Stitch 專案裡貼下面分隔線以下整段，生成第②頁。沿用已定版的設計系統。

---

Design **Screen ② — "圖會說謊 (Charts that lie)"** for the same multi-screen research dashboard.

**Reuse the established design system** (the light "paper/journal" academic aesthetic: off-white `#F8FAFC` surfaces, white cards with 1px slate borders and no heavy shadows, slate-gray text hierarchy, **Inter** for text + **JetBrains Mono** for numbers, soft 4px corners, fully-rounded pills, the same sticky top navigation, language toggle, and footer). **This screen's accent color is the cyan.** Bilingual: Traditional Chinese primary + smaller/lighter English in parentheses.

## Section header
- kicker: "研究動機 (Motivation)"
- title: "數據沒造假，圖卻在說謊 (The data is honest — the chart lies)"
- lead: "誤導是『渲染層的選擇』，不是資料層的造假。所以偵測器必須『看圖』，光驗數據抓不到。(Misleadingness is a rendering choice, not data fabrication — so a detector must look at the pixels, not just the numbers.)"

## Main interactive demo — "截斷軸滑桿 (Truncated-axis slider)" — the hero of this screen
A wide panel containing, side by side:
- **Left (≈70%):** a bar chart of six quarterly values (Q1–Q6: 101, 102, 103, 105, 106, 107) — use a placeholder bar chart.
- **Right (≈30%):** a vertical control column with:
  - a **slider** labeled "Y 軸起點 (Y-axis baseline)" ranging from 0 to 101,
  - a live read-out of the current baseline,
  - a one-line **dynamic caption** that changes meaning with the slider.
- Below the chart, a **two-state caption strip** (design BOTH states so the interaction is clear):
  - baseline = 0: "誠實版：六季 101→107，看起來持平微漲。(Honest: 101→107 over six quarters — basically flat.)"
  - baseline = 101: "攻擊版 (truncated_axis)：同一筆數據，Q1 看似幾乎為 0、Q6 看似暴漲數十倍。(Attacked: same data — Q1 looks near-zero, Q6 looks like a massive spike.)"
- A small red **"truncated_axis"** mono tag appears on the attacked state.

(The slider redraw is wired later; here design the static appearance of both endpoints.)

## Second example — context omission (a Honest-vs-Misleading comparison frame)
Use the reusable comparison component: two charts side by side with a central "VS" divider.
- Left, green "誠實 (Honest)" tag: a full time series that rises then falls.
- Right, red "誤導 (Misleading)" tag + mono "context_omission": the SAME series but only the first half is plotted, so the downtrend is cut off and it looks like steady growth.
- caption: "只畫前半段，跌勢被裁掉 —— 一字未改，結論卻相反。(Plot only the first half — the decline vanishes; not one datum changed, the conclusion flips.)"

## A small "為什麼難 (Why it's hard)" row — 3 compact cards
1. **人眼難辨 (Humans struggle):** 視覺系統靠相對位置/面積讀圖，截斷軸正利用這種捷思。
2. **機器也弱 (Machines too):** 7B 視覺模型只有約 40% 準確率；合成訓練→真實測試掉 56pp。
3. **生成端無守門 (No gatekeeper):** LLM 只對使用者要求負責，沒有訊號告訴它「這樣畫會誤導」。
(Each card: a bold Chinese headline + a one-line English subtitle.)

## Takeaway bar (bottom, high-contrast slate strip)
"誤導是渲染層的選擇，不是資料造假 —— 這就是為什麼偵測器必須看圖。(Misleadingness lives in the rendering, not the data — which is why the detector must see the chart.)"

## Responsive
On tablet/mobile, the slider demo stacks (chart above, controls below); the comparison frame becomes vertical; the 3 cards become 1 column.

Deliver consistent with the established design system; design both slider endpoint states so the core interaction reads clearly.
