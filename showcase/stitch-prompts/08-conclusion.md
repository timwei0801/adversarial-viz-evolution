# Stitch Prompt 8 — Screen ⑨ 結語 (Conclusion)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第⑨頁。沿用已定版的設計系統。
> 限制清單必須照實保留，不可刪掉讓結果看起來更漂亮。

---

Design **Screen ⑨ — "結語 (Conclusion)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, Inter + JetBrains Mono, same nav/footer). **Accent color = a deep blue (closing chapter).** Bilingual: Traditional Chinese primary + lighter English in parentheses.

## Section header
- kicker: "結論 (Conclusion)"
- title: "對抗訓練煉出的 Critic，真的能教會 AI 不畫誤導圖 (It really teaches the AI)"
- lead: "RQ1 達成（0.8328 ≥ 0.65）；RQ2 在 pilot 規模成立，full run 驗證中、初步方向一致。(RQ1 met; RQ2 holds at pilot scale, full run in progress and consistent.)"

## "貢獻總結 (Contributions)" — a 5-row table
Columns: # | 貢獻 (Contribution) | 證據 (Evidence). Numbers in JetBrains Mono.
1. 第一個「對抗練 Critic → 回灌生成器」閉環系統，ablation 因果驗證 | ON 0.349 vs OFF 0.506 方向相反；full run held-out ON −0.143 vs OFF −0.032 (live)
2. 混合偵測器：11 規則 linter × vision-LoRA critic 融合 | Misviz BalAcc 0.8328 / J +0.666；複雜圖 AUC 0.971；真實圖 FPR 0.053
3. 社群級 bug 發現：transformers 靜默 generation-config 覆蓋 → GRPO 近-greedy | TRL #5783（+ transformers #42762）；4 行修復
4. 系統性負結果：7B RL stack 失效邊界、兩吸子結構、機制≠任務增益、渲染器偽影 | 25+ 版本、12 次外部評測、3-seed 全程記錄
5. 可重現研究工法：28 型攻擊 action space、預登記 GATE、盲評協議 | repo 內 60+ 分析文件

## "限制與未來 (Limitations & future work)" — two columns side by side
**限制 (Limitations) — 照實列，不可刪 (list honestly, do not trim):**
- Phase 2 目前是 pilot 規模證據（full run 在跑）
- 7B 單一模型家族
- 語意框架類誤導（圖文不一致）仍最弱
- 合成↔真實 gap 收窄但未消除
- 尚無人類受試者評估

**未來 (Future):**
- 近期：full run GATE 判定寫入論文主結果
- 中期：人類評估、多渲染器訓練
- 長期：把「誠實守門員」做成生成式 BI 工具標配元件

(Render the limitations column in the caveat-box style to signal honesty.)

## Closing quote (a large, centered pull-quote block — the emotional landing)
"這個研究最初的賭注是：對抗訓練能不能煉出一個看得懂誤導的 AI？六個月的答案是：能 —— 但不是靠把 RL 調得更好，而是靠把每一次失敗的原因挖到底。(The bet was whether adversarial training could forge an AI that understands misleadingness. After six months: yes — not by tuning RL harder, but by digging every failure to its root.)"

## Three closing Data stat cards (a final row)
- **0.8328** — 最終 Critic Misviz BalAcc
- **0.349 vs 0.506** — Phase 2 critic 開/關 終點 P(mis)
- **−0.143** — full run ON 臂 held-out 變化 (live)

## A small "Q&A 備詢 (appendix)" line
"備詢：28 型攻擊分類細目、bug 時間線、v22 全介入明細、full run 即時狀態、60+ 分析文件。(On request: attack taxonomy, bug timeline, full v22 ablation, live full-run status, 60+ analysis docs.)"

## Responsive
On tablet/mobile, the contributions table scrolls horizontally if needed; the limitations/future columns stack; the closing stat cards become 1 column.

Deliver consistent with the established design system; keep the limitations list intact and honest.
