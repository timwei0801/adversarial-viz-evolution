# Stitch Prompt 5 — Screen ⑥ 社群 Bug (Community-level bug)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第⑥頁。沿用已定版的設計系統。

---

Design **Screen ⑥ — "社群級 Bug 發現 (A community-level bug discovery)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, Inter + JetBrains Mono, same nav/footer). **Accent color = the purple.** Bilingual: Traditional Chinese primary + lighter English in parentheses.

## Section header
- kicker: "撞牆與診斷 (The wall · diagnosis)"
- title: "一個讓六週訓練全在『近-greedy』取樣的靜默 Bug (The silent bug)"
- lead: "文獻說一定有效的多樣性方法全部沒反應 —— 這個反常本身就是線索。(Every diversity method the literature swears by did nothing — that anomaly was the clue.)"

## Main visual — "機制流程圖 (Mechanism flow)" — a vertical step diagram
A vertical flow of 5–6 connected nodes (each a small card with a down-arrow to the next), in the accent purple:
1. "我們設定 temperature = 1.0 (= 全域預設值) (We set temperature = 1.0, which equals the global default)"
2. "transformers ≥ 4.50 判定『使用者沒改』→ 靜默覆蓋 (judges 'user didn't change it' → silently overrides)"
3. "改成 Qwen-VL 內建值：temperature = 1e-6, top_k = 1 (= greedy) (replaced with Qwen's bundled near-greedy config)"
4. "GRPO 群組 8 條 rollout 幾乎相同 (the 8 group rollouts come out nearly identical)"
5. "群組內優勢歸零 → 任何多樣性方法都不可能生效 (within-group advantage → 0, so no diversity method can work)"
Render the final node in a red/error tone to mark the consequence.

## "修復前後 (Before → after)" table
A clean table; columns: 版本 (version) | 修復前 top-1 佔比 (before) | 修復後 (after) — lower = more diverse. Numbers in JetBrains Mono:
- v18 — 1.000 → 0.708
- v19a (+DAPO) — 1.000 → 0.800
- v19b (+GAPO) — 1.000 → 0.758
- v19d (全 stack / full stack) — 1.000 → **0.667** ⭐
Caption: 修復 = 4 行 patch（預設值各 bump 一個 ulp，使取樣不再 bit-equivalent）。修復後，2025 文獻 stack 方向上確實有效。

## Three small cards
1. **觸發線索 (The tell):** v19 文獻 stack 全數失效、Red top-1 攻擊組合佔比全程 = 1.00 不動 —— 太反常。
2. **回饋社群 (Gave back):** 完整 bug report → huggingface/trl issue **#5783**；事後查證為 transformers **#42762** 的獨立再發現（上游已修，但穩定版 TRL 0.24.x 用戶仍中招）。
3. **教訓 (Lesson):** 「文獻方法全部沒反應」本身就是訊號 —— 先懷疑底層管線，而不是自己的假設。
(Each: bold Chinese headline + one-line English subtitle. Render #2's issue numbers in mono.)

## Takeaway bar (bottom)
"當文獻保證有效的方法全部沒反應，先去查管線 —— 那次反常，挖出一個社群級的靜默 bug。(When methods that should work all go silent, audit the pipeline — that anomaly uncovered a community-level bug.)"

## Responsive
On tablet/mobile, the flow diagram stays vertical (it already is), the table scrolls horizontally if needed, the 3 cards become 1 column.

Deliver consistent with the established design system.
