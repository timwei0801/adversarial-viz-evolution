# Stitch Prompt 6 — Screen ⑦ 突破鏈 (Breakthrough chain)

> 用法：同一個 Stitch 專案貼下面分隔線以下整段，生成第⑦頁。沿用已定版的設計系統。

---

Design **Screen ⑦ — "突破鏈：從 0.46 到 0.83 (Breakthrough chain)"** for the same dashboard.

**Reuse the established design system** (light paper/journal aesthetic, Inter + JetBrains Mono, same nav/footer). **Accent color = the amber/orange (breakthrough chapter).** Bilingual: Traditional Chinese primary + lighter English in parentheses.

## Section header
- kicker: "突破 (Breakthroughs)"
- title: "突破鏈：每一步治好一個根因 (Each step fixes one root cause)"
- lead: "不是把 RL 調得更好，而是把每一次失敗的原因挖到底、逐一治好。(Not by tuning RL harder — by digging each failure to its root and fixing them one by one.)"

## Main visual — "階梯長條圖 (Staircase bar chart)"
A panel with a placeholder **ascending staircase bar chart**: y-axis = Misviz 外部基準 Balanced Accuracy (range 0.40–0.90). Four ascending bars, each labeled in JetBrains Mono, with a **green dashed line at 0.65** labeled "論文目標 (target)":
1. **0.46** — RL 玻璃天花板 (RL glass ceiling, v17–v22)
2. **0.5731** — 雙格式 SFT (dual-format SFT, v24f)
3. **0.8120** — 11 規則 linter 融合 (11-rule linter fusion)
4. **0.8328** — Vision-LoRA critic 融合 (final critic) ⭐
Caption: 目標 0.65 → 最終 0.8328，超標 18pp。

## Four "突破卡 (breakthrough cards)" — a 2×2 grid; each card = 根因 → 解法 → 數字
1. **① 雙格式 SFT (Dual-format SFT) → 0.5731**
   - 根因：訓練與評估用不同 prompt schema → SFT 學的格式評估時接不上 → 崩成沉默吸子。
   - 解法：每筆標註資料同時以兩種管線格式各發一份訓練。
   - 數字：Misviz BalAcc 0.5731；操作點 TPR 0.44 / FPR 0.29；Youden J 首次明確為正 (+0.146)。13 個模型裡第一個既不過度警報、也不沉默的。
2. **② 11 規則 Linter × 學習式 Critic 融合 (Fusion) → 0.8120**
   - 根因：可程式化驗證的誤導（截斷軸、反轉軸、雙軸尺度、log 軸誤用）不需要學。
   - 解法：規則抓得到的交給 11 條 linter，抓不到的（語意框架、脈絡省略）交給學習式 critic，再校準融合。
   - 數字：融合 0.8120 / J +0.624；11 規則中 **10 條 precision = 100%**。
3. **③ 解凍視覺塔 Vision-LoRA → 0.8328**
   - 根因：視覺編碼器凍結 → 分類頭隔著看不清楚的表徵（凍結天花板 AUC 卡 0.776）。
   - 解法：LoRA 微調視覺塔 + warm-start 分類頭。
   - 數字：模型單獨 best-Youden 0.7037 → 0.7223、AUC 0.776 → 0.801；融合後 **0.8328 / J +0.666**。
4. **④ Stage 1：複雜版面 + 負例注入 → AUC 0.971 / FPR 0.053**
   - 根因：類別失衡（只看過攻擊圖）＋ 複雜版面。
   - 解法：成對的複雜版面誠實/誤導資料重訓 + 把真實誠實圖當負例注入。
   - 數字：複雜版面 AUC **0.971**；真實圖誤報率 0.587 → **0.053**。
(Use the breakthrough accent for card numbering; numbers in JetBrains Mono.)

## Takeaway bar (bottom)
"每一步都對應第四章的一個根因：SFT 治二元崩潰、linter 治泛化、vision-LoRA 治表徵、Stage 1 治類別失衡。(Each step maps to one Chapter-4 root cause.)"

## Responsive
On tablet/mobile, the staircase chart stays full-width; the 2×2 breakthrough cards become 1 column.

Deliver consistent with the established design system.
