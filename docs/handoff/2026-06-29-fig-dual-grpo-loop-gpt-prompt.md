# 圖 3-X：Dual-GRPO 單一 Epoch 訓練流程圖 — 生圖 Prompt

> 對應論文佔位：`thesis-latex/chapters/06e-ch3-dualgrpo.tex` 的 `\label{fig:dual-grpo-loop}`
> 生圖後請將 `\fbox{\parbox{...}}` placeholder 換成 `\includegraphics`。
> 風格須對齊既有 fig:eval-pipeline（深墨藍 + 墨綠學術配色、圓角方框、細線箭頭）。

## 重點（務必符合論文實情，勿生成「雙邊都跑 GRPO」的誤導圖）

本框架是**非對稱**的：Red 跑 GRPO（強化學習對抗），Blue 走 BCE 監督式更新。圖中絕不能把兩端畫成對稱的 GRPO。

## English prompt (for GPT-image / nano-banana)

```
A clean academic flowchart diagram illustrating one training epoch of an
asymmetric red-blue adversarial loop, horizontal left-to-right cyclic layout,
white background, rounded rectangle nodes, thin arrow connectors, scholarly
color palette (deep ink-blue and ink-green accents, soft cool gray).

The cycle has these stages connected by arrows in a loop:

1. "Red Stage (GRPO)" — a red-tinted box labeled "Red Agent · GRPO policy update
   · group size 8 · 5 prompts/step". Below it a small note "adversarial RL exploration".
2. arrow to "RedComboPipeline → render chart" — a gray box showing a small bar-chart icon.
3. arrow to "Classifier Head scoring" — a blue-tinted box labeled "frozen VL-7B encoder
   → MLP head → confidence". Note "continuous confidence (no bimodal collapse)".
4. arrow to "Blue Stage (BCE supervised)" — a blue-tinted box labeled "Blue Agent ·
   binary cross-entropy update · anchor with normal charts". IMPORTANT: this stage is
   supervised, NOT reinforcement learning — visually distinguish it from the Red GRPO stage.
5. arrow to "Adapter swap & metric aggregation" — a green-tinted box.
6. a curved arrow looping back from stage 5 to stage 1, labeled "next epoch".

Emphasize the ASYMMETRY: Red side = generative adversarial (RL/GRPO),
Blue side = discriminative supervised (BCE). Use a subtle red/blue color coding
to make the two roles distinct. Minimalist, publication-quality, no photorealism,
no clutter, Traditional-Chinese-thesis friendly (labels can be in English).
```

## 中文標註版（若要中文圖）

節點文字可改為：紅方階段（GRPO 對抗）→ RedComboPipeline 渲染圖表 →
分類頭評分（凍結編碼器，連續信心度）→ 藍方階段（BCE 監督更新，混入正常圖錨點）→
適配器抽換與指標聚合 →（迴圈箭頭）下一 Epoch。

## 置換方式（生圖完成後）

1. 圖檔存成 `thesis-latex/figures/fig3-dual-grpo-loop.png`
2. 把 06e 的 `\fbox{\parbox[c]...}` 整塊換成：
   `\includegraphics[width=0.85\textwidth]{figures/fig3-dual-grpo-loop.png}`
3. caption 與 `\label{fig:dual-grpo-loop}` 保留不動。
