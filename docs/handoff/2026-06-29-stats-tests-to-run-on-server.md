# 待上 Server 補跑：統計檢定（保留 Shapiro-Wilk / Cohen's d 字眼所需）

> 背景：使用者選擇「保留 Ch1 貢獻段的 Shapiro-Wilk / 配對 t / Mann-Whitney U / Cohen's d
> 統計檢定字眼」→ 那就必須真的把這些檢定做出來，才能讓宣稱站得住、不被口委反問。
> 本檔列出要跑什麼、用哪些資料、輸出什麼。**跑完有了 p 值/d 值後，回填 Ch4/Ch5，Ch1 宣稱即可保留。**

## ⚠️ 現況（為什麼非跑不可）

- Ch1 §1.4.4 貢獻段宣稱用了 Shapiro-Wilk + 配對 t / Mann-Whitney U + Cohen's d。
- 但目前所有實驗只報「三種子一致性（3/3 PASS）+ mean±std」，**沒有任何 p 值或效果量**。
- Ch4 §4.7.3 目前誠實寫成「假設檢定列為後續工作」——若 server 跑完統計，這句要改回「已做」。

## 要跑的檢定（資料都在 repo，無需重訓）

### 1. Phase 1 三種子穩健性（exp31 暖啟 vs exp32 從零 vs 監督基線）
- **資料來源**：
  - `experiments/results/exp31/exp31_3seed_summary.json`（暖啟三種子 AUC/bestY）
  - `experiments/results/exp32/exp32_summary.json`（從零三種子）
  - `external_eval_adversarial_vs_supervised.json` cells.B_synth（監督基線 0.8007/bestY 0.7223）
- **檢定**：
  - 對「暖啟三種子 BalAcc vs 監督基線」做單樣本 t 檢定（H0: 對抗=基線）→ 報 t, p, Cohen's d
  - 「暖啟 vs 從零」三種子配對比較 → 配對 t（若 Shapiro-Wilk 通過常態）或 Wilcoxon（不通過）
  - 先對每組三種子跑 Shapiro-Wilk 判常態性，決定走參數/無母數
- ⚠️ **N=3 的硬限制**：三種子 t 檢定 power 極低，p 值多半不顯著。
  誠實做法：報 effect size（Cohen's d）+ 95% CI 為主，p 值為輔，並在文中註明 N=3 的檢定力限制。

### 2. Phase 2 自進化（保留集誤導機率下降）
- **資料來源**：`docs/analysis/2026-06-12-phase2-armsrace-r3-confirm-3seed.md`
  （held-out steering P(mis) 0.4186±0.005 → 0.2947±0.024，Δ=−0.124±0.023，3/3 PASS）
- **檢定**：對三種子的「訓練前 vs 訓練後 P(mis)」做配對 t / Wilcoxon → 報 Δ, p, Cohen's d

### 3. 模態消融（VISUAL < CONFIG < COMPREHENSIVE 單調性）
- **資料來源**：`docs/analysis/2026-06-21-modality-ablation.md` + `modality_ablation_latest.json`
- **檢定**：三模態 BalAcc 是否單調顯著（若有 per-seed 或 bootstrap 樣本可做 McNemar / bootstrap CI）

## 輸出格式（回填論文用）

每個檢定輸出一行：`指標 | 組A mean±std | 組B mean±std | 檢定方法 | 統計量 | p | Cohen's d | 95% CI`
彙整成一張表，放進 Ch5（或 Ch4 §4.7.3 改為「已做」並引用該表）。

## 回填後要改的論文位置

- Ch4 §4.7.3「Phase 2 的可重現性表達」末句「相關假設檢定…列為後續工作」→ 改為已執行並引用結果表
- Ch5 補一張統計檢定彙整表
- Ch1 §1.4.4 貢獻段 Shapiro-Wilk/Cohen's d 宣稱即可保留（此時有數據支撐）

## 注意（誠實原則）

- N=3 下別硬吹 p<0.05；effect size + CI + 三種子一致性才是這個樣本量下誠實且有力的呈現。
- 若 server 跑完發現 p 值普遍不顯著，退路是：Ch1 改成「以效果量與三種子一致性表達」，
  仍比現在的空泛宣稱真實有力（此即先前討論的另一條路）。
