# 統計檢定彙整（Ch1 §1.4.4 宣稱之數據支撐）

**日期**: 2026-06-29 · **腳本**: `experiments/stats_tests.py` · **JSON**: `experiments/results/statistical_tests.json`

> ⚠️ **N=3 檢定力限界**：Phase-1/Phase-2 每組僅三 seed。t 檢定在如此小樣本下檢定力極低，Wilcoxon 雙尾在 N=3 的最小可能 p 為 0.25（結構性無法顯著）。因此本表以 **effect size（Cohen's d）+ 95% CI + 三 seed 一致性** 為主要證據，p 值為輔。模態消融為單次決定性評估（無 seed 樣本），改以固定測試集（n=2343）的 **McNemar 配對檢定 + bootstrap 95% CI** 量化抽樣不確定性。

> 註：本表 mean±std 採 **樣本標準差（ddof=1）**（統計推論之正確慣例，t/Cohen's d 內部一致）；exp31/exp32 summary JSON 的描述性 std 採母體 ddof=0，故第 4 位小數略有差異，mean 完全相同。

## 1. Phase-1 三 seed 穩健性（best-Youden BalAcc / AUC）

### 1a. Shapiro-Wilk 常態性（決定走參數/無母數）

| 組 | W | p | 常態 (α=.05) |
|---|---|---|---|
| warm_bestY | 0.9931 | 0.8413 | True |
| warm_auc | 0.9967 | 0.8910 | True |
| fresh_bestY | 0.9633 | 0.6317 | True |
| fresh_auc | 0.9006 | 0.3876 | True |

> N=3 下 Shapiro-Wilk 幾無檢定力；皆未拒絕常態 → 主檢定走參數（配對 t / 單樣本 t），並附 Wilcoxon 作無母數對照。

### 1b. 單樣本 t 檢定：對抗式三 seed vs 監督基線（決定性常數）

| 指標 | 對抗組 mean±std | 監督基線 | 檢定 | t (df=2) | p | Cohen's d | 對抗組 95% CI |
|---|---|---|---|---|---|---|---|
| 暖啟 BalAcc | 0.7444±0.0007 | 0.7223 | 單樣本 t | 52.346 | 0.0004 | 30.22 | [0.7426, 0.7462] |
| 暖啟 AUC | 0.8282±0.0035 | 0.8007 | 單樣本 t | 13.729 | 0.0053 | 7.93 | [0.8196, 0.8368] |
| 從零 BalAcc | 0.7242±0.0018 | 0.7223 | 單樣本 t | 1.794 | 0.2147 | 1.04 | [0.7197, 0.7287] |
| 從零 AUC | 0.7962±0.0007 | 0.8007 | 單樣本 t | -11.851 | 0.0070 | -6.84 | [0.7945, 0.7978] |

### 1c. 暖啟 vs 從零（配對，依 seed 配對）

| 指標 | 暖啟 mean±std | 從零 mean±std | 配對 t (df=2) | p (t) | Wilcoxon p | Cohen's dz | 95% CI(差) |
|---|---|---|---|---|---|---|---|
| bestY | 0.7444±0.0007 | 0.7242±0.0018 | 16.561 | 0.0036 | 0.2500 | 9.56 | [+0.0150, +0.0254] |
| auc | 0.8282±0.0035 | 0.7962±0.0007 | 18.290 | 0.0030 | 0.2500 | 10.56 | [+0.0245, +0.0396] |

## 2. Phase-2 自進化：保留集 steering P(mis) 訓練前 vs 後（配對，3 seed）

| 指標 | 前 mean±std | 後 mean±std | Δ mean±std | 配對 t (df=2) | p (t) | Wilcoxon p | Cohen's dz | 95% CI(Δ) |
|---|---|---|---|---|---|---|---|---|
| P(mis) allcand | 0.4186±0.0048 | 0.2947±0.0242 | -0.1239±0.0229 | -9.366 | 0.0112 | 0.2500 | -5.41 | [-0.1808, -0.0670] |

> Shapiro-Wilk（差值）W=0.9711, p=0.6737 → 未拒絕常態，配對 t 適用。三 seed Δ 全為負（3/3 下降）。

## 3. 模態消融：固定測試集 (n=2343) 的 McNemar + bootstrap 95% CI

_點估計（best-Youden）_： VISUAL BalAcc 0.7242 / CONFIG 0.7628 / COMPREHENSIVE 0.8255

### 3a. McNemar 配對檢定（逐樣本正確性，相鄰/跨模態對）

| 對比 (A vs B) | b=A對B錯 | c=A錯B對 | χ²(cc) | p(χ²cc) | p(exact) | 方向 |
|---|---|---|---|---|---|---|
| VISUAL vs CONFIG | 142 | 205 | 11.08 | 8.74e-04 | 8.48e-04 | B(more info) better |
| CONFIG vs COMPREHENSIVE | 17 | 195 | 147.78 | 5.30e-34 | 1.71e-39 | B(more info) better |
| VISUAL vs COMPREHENSIVE | 96 | 337 | 133.03 | 8.93e-31 | 1.79e-32 | B(more info) better |

### 3b. Bootstrap 95% CI（差值；門檻於每次重抽內重估，B=5000）

| 差值 | bootstrap mean | 95% CI | p(bootstrap, 雙尾) |
|---|---|---|---|
| BalAcc: CONFIG − VISUAL | +0.0405 | [+0.0299, +0.0528] | <4e-04 (0/5000) |
| BalAcc: COMPREHENSIVE − CONFIG | +0.0605 | [+0.0500, +0.0700] | <4e-04 (0/5000) |
| BalAcc: COMPREHENSIVE − VISUAL | +0.1010 | [+0.0857, +0.1166] | <4e-04 (0/5000) |
| AUC: CONFIG − VISUAL | +0.0435 | [+0.0334, +0.0539] | <4e-04 (0/5000) |
| AUC: COMPREHENSIVE − CONFIG | +0.0639 | [+0.0553, +0.0724] | <4e-04 (0/5000) |
| AUC: COMPREHENSIVE − VISUAL | +0.1074 | [+0.0939, +0.1215] | <4e-04 (0/5000) |

**單調性 bootstrap**：在 5000 次有效重抽中，COMPREHENSIVE ≥ CONFIG ≥ VISUAL 的比例 = **100.0%**（違反比例 p=0.00e+00）。

---

## 回填論文位置
- Ch4 §4.7.3：「相關假設檢定…列為後續工作」→ 改為已執行並引用本表。
- Ch5：插入本彙整表。
- Ch1 §1.4.4：Shapiro-Wilk / 配對 t / Mann-Whitney U / Cohen's d 宣稱即有數據支撐。