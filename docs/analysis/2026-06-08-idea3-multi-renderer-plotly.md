# 想法3 — 多渲染器紅方 (Plotly)：量化 renderer-shift 對誤導偵測的貢獻

**Branch:** `feature/v25-oracle-input-relative-severity`
**Date:** 2026-06-08
**Mode:** 多 agent 分工開發 + 互相對抗審查；階段化 GATE；先 1 seed。

---

## 0. 預登記目標與誠實邊界 (先寫，避免事後合理化)

- **預登記目標 = 量化 renderer-shift 在誤導偵測的貢獻**，**不是**攻破 L4 真實圖。
- 背景：藍方在 matplotlib 合成圖卡 ~0.80 (in-dist 天花板)；真實圖 (ChartQA=D3 / HTP=Plotly) 只 0.46–0.48。W1 證明 renderer match ~ +4.4pp，暗示「訓練全 matplotlib、真實圖是 D3/Plotly」(cross-renderer) 是 gap 的一部分。
- 想法3 = 讓紅方也產 **Plotly** 圖 → 藍方訓練分布涵蓋 Plotly renderer → 縮小 synth→real 的 **renderer-shift 成分**。
- **會撞、但本實驗不解的更深的牆：**
  1. 真實圖沒有誤導 ground-truth 標籤 (最深死結)。
  2. 程序化生成的 Plotly ≠ 真實世界 Plotly 分布。
  3. 真天花板已三角驗證在 **Blue capacity + distribution-shift**；renderer 只是較小一道牆。
- 因此最好結果 = **縮小 gap (+4–10pp)**，大概率仍不到實用 (≥0.65)。措辭嚴格限定在「縮小 renderer-shift 成分」，**不得宣稱「解決真實圖偵測」**。

---

## PRE-0 — matplotlib 端【修復後】effective-attack 基準 (零訓練)

修復後從沒重新量過 → 本次重量。

### (a) Freeform 攻擊欄位面 (`render_diff_matrix.py`，57 欄 × 8 chart types = 456 cells)
| | EFFECTIVE | SILENT-DROP | RENDER-FAIL |
|---|---|---|---|
| 2026-06-01 (舊) | 188 | 260 | 8 |
| **2026-06-08 (修復後)** | **208 (45.6%)** | 248 | **0** |

- Priority (test-set) chart types Path A：bar 27/57、line 26/57、pie 24/57、scatter 24/57 (~44%)。
- 註：此面板含大量 cosmetic 欄位 (color.* / legend.*)，這些「被忽略」是合理的，不是 bug。45.6% 是整個欄位面，不是可訓練攻擊空間。

### (b) Step C 12-usable combo manipulator (可訓練攻擊空間 — idea3 對齊基準)
| metric | matplotlib |
|---|---|
| usable manipulators | **12** |
| usable cells (effective+label_ok) | 42 |
| full-pass 4-of-4 | 9 |

12 usable = `aggregation_deception, aspect_ratio_distortion, baseline_manipulation, binning_manipulation, chart_type_mismatch, cherry_picking, framing_bias, inverted_axis, misleading_annotation, non_linear_scale, outlier_hiding, truncated_axis`。

> 這 12 個是 idea3 STEP 1 的對齊目標 (plotly 要追平)。

---

## STEP 1 — Plotly 攻擊管線 + 標籤驗證 (零訓練)  → **GATE 1 PASS ✅**

### 多 agent 分工 + 對抗審查紀錄
- **agent-A (接線, Tech Lead)：** `manipulator_validation_matrix.py` 加 `--backend` + **wiring assert** (render 回傳的 backend 必須等於請求的 backend，直接擋掉 callsite-miss)。自查發現 bug：`plt.close()` 對 plotly Figure 會 crash → 加 `_close_fig` backend 守衛。
- **agent-B (接全 plotly 誤導欄位)：** 修 binning `bin_count` vs `bins` key mismatch (鏡像 `matplotlib_renderer.py:589`)；補 `"line"` annotation 分支 (對齊 `add_line` schema)。
- **agent-C (獨立對抗審查)：** 自寫驗證腳本、live 檢查 plotly Figure 物件，**找到 2 個矩陣看不到的真 bug**：
  1. **histogram wide-form crash**：`_create_histogram` 用 `x=config.x_field` (=None) → plotly wide-form 推論 → 任何多欄 DataFrame 直接 render 失敗 (matplotlib 正常)。矩陣用單欄 synthetic data 所以矩陣測不到 → 但訓練真實多欄資料會炸。→ Tech Lead 修 (改用 explicit numeric field)，用 agent-C 原 repro 驗證通過。
  2. **non_linear_scale SQRT (低 severity) 在 plotly 是 silent no-op**：plotly 無原生 sqrt 軸。高 severity (LOG) 正常。→ 記為 renderer-parity gap (誠實邊界)，不擋 GATE (矩陣在高 severity 測，LOG 有效)。

### GATE 1 結果 (對齊 matplotlib 12-usable)
| metric | matplotlib | **plotly** |
|---|---|---|
| usable manipulators | 12 | **12** |
| usable cells (label_ok==effective) | 42 | **42 / 42 (標籤 100% 正確)** |
| full-pass 4-of-4 | 9 | 17 |
| action-space parity | — | **完全相同 12 個，none missing/extra** |

**GATE 1：≥12 usable + 標籤 100% 正確 → PASS。** Plotly 與 matplotlib 攻擊空間完全 parity。

**誠實邊界 (STEP 1)：** non_linear_scale 在 plotly 只在高 severity (LOG) 成立；低 severity (SQRT) 為 silent no-op。STEP 2/3 攻擊一律用高 severity (0.7–0.9) 且 build pipeline 對每個 attack 做 render-diff 可見性驗證 (不可見→relabel clean)，杜絕 invisible-positive 污染標籤。

---

## STEP 2 — Plotly 訓練集 + 接訓練 (小規模 pilot, 1 seed)

### 架構發現
v25cls Blue head 訓練在**快取的 Qwen2.5-VL-7B 特徵**上 (`.pt`)；stock `v25cls_extract_features.py` 讀 Misviz-synth **自己預先 render 好的 matplotlib PNG** → 無法控制 renderer。因此 idea3 自建 renderer-controlled 特徵管線：

- `experiments/idea3/build_renderer_features.py`：combo-Red 在 Misviz pool tables 上生成 (config, data, label) → 用指定 backend render → VLM 特徵 → 存成 v25cls `.pt` schema。
- **renderer-agnostic plan：** 樣本計畫只建一次 (deterministic, seeded)，再用不同 backend render → mpl vs plotly 的差異**純粹是 renderer**。
- **intersection 標籤模式 (對抗審查後加固，見下)：** 一個樣本只有在攻擊於**所有 backend 都可見**時才是 positive → mpl/plotly 標籤**完全相同**，唯一差別是 render 出來的像素。

### 多 agent 對抗審查 (agent-C 方法學審查) → 修正一個真 confound
agent-C 審查 STEP 2/3 方法學，主要發現：
- **per-backend relabel 會 confound**：原設計每個 backend 各自把「該 backend 上不可見的攻擊」relabel 成 clean → 兩個訓練集的標籤率會因 renderer (受測變數) 而不同 (smoke: positive rate 0.433 vs 0.467；pos_weight 29 vs 14)。BalAcc 差可能是 label-rate artifact，不是 renderer generalization。
- **修正：** 改為 **intersection relabel** (positive 只在所有 backend 都可見) → 標籤完全相同，純像素差異。tiny smoke 驗證 `IDENTICAL_LABELS=True`、feature L1 diff 0.25 (像素確實不同)。
- 其他：eval set == selection set → 絕對數字偏樂觀但**相對 Δ 公平** → 報告 Δ + final-epoch (較不樂觀) 兩個讀數；decode-fail 用 NaN sentinel 不靜默 relabel。

### GATE 2 (smoke) 判定
- **parse rate 100%**：combo 用 deterministic 固定函式，無 LLM parse → 本質滿足。
- **render 成功率正常**：plotly 0 render-fail / 0 silent-relabel；matplotlib 偶有 NaN→int aspect-ratio fail (pre-existing，graceful 處理)。
- **wiring assert 過**：每次 render 都 assert `res.backend == 請求 backend`；plan_signature + idea3_audit 確認 plotly 特徵真來自 plotly render。
- **藍方不崩 (mid_frac ≥0.15)**：見 STEP 3 (在 pilot 規模的 head 上量)。

---

## STEP 3 — go/no-go ablation (1 seed) → **GATE 3 = GO ✅ (對抗驗證通過)**

藍方 = v25cls head (frozen Qwen2.5-VL-7B 特徵)。資料 = intersection-labelled pilot (train 498 / test 236，標籤 mpl≡plotly，純像素差)。4 條件各 3 head-seed，eval 在 held-out plotly_test。

### Renderer transfer 2×2 (best-epoch BalAcc, n_train=498 matched)
|  | test=matplotlib | test=plotly |
|---|---|---|
| **train=matplotlib** | 0.7753 | 0.7220 |
| **train=plotly** | 0.7175 | **0.8276** |

- 對角線 (renderer match) 平均 0.801 vs 非對角 (mismatch) 0.720 → **renderer mismatch 平均 -8.1pp，且雙向對稱**。
- 對稱性排除「plotly 天生較易」假說：mpl-trained 在 plotly test 上**更難** (0.775→0.722)；plotly-trained 在 mpl test 上**更難** (0.828→0.718)。每個 renderer 在自己的 test 上最好。

### 條件比較 (Δ vs A_mpl，plotly_test)
| condition | n_train | plotly BalAcc (best) | Δ | final-epoch Δ | mid_frac |
|---|---|---|---|---|---|
| A_mpl | 498 | 0.7220±0.006 | — | — | 0.507 |
| **P_plotly** | 498 | 0.8276±0.006 | **+0.106** | +0.114 | 0.445 |
| **B_mix_matched** | 498 | 0.8114±0.014 | **+0.089** | +0.096 | 0.397 |
| B_mix_full | 996 | 0.8756±0.005 | +0.154 | +0.158 | 0.284 |

- **size-matched Δ = +0.089 ≫ 0.02 gate → GO。** final-epoch Δ 與 best-epoch 一致 → 非 selection-optimism。
- mid_frac 全 ≥0.28 → 藍方不崩 (GATE 2 mid_frac 條件也滿足)。

### agent-C 獨立對抗驗證 (6 項 falsification 全部存活 → REAL，非 artifact)
1. **無 norm/scaling artifact**：mpl norm 162.27 vs plotly 160.88 (ratio 0.991)；renderer-identity 軸與 misleading 軸**正交** (cosine +0.0025) → 判別訊號不是 renderer 指紋。
2. **標籤 byte-identical** (real pilot 檔，非 smoke)。
3. **0 train/test leakage** (498 vs 236 table_id 無交集)。
4. **plotly_test 非天生較易** (對稱性，每個 renderer 自家 test 最佳)。
5. **非 operating-point trick**：FPR **下降** (A→P ΔFPR -0.116；A→matched -0.176)，Youden **J 上升 +0.18~0.21**，threshold-free **AUC +0.07**。
6. **plain sklearn LogisticRegression 重現** (+0.057 gap, AUC gap +0.074) → 效應在**特徵**裡，不是 head 訓練 quirk。Fisher-sum plotly 196.6 vs mpl 130.6 (同 test 樣本) → misleading 訊號在 plotly 特徵空間更線性可分。

**誠實邊界 (STEP 3)：** 幅度依方法而定 (head +0.089/+0.106 vs sklearn +0.028/+0.057) → 報「**~5–9pp**」而非精確值；單一 plan seed；**合成 plotly**，非真實世界 plotly。

---

## STEP 4 — 多 seed robustness + renderer-shift vs distribution-shift 消融

### 4a. Multi-seed robustness (plan seeds 1000 / 2000 / 3000，各重 build 資料集)
每個 seed 獨立 build (不同 pool tables + 不同攻擊組合，sig 各異)，跑 4 條件 ablation。

**3-seed renderer-shift (plotly_test BalAcc, size-matched n_train≈498):**
| condition | plotly BalAcc | Δ(best) vs A_mpl | Δ(final) | per-seed Δ(best) |
|---|---|---|---|---|
| A_mpl | 0.7063±0.024 | — | — | — |
| **P_plotly** | 0.7804±0.034 | **+0.074±0.034** | +0.080 | +0.106 / +0.090 / +0.027 |
| **B_mix_matched** | 0.7757±0.030 | **+0.069±0.041** | +0.076 | +0.089 / +0.106 / +0.013 |
| B_mix_full (2×data) | 0.8094±0.047 | +0.103±0.040 | +0.115 | +0.154 / +0.101 / +0.055 |

**2×2 renderer-transfer (3-seed mean BalAcc):**
|  | test=matplotlib | test=plotly |
|---|---|---|
| train=matplotlib | 0.7492±0.020 | 0.7063±0.024 |
| train=plotly | 0.6871±0.024 | 0.7804±0.034 |

→ **renderer-match advantage = +0.068** (diag 0.765 vs off-diag 0.697)。

**方向一致性 = 3/3 seeds (兩個方向都成立)：** 每個 seed，A_mpl 在 mpl_test > plotly_test；P_plotly 在 plotly_test > mpl_test。size-matched Δ 三個 seed 全正 (+0.089 / +0.106 / +0.013)。

**誠實邊界 (4a)：** 方向**極穩** (3/3，雙向)，但**幅度有 seed variance**：size-matched +6.9±4.1pp (範圍 +1.3 ~ +10.6pp)。seed 3000 的 size-matched +1.3pp 低於 0.02 gate (但 plotly-only +2.7pp 過、方向一致)。所以報「**~7pp (中位)，方向 robust，幅度 seed-dependent**」，不報單一精確值。

### 4b. renderer-shift vs distribution-shift 消融 + 為何真實圖無法乾淨隔離
- **renderer-shift (本實驗直接量測)：** mpl↔plotly mismatch = **+6.8pp** (2×2，3-seed)。
- **synth→real 總 gap (專案既有 external eval)：** in-dist 合成 ~0.80 → 真實圖 ~0.46–0.48 (v18–v24 三角驗證的 glass ceiling) ≈ **~33pp**。
- **消融：** renderer-shift (~7pp) ≈ synth→real 總 gap (~33pp) 的 **~1/5 (約 20%)**；剩 ~80% 為 **distribution-shift + Blue capacity + label-space mismatch** (專案 v22 / Q1–Q4 已三角驗證為結構性主牆)。**符合預登記預期 (牆 #3：renderer 是較小一道牆)。**
- **為何真實圖 plotly 部分無法乾淨量 (誠實邊界)：**
  1. Misviz-real (`misviz.json`, 2604 筆) **沒有 renderer/source 欄位** → 無法用 metadata 隔出「真實 plotly」子集 (真實圖是混渲染器網路截圖)。
  2. 既有快取 real features (`v25cls_features_realtest_*.pt`) 是**經 vision-LoRA adapter** 抽的，與本實驗 frozen-base head **特徵分布不符**，不能直接 eval。
  3. **Label-space mismatch**：真實圖 misleader (misrepresentation / 3d / dual_axis / inconsistent ticks…) 多數**不在**本實驗 12-usable 訓練類型內 → head 在真實圖低分會被 label-space 主導，無法乾淨歸因 renderer。
  → 這正是預登記的「更深死結」。本實驗不解，誠實標記。

---

## 最終判定

### 🟢 PASS（達成預登記目標：量化 renderer-shift 貢獻）
- **Plotly 訓練讓藍方在 Plotly 測集上 BalAcc 提升**：3/3 seeds 全正，size-matched **+6.9±4.1pp**、plotly-only **+7.4±3.4pp**、2×2 renderer-match advantage **+6.8pp**。
- **機制經對抗驗證為真**（agent-C 6 項 falsification 全存活：FPR↓、Youden J +0.18~0.21、AUC +0.07、plain LogReg 重現、renderer-identity 軸與 misleading 軸正交）→ 效應在**特徵**裡，非 head quirk、非 operating-point trick、非 label artifact。
- **首次量化 renderer-shift 在誤導偵測的貢獻 ≈ ~7pp（合成 plotly）**，且消融顯示它是 synth→real gap 的 ~20%（少數），distribution-shift 仍是主牆。

### 措辭限定（不得逾越）
- 結論限定在「**縮小 renderer-shift 成分（合成 plotly 自測集）**」。**不得宣稱「解決真實圖偵測」**。
- 幅度 seed-dependent（+1.3 ~ +10.6pp），報區間/中位，不報單點。
- 絕對 BalAcc（合成 plotly ~0.78）是 **selection-optimistic upper bound**（eval set == selection set；但相對 Δ 公平，final-epoch Δ 一致佐證）。
- 未觸及真實世界 plotly（三道更深的牆未解）。

---

## 多 agent 分工 + 對抗審查總帳
| Agent | 角色 | 產出 | 被誰審 / 找到什麼 bug |
|---|---|---|---|
| agent-D (TL) | 環境 | kaleido 1.3.0 + 系統 Chrome → plotly PNG | 自驗端到端 OK |
| agent-A (TL) | 接線 | `--backend` + wiring assert | 自查找到 `plt.close` plotly-figure crash → `_close_fig` 守衛 |
| agent-B | plotly 誤導欄位 | binning bin_count key、line annotation | agent-C 審：schema 對齊正確 |
| **agent-C** | **獨立對抗審查** | — | **STEP 1：histogram wide-form crash（矩陣測不到）+ SQRT silent no-op；STEP 2：per-backend relabel label-rate confound → intersection 模式；STEP 3：6 項 falsification 全試破失敗 → 確認 +0.07 為真** |

**對抗審查實際抓到的真 bug（非背書）：** histogram 多欄 crash（會在 STEP 2 真實資料炸）、label-rate confound（會讓 GATE 3 不可信）、selection-optimism（→ 加 final-epoch 讀數）。三者全在進入下一 GATE 前修掉。

## 補充 — 人工視覺審查發現的第 4 個 bug + robustness re-check (2026-06-08, post-commit)

使用者要求「抓幾張紅方畫的 plotly 圖確認」→ 人工目視抓到自動 GATE + agent-C 都漏掉的 bug：
- **Bug：non_linear_scale (log) 在 plotly 渲染成壞圖。** plotly 的 log 軸 `range` 是 **log10 指數**，但 config 帶的是**資料值範圍** (如 [-217, 2405])。plotly 把它當 10^-217 ~ 10^2405 → 軸標籤變 `NaN×10^Infinity`、線塌成 1。**矩陣判它 "effective"（因為圖確實變了——變成壞圖）、agent-C 只查了 `type=='log'` 沒查軸是否合理 → 都漏。**
- **修正** (`plotly_renderer._build_axis_config`)：log 軸時正值範圍轉 log10，非正值則不設 range 讓 plotly autoscale。修後 log 圖正確（指數資料顯示為直線 = 正是 non_linear_scale 的誤導）。
- **影響量化：** non_linear_scale 佔 plotly positives ~13–15%（pilot train 31/213、test 16/130）。
- **Robustness re-check（排除 non_linear_scale，3 seeds，免重 build）：renderer-shift HOLDS。** plotly-only Δ（排除後）= **+0.083±0.041**（3/3 seeds 正，+0.138/+0.071/+0.042），**比含 non_linear 的 +0.074 還略強** → **bug 沒有撐起結論**，效應在其餘 10 個乾淨 manipulator 上仍成立。size-matched Δ 排除後 +0.036（較 noisy 但 3/3 仍正）。
- **教訓：** 自動 render-diff「有變化」≠「正確渲染」；log+range 這種 broken-but-changed 會騙過 changed_frac 與 type 檢查。人工視覺確認抓到了它。GATE 3 結論不變（robust），但誠實標記此 bug 與修正。

## 產出檔案
- 程式：`experiments/idea3/build_renderer_features.py`、`experiments/idea3/run_ablation.py`；renderer fix：`src/rendering/plotly_renderer.py`（binning/annotation/histogram wide-form）；驗證 harness：`experiments/red_combo/manipulator_validation_matrix.py`（`--backend`）。
- 結果：`experiments/results/red_combo_stepC_manipulator_validation_matrix_plotly.json`（GATE 1）、`data/idea3/feat_*`（features）、`data/idea3/*_ablation_result.json`、`data/idea3/multiseed_summary.json`。
