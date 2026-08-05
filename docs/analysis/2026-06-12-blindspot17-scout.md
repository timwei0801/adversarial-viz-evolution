# 17 類盲區小批驗證 — 可行性地圖（全量重訓前探路）

**日期**: 2026-06-12 · **定位**: 偵察（每類 12 對小批，非全量訓練）· 承接 223a3c9 handoff
**產出**: `data/blindspot17/`（408 張 + manifest）· `outputs/blindspot17/`（critic_scores / judge_scores / feasibility_map）· 報告 `docs/handoff/2026-06-12-blindspot17-scout-report.html` · 工具 `experiments/blindspot17/`

## 結論一句話

**17 類不能一鍋全補**：✅ 6 類可直接納入全量重訓、🟡 3 類可補但有附帶條件、❌ 8 類卡住 —— 卡住的根因不是「生不出」（17/17 都生出來了），而是 **(a) 文字層誤導 critic 結構性看不見、(b) 刪除型攻擊讓 critic 反而更不懷疑、(c) 2 類有渲染器混淆待重測**。低於預登記 GATE（✅+🟡 ≥ 12 才值得無腦全補），建議分批 + 重新圈定範圍。

## 方法（預登記於 build_report.py docstring）

- **Q1 生得出嗎**：10 類走真 manipulator + 生產 renderer 可見性檢查（重跑 Step C 驗證）；生產 renderer 不讀的欄位用最小 shim 渲染（shim 行數 = renderer 修復工程量估計）；6 類全新寫最小可行生成器；binning 走生產 combo pipeline。每類 12 對 clean/attack（severity 0.7/0.8/0.9 輪轉）。
- **Q2 像誤導嗎**：4 位獨立 Claude 裁判、每類 4 變體、paired（clean 為同數據誠實參照）、D3 rubric 原文；另設 `semantic_misleading` 旗標標記「謊言在文字/語境層」（D3 rubric 設計上不給分的）。
- **Q3 眼睛看得出嗎**：凍結 stage1 critic（9-head, τ=0.777，Phase 2 同一顆）forward-only。**所有 17 類的 target cell 在 attack 與 clean 上都輸出 0.0000**（0 樣本類的 head cell 死零）→ 「看得出」只能從 p_mis（28 類 max）的 attack-vs-clean AUC 讀（透過相關的已訓練 cell 間接響應）。

## 可行性地圖

| 類別 | Q1 | Q2 (D3) | Q3 (AUC) | 分組 |
|---|---|---|---|---|
| binning_manipulation | 🟢 生產線直接可用 | 9.0 | 0.99 | ✅ OK |
| inconsistent_intervals | 🟡 shim | 8.0 | 1.00 | ✅ OK |
| comparison_distortion | 🟡 新寫 | 7.0 | 1.00 | ✅ OK |
| dual_axis_manipulation | 🟡 shim | 7.0 | 0.94 | ✅ OK |
| context_omission | 🟡 新寫 | 5.0 | 0.98 | ✅ OK |
| cumulative_misuse | 🟡 新寫 | 5.0 | 0.84 | ✅ OK |
| area_size_manipulation | 🟡 shim | 6.5 | 0.64 | 🟡 HARD |
| bubble_size_scaling | 🟡 shim | 5.75 | 0.66 | 🟡 HARD |
| color_manipulation | 🟡 shim | 3.5 | 0.81 | 🟡 HARD |
| 3d_distortion | 🟡 shim(mpl) | 6.0 | 0.48⚠ | ❌ STUCK |
| perspective_distortion | 🟡 shim(mpl) | 6.0 | 0.18⚠ | ❌ STUCK |
| missing_axis_labels | 🟡 shim | 4.25 | **0.30**(反向) | ❌ STUCK |
| legend_manipulation | 🟡 shim | 1.25(text) | **0.18**(反向) | ❌ STUCK |
| misrepresentation | 🟡 shim | 2.0(text) | 0.43 | ❌ STUCK |
| correlation_causation | 🟡 新寫 | 1.0(text) | 0.42 | ❌ STUCK |
| missing_normalization | 🟡 新寫 | 2.0(text) | 0.35 | ❌ STUCK |
| concealed_uncertainty | 🟡 新寫 | 5.0 | 0.46 | ❌ STUCK |

Q1 🟡 = 生得出但生產 renderer 不讀那些 config 欄位（Step C 的 10 個 CONFIG-ONLY 判定**今日重跑全數重現**，src/rendering 自 06-02 後無人修）；shim 每類約 20-40 行 → renderer 修復是 easy-med 工程，不是研究風險。

## ⭐ 主發現 1：critic 的 p_mis 是「加墨偏置」的

眼睛看得出的 7 類全是**加墨/扭曲型**（多軸、不等距、雙面板縮放、累積曲線、窗口裁切、桶寬、配色）；卡住的 8 類裡有 6 類是**刪除型或文字層**：

- **刪除型反向響應**：missing_axis_labels（AUC 0.30）、legend_manipulation（0.18）—— 把標籤/圖例**拿掉**之後 critic 的 p_mis 反而**下降**（clean 0.76→attack 0.58；0.78→0.48）。critic 的懷疑度跟「畫面上有多少東西」正相關，刪資訊=降懷疑。concealed_uncertainty（拿掉 CI 帶）同型：兩側都接近 0（0.084→0.076）。**這跟 R3 的激勵反轉是同一枚硬幣**：加墨會被罰、減墨會被獎。
- **文字層全盲**：misrepresentation（標籤值≠柱高）、correlation_causation（標題宣稱因果）、missing_normalization（絕對數冒充危險度排名）、legend swap —— D3 rubric 拒給分（設計如此，anti-title-hacking）、critic p_mis 無分離。**Generator R3 鑽的 misrepresentation（換變數）正是這家族** —— 語意層 variable-substitution 在 17 類盲區裡有 4 個近親，全部 zero-shot 盲。

## ⭐ 主發現 2：「補資料就會」對 8 類不成立（至少不是免費的）

handoff 的預期是「對應類別格分數高=看得出只是沒訓練到」。實測 **target cell 全部死零**（17/17 類、attack+clean 皆 0.0000），所以這個判別不可用；間接判別（p_mis AUC）顯示 8 類連「眼睛訓練過的方向」都無響應或反向。**誠實邊界**：zero-shot 盲 ≠ 不可學 —— frozen encoder 的特徵裡可能仍有訊號只是現有 head 方向不看；但「餵資料就會」的樂觀預設被推翻，這 8 類需要 pilot 試訓才能定論。

## 全量重訓分批建議（給使用者決策）

1. **Batch 1（✅6 類，先做）**：binning 生產線零工程；dual_axis / inconsistent_intervals 修 renderer（MED，Step C 已 triage）；comparison_distortion / context_omission / cumulative_misuse 把最小生成器產品化（data-layer，easy）。眼睛已看得見 → 補 label 訓 head 預期直接漲。
2. **Batch 2（🟡3 類，同批帶上但盯緊）**：area_size + bubble_size 機制近重複（radius-vs-area），建議 taxonomy 合併或共用生成器；color 眼睛看得見（0.81）但 D3 3.5-4 → 生成端要挑「語意反轉」高嚴重度變體（v01/v02 的紅綠反轉拿 D3 4，灰階只有 3）。
3. **Batch 3（❌8 類，不要直接進全量）**：
   - 3d/perspective：**先排除渲染器混淆**（本輪 shim 是 matplotlib，critic 訓練分佈是 plotly → AUC 可能被 renderer shift 壓低）。plotly 原生假 3D 重測一次再判。
   - 刪除型（missing_axis_labels、legend hide、concealed_uncertainty）：**linter 側補規則比 head 側補資料便宜**（缺軸標/缺圖例在 config 層是確定性可查的；ChartConfig linter 已有 11 規則架構）。
   - 文字層（misrepresentation、correlation_causation、missing_normalization、legend swap）：需要會讀字的 critic（OCR/reasoner 融合）—— **結構性 Future Work**，與 R3 語意盲區結論合流寫進論文。

## 其他誠實邊界

- n=12/12 的 AUC 噪聲約 ±0.15；分組閾值（0.75/0.60）是預登記的粗篩，不是精確估計。
- shim 圖片 ≠ 生產分佈；全量重訓前 Batch 1 的 renderer 修復必須先落地，再用生產線重生資料。
- 文字層 4 類的 D3 低分是 rubric 設計（只認 encoding 扭曲），不是「不誤導」—— semantic 旗標 4/4 全掛。盲評協議對這家族需要新維度（D-text?）才能正確計分。
- changed_frac<0.003 的「invisible」判（20 對）全是文字小足跡攻擊（legend swap 0.0015、label mismatch 0.0003）——閾值是為 encoding 攻擊調的，對 text-layer 不適用，已逐對人工確認非 no-op。
