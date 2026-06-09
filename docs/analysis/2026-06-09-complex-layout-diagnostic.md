# 補複雜圖訓練有沒有救？— 複雜版面「誠實 vs 誤導」最小成本診斷

**日期** 2026-06-09　**branch** `feature/v25-oracle-input-relative-severity`　**承接** 54002e3
**性質** 純評估（不重訓藍方、不改權重、不走 API）　**腳本** `experiments/idea3/diag_complex_layout.py`

---

## TL;DR — GATE 🟢 GREEN（有救）

**藍方在複雜多系列版面上「誠實 vs 誤導」AUC = 0.853（B head，主指標；A head 0.807），遠高於 0.70 的 GREEN 門檻。**
版面複雜度幾乎沒有傷到藍方的判別力（③ 比 ① 單系列只掉 0.016，落在雜訊內，甚至比同源 ChartGen 單系列 0.778 還高）。

> **答案：補複雜圖對抗配對訓練值得做。** 藍方有判別底力，只是訓練分布裡沒見過複雜版面。
> 54002e3 的真實圖 over-flag（FPR 0.93）是**操作點 / 分布偏移**問題，**不是**「複雜版面下根本看不出誤導」的概念/capacity 問題 — 後者在這裡被**證偽**。

---

## 為什麼做這個

54002e3 發現：藍方在真實 Plotly 圖 over-flag（FPR 0.93），且分數其實在分「乾淨 vs 複雜/爛」（good-vs-junk AUC 0.73），而非「誠實 vs 誤導」。據此**懷疑**藍方學到錯概念：「長得像訓練圖（乾淨單系列）＝正常，複雜版面＝誤導」。

使用者問：**多生像 HTP 那樣的複雜圖去訓練，有用嗎？** 在投入大規模生圖前，先用最小成本回答前置問題：

> **藍方在【複雜版面】的圖上，能不能分出【誠實】vs【誤導】？**

- 分得出（AUC 高）→ 有底力，只缺複雜版面曝光 → 補訓練有望，值得大規模做。
- 分不出（AUC≈0.5）→ 概念/capacity 問題 → 生再多圖也救不了。

**關鍵設計**：對照組是**同一張複雜圖的「誠實版 vs Red 攻擊版」**，唯一變因＝有沒有施加誤導手法 — 不是「乾淨單系列 vs 複雜」（那只會重現已知的 0.73）。

---

## 怎麼做（純評估）

| 步驟 | 做法 |
|---|---|
| **資料** | 串流第三方 **ChartGen-200K 真實資料表**（只用 csv 數據，不用其像素/宣告圖型），篩出 **寬表（≥2 數值欄）** 可組多系列版面者 |
| **誠實版 (neg)** | 寬表 melt 成長格式 → `build_baseline_chart`（專案的公平軸builder：長度編碼錨 0）+ `color_field` 多系列 → `render_chart(backend="plotly")` |
| **誤導版 (pos)** | `RedComboPipeline(use_oracle=False).generate(...)`，manipulator 只取 idea3 訓練詞彙 `usable_manipulators_for(family)`，severity 0.8–0.9，max 2 mods → 同 plotly render |
| **唯一變因** | 同一張 df、同一公平 baseline，pos 只比 neg 多了 Red 誤導手法 |
| **抽特徵** | frozen base（assert 0 LoRA）masked-mean/autocast，鏡像 `extract_real_features.py`（A/B head 訓練在 frozen-base 特徵上） |
| **藍方打分** | 既有 idea3 A/B head（`run_ablation` recipe + GATE-3 plan-seeds {1000,2000,3000} × head-seeds {42,43,44} = 各 9 head 重建，平均）max-prob，與 idea3 L3 同 recipe |
| **品管** | 隱形攻擊（<0.003 像素變化）與 Red-not-applicable **丟棄並 log，不靜默截斷** |

**資料集**：n=200（**100 對**，pos 100 / neg 100）。family 混合 **line 76 / bar 21 / scatter 3**，每張平均 **2.48 系列** [2,5]。
丟棄原因（全程 log）：`csv窄/不可解析 1089`、`無多系列版面 165`、`layout_build_fail 71`、`red_not_applicable 7`、`隱形攻擊 1`。

> 中等樣本（100 對）→ 報 AUC + 95% bootstrap CI + plan-seed sd，方向為主。

---

## 結果 — 三方對照（B head 為主，A 同報）

| 情境 | 測什麼 | AUC (A) | **AUC (B, 主)** | 來源 |
|---|---|---|---|---|
| ① 乾淨單系列（合成） | 誠實 vs 誤導 | 0.815 | **0.869** | 本腳本（synth plotly test） |
| ① 乾淨單系列（ChartGen 同源） | 誠實 vs 誤導 | 0.710 | **0.778** | `chartgen_transfer_result.json` (b744029) |
| ② 乾淨 vs 爛圖（HTP） | 乾淨 vs 複雜/爛（**非誤導軸**） | 0.584 | **0.727** | `htp_blue_vs_audit_30.json` (54002e3) |
| **③ 複雜多系列版面（本測）** | **誠實 vs 誤導** | **0.807** | **0.853** | 本測 |

**③ 細節（B head）**
- per-head 平均 AUC **0.853 ± 0.035**（9 head）；**9-head 集成分數 AUC 0.904**，95% bootstrap CI **[0.860, 0.946]**；plan-seed sd 0.033。
- best-Youden **BalAcc 0.799**（recall 0.74，**FPR 0.14**）。
- pos 平均分 **0.635** vs neg **0.255** → 分數清楚把「誤導 > 誠實」分開。
- **per-family AUC_B：line 0.914 (n=152)、bar 0.868 (n=42)、scatter 1.00 (n=6)** → 三種版型都分得出，非單一圖型的假象。

**③ 比 ① 掉多少（版面複雜度的傷害，B head）**
- vs 合成單系列：**+0.016**（可忽略，雜訊內）。
- vs ChartGen 同源單系列：**−0.075**（即 ③ 複雜版面**反而更高**）。

→ **版面複雜度沒有摧毀藍方的『誠實 vs 誤導』判別力。**

---

## 解讀

1. **GREEN：複雜版面下藍方仍分得出誠實/誤導**（AUC 0.85，B），與單系列基本同級（0.78–0.87）。前置問題答「分得出」。

2. **「複雜＝誤導」的強版錯概念被證偽。** 藍方的**原始分數**確實把 misleading-complex（0.635）排在 honest-complex（0.255）之上；在複雜版面自己的 best-Youden 門檻下 **FPR 只有 0.14，不是 0.93**。

3. **54002e3 的真實圖 over-flag（FPR 0.93）是操作點 + 分布偏移，不是 capacity。** 兩個原因疊加：(a) 門檻是從 Misviz-real 借來的低門檻，套到真實 Plotly 飽和；(b) 真實 HTP 圖的「誤導」分布 ≠ 我們的合成 Red 攻擊。**兩者都不是「藍方看不懂複雜圖」**。

4. **② 的 0.73 量的是別的軸。** good-vs-junk（乾淨 vs 破圖/低品質，**非誤導**）在這裡重現為 B=0.727；它**不能**當作「藍方分不出複雜版面誤導」的證據 — ③ 證明它分得出。

---

## 下一步建議

### ✅ 值得做：大規模「複雜圖對抗配對」補訓練
本腳本的 build recipe（`build_baseline_chart` + `color_field` 多系列 + `RedComboPipeline`）可直接放大：
- 生 ~1–2k 複雜多系列對抗配對，**平衡 family**（本次 line 偏多 76%、scatter 僅 3，需補 bar/scatter）。
- **混入藍方訓練分布**（凍結頭重訓 / vision-LoRA）。renderer-shift 發現已證實：把缺的分布加進訓練會 land（W1+W2、`project_w1_w2_renderer_finding`）。
- 預期：真實圖 FPR 下降、BalAcc 上升。

### ⚠️ 同步處理操作點（真實圖才會好）
③ 在自己的門檻 FPR 0.14 → 真實圖 0.93 主要是**借來門檻**的問題。
- 在**真實圖驗證集**重新校準門檻，或
- 部署用 **linter-fusion**（已在 Misviz BalAcc **0.81**，`project_misviz_linter_breakthrough`）。

### 🔬 誠實的範圍限制（寫論文要講）
- 本測是「honest vs **我們的 Red 攻擊**」on 複雜版面（合成誤導）。**未證明**藍方能抓**真實世界**複雜圖的誤導（攻擊分布不同）。
- 乾淨的下一步驗證：一小批**真實複雜誤導圖**的標註集（HTP audit 30 張裡 true-misleading ≈ 0，需另尋來源，如 Misviz-real 的複雜子集）。
- family 偏 line（76%），scatter 樣本太少（n=6）— 雖三型 AUC 都高，scatter 結論需更多樣本佐證。

---

## 產出
- 腳本 `experiments/idea3/diag_complex_layout.py`（build / extract / eval / html 一體）
- 特徵 `data/idea3/complex_layout_frozen.pt`（200×3584，frozen base 0 LoRA）
- 配對 + audit `data/idea3/complex_layout_manifest.json`
- 結果 `data/idea3/complex_layout_result.json`（三方 AUC + GATE + per-sample 分數）
- 自包含 HTML `docs/handoff/2026-06-09-complex-layout-diag.html`（配對圖 base64 內嵌 + 藍方分數 + 三方表 + GATE，含失敗例）
