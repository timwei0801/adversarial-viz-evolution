# 第一階段：藍方複雜圖補訓練 + 門檻校準

**日期** 2026-06-09　**branch** `feature/stage1-blue-complex`　**承接** a9da406（複雜圖診斷 🟢 AUC 0.853）
**性質** 會動訓練（只重訓 v25cls 28-way classifier head，凍結 vision encoder）；純監督，不加 RL/對抗，不走 API
**腳本** `experiments/stage1/extract_split_features.py`（造圖放大用 a9da406 的 `diag_complex_layout.py --phase build`）、`experiments/stage1/train_eval_stage1.py`

---

## TL;DR — GATE 🟢 GREEN（有保留：HTP FPR 未達 ≤0.30 目標）

**主推條件 C_mixed（Misviz-synth 單系列 ＋ 複雜對抗配對）對比 A_baseline（現況部署藍方），三條件預登記門檻全過：**

| 預登記門檻 | PASS 條件 | C_mixed 實測 | 判定 |
|---|---|---|---|
| ① 複雜圖 honest-vs-mis AUC | ≥ 0.85（3-seed robust） | **0.972**（9-head 集成；per-head 0.970±0.001） | ✅ **PASS（遠超）** |
| ② Misviz-synth 單系列 AUC | ≥ A_baseline − 0.02（不退化） | **0.923**（A=0.839，Δ **+0.084**） | ✅ **PASS（不退化，反升）** |
| ③ HTP 校準後 FPR | 顯著 < 0.93（目標 ≤0.30） | **0.586**（部署 0.93 → 0.586；A_baseline 同協定 0.954） | 🟡 **顯著降但未達 ≤0.30 目標** |

> **答案：補複雜圖對抗配對訓練「有救」且確實有效。** 藍方在複雜圖上的判別力從 a9da406 的轉移 0.880 一路拉到 **0.972（近天花板，per-head sd 僅 0.001）**，且不犧牲原單系列能力（反升 +0.084）。
>
> **病 1（沒見過複雜版面 / 分布偏移）＝已修好。** **病 2（操作點 over-flag）＝顯著改善但未根治** — 真實 HTP 圖的過度警報從 0.93/0.95 降到 0.586，但仍有殘留的 sim-to-real 門檻落差（合成複雜圖 best-Youden FPR 0.03，真實 HTP 同門檻 0.586）。
>
> **可進 Phase 2**（藍方已是強複雜圖 critic），但真實圖部署前還需一道「真實圖門檻校準」收尾。

---

## 為什麼做這個

a9da406 證明藍方在複雜多系列圖上分得出誠實/誤導（AUC 0.853 🟢），把 over-flag 病因鎖死成兩個**可修**的病（非 capacity 死路）：

- **病 1 分布偏移**：藍方訓練分布裡沒有真實風格複雜版面（多系列/圖例）→ 補複雜對抗配對訓練。
- **病 2 操作點/門檻**：部署門檻從 Misviz-real 借來、太低 → 真實圖飽和 FPR 0.93（54002e3）；但自身 best-Youden 門檻 FPR 僅 0.14（a9da406）→ 校準應能降 FPR。

本階段把藍方**頭部**在「真實風格複雜圖對抗配對」上補訓練，並做門檻校準，產出一個可信的 critic 供 Phase 2。

---

## 做法（嚴格防呆）

### 架構（沿用 v25cls B2，不重蹈舊雷）
- 藍方＝**凍結 vision encoder ＋ 28-way sigmoid classifier head**。**只重訓 head**，不動 encoder（這是當初解雙峰 mode-collapse 的關鍵）。
- 純監督（藍方有 ground-truth label，本就該監督）。**不加 RL/對抗**。**不走 API**。

### 資料（複用 a9da406 放大 100 → 2500 對）
- ChartGen-200K 真實表多系列子集（2–4 數值欄）；同一張圖 **honest（`build_baseline_chart` 公平軸 + color_field）vs Red 攻擊（`RedComboPipeline` 套 idea3 練過 combo，sev 0.7–0.9）**，唯一變因＝誤導手法。plotly render（kaleido preflight 過）。
- 隱形攻擊（changed_frac < 0.003）/ Red-not-applicable **丟棄並 log，不靜默截斷**（drop: layout_build_fail 1841、red_not_applicable 222、attack_invisible 39）。
- 成果：**2500 對 / 5000 樣本**（2500 pos / 2500 neg），family line 1779 / bar 660 / scatter 61，每張 2.55 系列均 [2,7]，11 種誤導類型分布。

### 資料洩漏防呆（頭號風險）
- **按底層 ChartGen `table_id` 嚴格切** train/val/test = 1750/375/375 表（同一張圖的 honest+misleading 必同 split）。
- `table_id` 含底線（如 `12321_07`），故**顯式攜帶 table_id 進特徵檔**（不可從 sid 解析）。
- 切分後**硬斷言** train/val/test 的 table_id 集合互斥 → 實測 **LEAK 0 / 0 / 0**。

### 特徵 + 訓練
- frozen base（**assert 0 LoRA**）抽特徵，recipe 鏡像 `extract_real_features.py`（masked-mean of hidden_states[-1]，bf16 autocast），hidden_dim 3584（與 synth 一致）。n_err 0。
- 3 條件 × 9-head 集成（A/C：3 plan-seed × 3 head-seed；B：9 head-seed）。best epoch **統一用 complex-val AUC 選**（threshold-free，與主指標一致，三條件同規則 = 公平）。超參沿用 exp25cls recipe（epochs 30, lr 1e-3, mlp 1024, bs 64, dropout 0.1）。

### 門檻校準
- 每條件取 9-head 集成分數，在 **complex-val** 找 best-Youden 門檻 τ，套到 complex-test（誠實 BalAcc）與 HTP（FPR）。

---

## 結果：3 條件 × 4 測試集

| 條件（訓練資料） | ① 複雜TEST AUC(集成) | ① per-head | ① BalAcc@τ (rec/fpr) | ② synth AUC | ③ HTP FPR@τ | ④ Misviz-real AUC |
|---|---|---|---|---|---|---|
| **A_baseline**（現況：synth 單系列） | 0.880 | 0.826±0.036 | 0.804 (0.76/0.15) | 0.839 | 0.954 | 0.440 |
| **B_complex_only**（只複雜配對） | 0.969 | 0.968±0.002 | 0.923 (0.89/0.05) | 0.887 | 0.878 | 0.390 |
| **C_mixed ⭐**（兩者混，主推） | **0.972** | **0.970±0.001** | **0.929 (0.89/0.03)** | **0.923** | **0.586** | 0.388 |

- **A_baseline 自我驗證**：complex BalAcc@τ recall 0.76 / FPR 0.15 ≈ a9da406 的 0.74 / 0.14 → 現況基線被正確重現。
- **複雜判別力（①）**：A 0.880 → C 0.972（+0.092），per-head sd 0.001 → 補訓練把藍方推到近天花板，**極穩**。B（只複雜）已 0.969，混入 synth 再 +0.003 並大幅穩定 per-head。
- **不退化（②）**：C synth 0.923 > A 0.839（+0.084）→ 不但沒為了複雜圖犧牲原能力，反而更好（更大更多樣的訓練集 + 統一 val 選 epoch）。
- **真實圖 over-flag（③）**：同一校準協定下，A_baseline HTP FPR 0.954 → C_mixed **0.586** → **補複雜資料把真實圖過度警報幾乎砍半**。但 0.586 > 0.30 目標。

---

## 病 1 vs 病 2 的最終佐證

### 病 1（分布偏移 / 沒見過複雜版面）— ✅ 已修好
藍方早有複雜圖判別底力（a9da406 轉移 0.853），缺的只是曝光。一旦把複雜對抗配對放進 head 訓練，complex honest-vs-mis AUC 衝到 0.972（per-head sd 0.001）。**「複雜版面下藍方根本看不出誤導」的 capacity 假說徹底證偽。**

### 病 2（操作點 / 門檻）— 🟡 顯著改善，未根治
- 補複雜資料 + 在複雜圖校準門檻，把真實 HTP 過度警報從 **0.93/0.95 → 0.586**（A→C 同協定砍半）。方向完全正確。
- 但殘留 **sim-to-real 門檻落差**：合成複雜圖在 τ 上 FPR 僅 0.03，真實 HTP 同 τ 卻 0.586。複雜-val 校準出的門檻**沒能完整轉移到真實圖的分數分布** — 真實 Plotly 圖（真資料、真排版）仍有 ~59% 被判誤導。
- 「借用真實圖門檻」欄（A 0.992 / B 0.872 / C 0.968）說明：若從**已壞掉的** Misviz-real 校準（藍方在 Misviz-real AUC 0.39，sub-chance）借門檻，FPR 仍卡在 ~0.9+ 的 over-flag 區。改善**只來自「複雜訓練 + 複雜校準」**，不是來自真實圖校準。

### ④ Misviz-real（街頭真實圖）— floor 不變（如預期）
三條件 Misviz-real AUC 全 sub-chance（0.39–0.44），補複雜訓練略降不升。這是專案已知的真實圖 floor（誠實報；prompt 預期如此）。複雜訓練讓藍方對「看起來複雜」的真實圖更敢開火，在 Misviz-real（誠實圖也常很複雜）上反而略傷 — 與 HTP over-flag 同源的 sim-to-real 現象。

---

## 能不能進 Phase 2？

**可以，建議進。** Phase 2 是「critic 驅動 Generator」，critic 評的是**生成的（合成、複雜、訓練分布內）**圖。本階段藍方在這類圖上：
- complex-test AUC **0.972**、BalAcc@τ **0.929**（recall 0.89 / FPR 0.03）— 是一個**強且穩**的判別器，足以提供有用的 critic 訊號。

**但需附帶一道收尾**：真實圖部署前的「真實圖門檻校準」。目前 HTP FPR 0.586 是**操作點**問題（非 capacity；複雜-test FPR 已 0.03），可由真實圖驗證集重新校準門檻，或在訓練混入少量真實圖來收斂 sim-to-real 落差。這不擋 Phase 2（生成分布內 critic 已可用），但擋真實世界部署。

---

## 預登記 GATE 判定（不為了好看調 GATE）

- **① 複雜 AUC ≥0.85**：✅ PASS（集成 0.972，per-head 0.970，3-seed robust）。
- **② synth 不退化（≥A−0.02）**：✅ PASS（C 0.923 vs A 0.839，Δ+0.084）。
- **③ HTP 校準後 FPR 顯著 <0.93**：✅ 顯著降（0.954→0.586，部署 0.93→0.586）；**但未達 ≤0.30 目標**。

→ 三個預登記 PASS 條件全過 = **🟢 第一階段成功（GREEN）**，附保留：③ 的 ≤0.30 aspirational 目標未達，真實圖 over-flag 改善但未根治。判為 **GREEN_SOFT**：**可進 Phase 2，但真實圖門檻校準列為下一步必辦**。

（誠實聲明：①破0.80=🔴 與 ②退化/③沒降=🟡 皆未觸發；③ 明確下降，非「沒降」。不上調也不下修 GATE。）

---

## 下一步建議

1. **進 Phase 2**：用本階段的 C_mixed 頭部（complex AUC 0.972）當 critic 驅動 Generator（生成分布內，critic 已可用）。
2. **平行收尾病 2**：真實圖門檻校準 —（a）用真實圖驗證集重校 τ；或（b）訓練混入少量真實圖（含 HTP 風格負例）收斂 sim-to-real；目標把 HTP FPR 0.586 → ≤0.30。
3. **範圍誠實**：本階段測的是「honest vs 我們的 Red 合成攻擊」；真實圖（Misviz-real）floor 未動，屬已知 OOD 難題，不在本階段範疇。

---

## 附錄：病 2 收尾嘗試 — 把真實誠實圖 (HTP) 當負例注入（2026-06-09，PASS）

承上「下一步建議 2」。最直接的病 2 補法不是叫紅方造真實圖（HTP 沒原始資料、無法重建），而是**直接把現成的 500 張真實誠實 HTP 圖當負例餵藍方**，教它「真實複雜圖 ≠ 誤導」。

**乾淨對照（防 self-leakage）**：HTP 500 切 train 350 / test 150（依 index 互斥）；**只有 HTP-train 進訓練，FPR 一律在沒看過的 HTP-test 上量**。C_mixed（control）vs D_mixed_htp（synth + 複雜配對 + HTP-train 負例）。腳本 `experiments/stage1/htp_negatives_fix.py`。

| 指標 | C_mixed | D(+HTP 負例) | Δ |
|---|---|---|---|
| ③ HTP-test 誤報率 FPR@τ ★ | 0.587 | **0.053** | **−0.533** |
| ① 複雜-test AUC | 0.972 | 0.971 | −0.001 |
| ① 複雜 BalAcc@τ (rec/fpr) | 0.929 (.89/.03) | 0.924 (.88/.03) | −0.005 |
| ② Misviz-synth 單系列 AUC | 0.923 | 0.920 | −0.002 |
| ④ Misviz-real AUC | 0.388 | 0.309 | −0.079 |

**判定 PASS**：HTP 真實圖過度警報 **0.587 → 0.053**（遠低於 ≤0.30 目標，甚至 <0.10），且**複雜判別力 0.972→0.971 完全沒掉、原能力不退化**（recall 仍 0.88，非 under-flagger 崩塌）。

**結論**：病 2 確定是「操作點/分布」問題、非 capacity——藍方見過真實誠實圖後誤報立刻崩到 5%。Stage 1（病 1）+ 此修法（病 2）＝兩病皆壓住：複雜判別力 0.972、真實圖誤報 5%、原能力不退化。Stage 1 的 GREEN_SOFT 保留（③未達 ≤0.30）至此移除。

**誠實但書**：(1) HTP-train/test 同風格（真實 Plotly 同來源），證明的是「對沒看過的**同風格**真實圖降誤報」；對**其他風格**真實圖的推廣需更多樣真實圖再驗。(2) Misviz-real AUC 略降（0.388→0.309，仍 sub-chance），是**另一個更難的真實分布**（街頭誤導圖），不在 HTP 修法範疇。

---

## 獨立對抗查核（2026-06-09，三方 agent，全數通過）

派三個獨立 agent 對抗式查核（各自重算、實際看圖、重訓模型，非只讀碼）：

- **① 資料洩漏 — 無洩漏**：table_id train/val/test 互斥（0 重疊）、同圖誠實/誤導必同 split、HTP train/test 互斥、選 epoch/校門檻在 VAL、報數字在 TEST。獨立從 .pt 重建全部吻合 split_audit.json。發現 28 組「凍結特徵相同但屬不同圖」的列跨 split（凍結編碼器將近乎退化圖編成同點），但**無任一組是同圖誠實↔誤導對**→無法記憶測試對標籤，對 0.972 影響可忽略（可選：報數字前去重相同特徵列）。
- **② 標籤/攻擊真實性 — 可信**：2500 對配對 0 違規；攻擊可見性 guard 確實執行（所有正例 changed_frac ≥0.00302）；gt_types→28 類 0 漏失（11 類全在 TYPE_NAMES）；實際看 7 對測試圖，誠實版皆公平、誤導版皆真有該手法（反轉軸兩軸俱翻、截斷軸不從零、cherry-picking 真的丟點…）。
- **③ 指標/HTP 修法 — 數字可靠**：auc_score 對 sklearn 1e-16；獨立重訓 C_mixed → complex AUC 0.9721（完全吻合）。**HTP 修法為真判別性修好、非 under-flagger 崩塌**：D 只壓 HTP 負例分數（0.716→0.144），複雜正例分數不動（0.935→0.935），複雜正例 vs HTP 可分性 AUC 0.850→0.984，recall 僅 0.893→0.880，固定 0.5 門檻 FPR 亦降（0.773→0.093）。

**三方一致但書**（已並入上文）：0.972 為分布內合成數字；HTP FPR 0.053 為 HTP 同風格內（跨風格未驗）；Misviz-real 略降為另一獨立難分布。結論：Stage 1 與病 2 修法的結果**通過獨立查核、無 overclaim**。

---

## 產出
- 腳本：`experiments/stage1/extract_split_features.py`（切分+抽特徵）、`experiments/stage1/train_eval_stage1.py`（3 條件 ablation + 校準 + 4 測試集 + GATE + HTML）
- 資料：`data/stage1/complex_all_manifest.json`（2500 對配對清單+specs）、`data/stage1/split_audit.json`（table_id→split 防洩漏紀錄）、`data/stage1/stage1_result.json`（3×4 全表+GATE）
- `data/stage1/complex_pairs_{train,val,test}.pt`、`complex_images/`：大檔 gitignore（HTML 已 base64 自包含）
- 自包含 HTML：`docs/handoff/2026-06-09-stage1-blue-complex-retrain.html`（3 條件對照 + 校準前後 FPR + 複雜配對圖示例 + GATE）
- 本 memo
