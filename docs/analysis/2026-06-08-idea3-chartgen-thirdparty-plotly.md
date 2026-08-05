# idea3 — 第三方乾淨 Plotly 重測（ChartGen-200K）

- **分支**: `feature/v25-oracle-input-relative-severity`
- **日期**: 2026-06-08
- **性質**: 純評估，不訓練 agent（A/B head 沿用 GATE-3 recipe 重建）
- **承接**: 8b53b57（idea3 真實圖實測，🟡 floor-effect caveat）
- **判定**: 🟢 **STRONG** — renderer-shift 泛化到第三方乾淨 Plotly，**非**我們自己渲染器的指紋

---

## TL;DR

把 idea3 的 A head（只練 matplotlib render）vs B head（matplotlib+plotly mix）拿到一個
**我們沒有參與生成的第三方乾淨 Plotly 渲染器**上重測。資料來自 HF `SD122025/ChartGen-200K`
（真實世界的資料分布 + 圖型選擇），但**不用它的原生像素**——解析它的 `csv` → 用我們自己的
`render_chart(backend="plotly")` 重渲，再用**只練過的 combo** 套 Red 攻擊，所以「乾淨 vs 攻擊」
唯一變因是 Red 攻擊。

| 層 | 量到什麼 | 結果 |
|----|----------|------|
| **L3 崩塌探針** | 在乾淨第三方 Plotly 上 Blue 是否崩成 over-flagger？ | AUC **A=0.710 / B=0.778**（皆 > 0.60）→ **不崩** ✅ |
| **L1 主測** | B−A renderer-shift ΔBalAcc | **+5.68pp**，方向 **9/9**，plan-seed **3/3**，plan-seed sd 0.37pp |
| **L2 合成對照** | 重建 head 是否仍帶 GATE-3 shift | +4.19pp（control_reproduced=True），transfer cg/synth = **1.36** |

**8b53b57 留下的 caveat（「一個非崩塌 Blue 是否會顯現 renderer 轉移，未測」）在此被正面回答**：
在 Blue 不崩塌的乾淨 Plotly 條件下，renderer-shift **以完整強度轉移**（+5.68pp，9/9，transfer 1.36）。
Misviz-real 量到的 ≈0% 是 **floor effect**（沒練過的型別 + over-flagger 崩塌、AUC 0.43 無 headroom），
**不是** renderer-shift 不存在或只是合成指紋的證據。idea3 從 🟡 升級為 🟢。

---

## 背景：為什麼做這個

idea3 既有三個結果：

1. **GATE 3（合成自測集）** — B head（含 plotly 訓練）比 A head（只 mpl）在 plotly-test 高
   **+6.9±4.1pp**（3/3 robust，commit c1ba760）🟢
2. **真實圖實測（8b53b57）** — 在 Misviz-real 上轉移 **≈0%**（ΔBalAcc −0.35pp，方向 0/9），
   **因兩 head 都崩成 over-flagger**（AUC 0.43 < chance，floor effect）🟡
3. **預登記 caveat** — 「一個非崩塌 Blue 是否會顯現 renderer 轉移，本實驗未測、不宣稱」

真實圖失敗的根因是四道牆。ChartGen 正好拆掉其中三道：

| 牆 | Misviz-real（失敗） | ChartGen（本實驗） |
|----|---------------------|--------------------|
| ① 誤導類型沒練過 | 真實圖含 3D/雙軸…沒練過 | ✅ 我們自己套 Red，**只用練過的 combo**（`usable_manipulators_for`） |
| ② 程序化≠真實 Plotly | 完全攤平 | 🟡 ChartGen=程式生成，比我們合成更獨立、比海報更乾淨（中間地帶） |
| ③ 無法篩純 Plotly | 混渲染器攤薄訊號 | ✅ grep `code` 含 `plotly` 篩出純 Plotly 來源 |
| ④ Blue 崩成 over-flagger | floor effect，無 headroom | ✅ 乾淨圖**不崩**（AUC 0.71/0.78）→ 補測 caveat 那一刀 |

---

## 方法（鏡像 8b53b57 的三層，純評估）

### Step 0 — 篩 + 造資料（`experiments/idea3/build_chartgen_plotly.py --phase build`）

- **STREAM-FILTER**：HF streaming 載 ChartGen-200K（`select_columns(["id","code","csv"])`，
  不解碼 image），grep `code` 含 `plotly`，`csv` 可解析成 DataFrame，且 chart-type 落在
  idea3 練過的四個家族 {bar, line, scatter, pie}（看 `# Variation: ChartType=` header，
  fallback grep `px.`/`go.`；推不出就丟）。
- **PAIRED RED-ATTACK**：每張保留的 table 渲染**一對**（鏡像「乾淨 vs 攻擊唯一變因是 Red」）：
  - 負樣本（clean）：`build_baseline_chart(df, ct)` → `render_chart(backend="plotly")`
  - 正樣本（misleading）：`RedComboPipeline(use_oracle=False).generate(...)`，1–2 個
    manipulator、severity 0.7–0.9，**只從 `usable_manipulators_for(ct)`**（= A/B head 訓練分布）
    → `render_chart(backend="plotly")`
- **LABEL-CORRECTNESS GUARD**（byte-identical 自 `build_renderer_features.py`）：攻擊在 plotly 上
  像素變化 < `EFFECTIVE_FRAC`（silent no-op）/ `res.labels` 空（not-applicable）/ decode 失敗
  → **丟棄正樣本並 log**，絕不把隱形攻擊當正樣本。
- **kaleido**：plotly→png 需 kaleido（本機 1.3.0 + Chrome，已驗證可匯出）；`_render_png` 斷言
  `res.backend.value == "plotly"`，且 `render_chart` 指定 backend **不會** fallback 到 matplotlib
  → 缺 kaleido 只會變 render-fail（丟棄），不會靜默換成 matplotlib。

**實得（無靜默截斷）**：scan 8607 列 → 900 candidate → **400 對 / 800 樣本（400 pos / 400 neg）**。
drop：`not_plotly` 7386、`charttype_outside_families` 289、`csv_parse_fail` 32、`red_not_applicable` 44、
`attack_invisible_on_plotly` 3、`baseline_degraded_offfamily` 0。
正樣本 chart 家族：bar 229 / scatter 133 / pie 22 / line 16；
正樣本標籤型別涵蓋全部 11 種練過的 manipulator（framing_bias 83、aspect_ratio 80、
chart_type_mismatch 79、non_linear_scale 69、inverted_axis 62、misleading_annotation 50、
cherry_picking 47、truncated_axis 35、baseline_manipulation 30、outlier_hiding 19、
aggregation_deception 12）。

### Step 1 — 抽 frozen 特徵（`--phase extract`，鏡像 `extract_real_features.py`）

- 同一支 frozen base VLM（`unsloth/Qwen2.5-VL-7B-Instruct ... 4bit`，**斷言 0 LoRA params**，
  防 06-04 adapter 陷阱）、masked-mean of `hidden_states[-1]` + autocast bf16，prompt
  「Describe this chart.」。存 `data/idea3/chartgen_plotly_frozen.pt`（features/sample_ids/
  gt_types/is_misleading/hidden_dim=3584）。
- 實得 **(800, 3584)，pos 400 / neg 400，err=0**（完全 1:1 配對）。

### Step 2 — A vs B 評估（`experiments/idea3/eval_chartgen_transfer.py`，鏡像 `eval_real_transfer.py`）

- A/B head 用 `build_AB` / `train_select` / `best_youden`（**直接 import 自 `eval_real_transfer.py`**，
  與真實圖實驗 byte-identical）：run_ablation recipe + GATE-3 plan-seeds {1000,2000,3000}，
  best-epoch 選在合成 plotly test（與 GATE 3 一致）。3 plan-seed × 3 head-seed = **9 runs**。
- 指標：L1 ChartGen best-Youden BalAcc + AUC、L2 合成 plotly 對照、L3 ChartGen 上的 max-prob 分數
  AUC + pos/neg 平均分（崩塌探針）。

### 預登記 GATE（跑前寫死，`decide_verdict`，decision-table 已 unit-test 12/12）

「不崩」要求**兩個 head** 的 AUC 都 > 0.60（plotly 假設 head B 不能是崩的那個）；先檢查 L2 對照仍帶 shift：

```
L2 control dBalAcc <= +0.02                          -> CONTROL_FAILED（重建 head 不帶 shift，無claim）
both AUC < 0.50                                       -> INCONCLUSIVE（連乾淨圖都崩 → head capacity）
min(AUC_A,AUC_B) 不 > 0.60（weak/straddle）           -> INCONCLUSIVE
both AUC > 0.60 & L1 dBalAcc > +0.02 & >=6/9 同向      -> STRONG
both AUC > 0.60 & |L1 dBalAcc| <= 0.02                -> BOUNDARY（合成渲染器指紋）
both AUC > 0.60 & L1 dBalAcc < -0.02                  -> REVERSED
both AUC > 0.60 & L1 dBalAcc > +0.02 but < 6/9 同向    -> MIXED
```

---

## 結果

### 三層表

| 層 | 指標 | A (mpl-only) | B (mpl+plotly) | Δ = B − A |
|----|------|--------------|----------------|-----------|
| **L1 主測** | ChartGen-Plotly best-Youden BalAcc | 0.6732 | 0.7300 | **+0.0568**（9-run nested sd 0.0127；**plan-seed sd 0.0037**） |
| **L1 方向** | 同向 run | — | — | **9/9**，plan-seed **3/3**（+0.052 / +0.057 / +0.061） |
| **L2 對照** | 合成 plotly test BalAcc Δ | — | — | +0.0419 ± 0.0266（control_reproduced=True） |
| **L2 transfer** | cg Δ / synth Δ | — | — | **1.36**（ChartGen 上 shift 甚至略大於合成對照） |
| **L3 崩塌探針** | max-prob AUC | **0.710** | **0.778** | 皆 > 0.60 → **不崩** |
| **L3 分數** | pos / neg 平均分 | 0.741 / 0.563 | 0.704 / **0.440** | — |

### 9 runs 全表

| plan | head | A | B | Δ | AUC_A | AUC_B | synth Δ |
|------|------|------|------|------|-------|-------|---------|
| 1000 | 42 | 0.6613 | 0.7113 | +0.0500 | 0.703 | 0.758 | +0.0474 |
| 1000 | 43 | 0.6713 | 0.7125 | +0.0413 | 0.709 | 0.752 | +0.0229 |
| 1000 | 44 | 0.6525 | 0.7175 | +0.0650 | 0.687 | 0.765 | +0.0435 |
| 2000 | 42 | 0.6288 | 0.6762 | +0.0475 | 0.663 | 0.719 | +0.0566 |
| 2000 | 43 | 0.6562 | 0.7025 | +0.0463 | 0.668 | 0.744 | +0.0994 |
| 2000 | 44 | 0.6400 | 0.7175 | +0.0775 | 0.674 | 0.752 | +0.0452 |
| 3000 | 42 | 0.7238 | 0.7700 | +0.0462 | 0.765 | 0.831 | +0.0165 |
| 3000 | 43 | 0.7125 | 0.7750 | +0.0625 | 0.761 | 0.839 | +0.0454 |
| 3000 | 44 | 0.7125 | 0.7875 | +0.0750 | 0.761 | 0.839 | −0.0001 |

**9/9 ΔBalAcc 為正、9/9 AUC_B > AUC_A、9/9 兩 head 皆 AUC > 0.60。** 極度 robust。

### GATE 判定：🟢 STRONG

> L3 not-collapsed（both AUC > 0.60, min 0.710），L1 dBalAcc +0.0568 > +0.02，dir 9/9：
> renderer-shift 泛化到第三方乾淨 Plotly，不只我們自己渲染器的指紋。

---

## 機制解讀：B 的優勢來自「不對乾淨 Plotly 過度警報」

B（含 plotly 訓練）的**正樣本**平均分（0.704）其實**略低於** A（0.741），但 B 的**負樣本**平均分
**大幅較低**（0.440 vs A 的 0.563）。也就是說 B 的 BalAcc 優勢來自**對乾淨 Plotly 圖的更佳校準**——
看過 plotly render 的 head 學會「乾淨 plotly 圖長什麼樣」，所以**不會對它誤報**，pos/neg 分離度
（B 0.264 vs A 0.178）更寬。這正是 renderer-shift 的作用機制：把 plotly 渲染加進 Blue 訓練分布，
降低它在 plotly 上的 false-positive，正是 8b53b57 在 Misviz-real 上**因 over-flagger 崩塌而看不到**
的那個效果。

---

## 三方對照（GATE3 / 真實圖 / ChartGen）

| 實驗 | 測試集 | A | B | ΔBalAcc | 方向 | Blue 是否崩 | 判定 |
|------|--------|------|------|---------|------|-------------|------|
| GATE 3（c1ba760） | 合成 plotly 自測 | 0.706 | — | **+6.9±4.1pp**（size-matched） | 3/3 | 自測，無崩塌問題 | 🟢 |
| 真實圖（8b53b57） | Misviz-real（混渲染器） | 0.507 | 0.504 | **−0.35pp** | **0/9** | **崩**（AUC 0.43，over-flagger） | 🟡 floor |
| **ChartGen（本實驗）** | 第三方乾淨 Plotly | 0.673 | 0.730 | **+5.68pp** | **9/9** | **不崩**（AUC 0.71/0.78） | 🟢 **STRONG** |

三者合起來說一個完整故事：合成自測有 shift（+6.9pp）；真實混渲染器圖**因 floor effect 看不到**
（ΔBalAcc≈0 但兩 head 都 AUC 0.43 崩塌、無 headroom）；在一個 Blue 不崩塌的**第三方乾淨 Plotly**
條件下，shift **以完整強度回來**（+5.68pp、9/9、transfer 1.36）。→ **renderer-shift 是渲染器層級的
真實效果，不是我們合成渲染器的指紋**；Misviz-real 的 null 由 floor effect（牆①+牆④）造成。

---

## 誠實邊界（預登記 + review 補充）

1. **仍是程式生成圖**：ChartGen 不是 Misviz 那種街頭海報圖 → 結論**限「第三方乾淨 Plotly 渲染」**，
   **不宣稱**解決真實世界混合圖偵測。
2. **我們重渲 csv（非原生像素）**：量到的是「真實資料分布 + 我們的 plotly renderer + 我們的 Red」。
   ChartGen 的貢獻是**資料/圖型分布**（第三方、非手挑 demo data），**非渲染器多樣性**。若要更強可加一條
   「直接用 ChartGen 原生 image」的 ablation（會混入它的 style，當補充不當主測）。
3. **paired within-table discrimination**：L1/L3 在**配對**（同一 table 的乾淨 vs 攻擊）樣本上計算 →
   量的是**同 table 內的攻擊辨識度**，不是 i.i.d. 不同 table 的泛化；這是刻意設計（攻擊=唯一變因），
   但因此數字**不可直接與 8b53b57 的 i.i.d. Misviz-real BalAcc 對比絕對值**——比的是 B−A delta。
4. **best-Youden-on-test 偏樂觀**：閾值掃在同一 ChartGen 集上，故 A/B 的**絕對 BalAcc 被高估**；但
   A、B 受**對稱**對待（同函式、同集），故 **B−A delta 公平**，delta 才是推論量。
5. **特徵 recipe**：鏡像 `extract_real_features.py`（= 8b53b57 真實圖實驗用的 recipe，故 ChartGen 數字
   與該實驗可比）。vs head 訓練用的 extractor 差兩軸：(i) masked-vs-plain mean——訓練時 batch=1 無 padding
   → masked==plain，且 batched eval 用 masked-mean 才正確；(ii) autocast bf16——step3 frozen-autocast
   control 量到 ~0.3pp 均勻偏移，且**A、B 對同一批特徵打分時偏移相同 → B−A delta 不受影響**。
6. **窄 combo**：A/B head 仍只練窄 combo → 絕對分數 ~0.5–0.7 級，重點是 B−A 不是絕對分。
7. **變異數**：9 runs 為 3 head-seed nested 在 3 plan-seed、且共用**同一個 ChartGen draw** → 9-run sd
   低估真實變異（eval-set sampling 變異是共享的、看不到）。**以 plan-seed sd（0.0037）為 headline**；
   單一 ChartGen draw 的抽樣變異未被任何 sd 捕捉。
8. **可重現性**：HF streaming 未 pin revision → 重 pull ChartGen 可能得到不同 candidate 集（同 seed
   仍決定 attack 選擇）；本次 audit 記錄 dataset 名 + seed=1000。
9. **無靜默截斷**：所有丟棄列都計入 drop bucket（見 Step 0）。

---

## 產出

| 類別 | 路徑 |
|------|------|
| 篩選/造圖+抽特徵腳本 | `experiments/idea3/build_chartgen_plotly.py` |
| 評估腳本 | `experiments/idea3/eval_chartgen_transfer.py` |
| 特徵 | `data/idea3/chartgen_plotly_frozen.pt`（800×3584，未入 git） |
| 圖 + manifest | `data/idea3/chartgen_images/`、`data/idea3/chartgen_manifest.json`（未入 git） |
| 結果 | `data/idea3/chartgen_transfer_result.json` |
| memo | 本檔 |

### 工程備註（給重跑者）
- **抽特徵勿設 `HF_HUB_OFFLINE=1`**：unsloth `from_pretrained` 會打 `model_info`，offline 模式即使權重已快取也會 `OfflineModeIsEnabled` 崩。本機有 HF 連線，直接跑（鏡像 `extract_real_features.py` 用法）。
- **build 與 extract 分兩次跑**（build 純 CPU、extract GPU）；`__main__` 用 `os._exit(0)` 跳過 pyarrow streaming generator 的 at-exit core-dump（間歇性，會用 signal exit code 掩蓋成功的跑），所有輸出在此之前已同步寫入。
- review 對兩支腳本做了 4-lens 對抗審查，修了 2 個 major（GATE 分支把大負/大正 delta 誤標「±0.02 noise band」；GATE 未先檢查 L2 control 重現 shift）+ 數個 minor；GATE decision-table 已 unit-test。
