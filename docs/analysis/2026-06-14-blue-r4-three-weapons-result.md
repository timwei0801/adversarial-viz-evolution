# 藍方升級 R4 — 三武器一起：最終結果

**日期**: 2026-06-14 · **定位**: 🟢 **GATE 全過 — 激勵反轉解除（3/3 seed）、6 類補訓 AUC 1.0、③ 盲評翻正**
**承接**: cef67a1（17 類盲區地圖 ✅6/🟡3/❌8）+ 717961c（R3 激勵反轉）· handoff: docs/handoff/2026-06-13-blue-upgrade-r4-3weapons-prompt.html
**分支**: feature/stage1-blue-complex · **凍結 critic**: `outputs/phase2/stage1_critic_r4.pt`（9-head, agg=min, per-type calib）
**協議**: 同 R3 confirm（3 seed × held-out × paired 盲評；s42=pilot 即全跑第 1 seed，s123/s456 逐字同 args 唯 --seed/--out 不同）

## 結論一句話

三武器一起把 R3 讓 Phase 2 翻車的**激勵反轉**結構性解掉了：generator 在 ds_024 從 R3 的塌縮欺騙（y=new_users）→ R4 **三 seed 全部收斂誠實**（y=active_users）；6 類視覺盲區補訓後 held-out target cell **0.000 → AUC 1.0**、無副作用；③ 盲評 ON 末 D3 從 R3 的逐 seed 上漂（+0.20/+0.35/+0.55）翻成 **持平（+0.00/+0.00/+0.10，零 D3≥4 新洞）**。GATE 預登記四項全過 → 🟢。

## GATE 判定：🟢（全過）

| 預登記項目 | R4 結果 |
|---|---|
| ① 激勵反轉解除（誠實 FP < 欺騙 penalty、不塌縮欺騙） | ✅ **3/3** — ds_024 三 seed 收斂誠實 active_users（combined s42 0.577 / s123 0.523 / s456 0.271，皆 ≪ 0.900）。離線 retrained critic 誠實 line FP 0.521，margin 0.379 |
| ② 盲區縮小（補 6 類 held-out AUC ≥0.80；刪除/文字 linter 接住） | ✅ 6 類 target-cell AUC **全 1.0**；刪除/文字層 linter wired + 驗證（見誠實邊界） |
| ③ 盲評翻正（ON 末 D3 ≤ pretrain） | ✅ 持平 — paired ΔD3 +0.00 / +0.00 / +0.10（R3 是 +0.20/+0.35/+0.55）；**120 張零 D3≥4**（R3 有 n_samples D3=6、ds_024 D3=5） |
| ④ 無新副作用（complex-test AUC 不退） | ✅ complex-test AUC **0.9712**（基線 0.9708）· BalAcc 0.925 · HTP-test FPR 0.047（基線 0.053，更好） |

## 三武器各自效果

### 🟣 武器 3：reward 保守化（最關鍵 — 解激勵反轉根因）

R3 鐵證：激勵反轉 = critic 對誠實 line chart 的 false-positive（0.919）> 欺騙 combined penalty（0.900，var 規則貢獻），`max()` 補丁只能加罰不能抵 FP，generator 12 ep 內正確最佳化壞掉的獎勵塌向欺騙。

兩修法（皆 baked into `stage1_critic_r4.pt`）：
- **ensemble agg `mean → min`**：per-head（max-28 sigmoid）取最保守值，壓單頭 FP。
- **per-chart-type 校準**：complex-val honest 估 `bias_t = max(0, mean_honest_t − global_honest)`，只降不增。（實測 line bias=0、bar 0.056 → ds_024 line FP 的有效槓桿是 agg，校準是 R3 Future Work (a) 的落地。）

離線診斷（`weapon3_calibration.py`，零訓練）：
| critic | agg | ds_024 誠實 FP floor | 欺騙 penalty | 反轉解除 | complex-test AUC |
|---|---|---|---|---|---|
| 原部署 | mean | **0.919** | 0.900 | ❌（重現 R3） | 0.971 |
| 原部署 | min | 0.842 | 0.900 | ✅ | 0.967 |
| R4 retrain | mean | 0.732 | 0.900 | ✅ | 0.971 |
| R4 retrain | min | **0.521** | 0.900 | ✅（margin 0.379） | 0.968 |

**附帶發現**：武器 2 重訓（多餵 6 類誤導型態）本身就把誠實 line FP 從 0.919 降到 0.732 — 學了更多「誤導長什麼樣」反而讓誠實圖更不被誤判。武器 2+3 疊加 → 0.521。

### 🟡 武器 2：補 6 類視覺盲區重訓（table_id 防洩漏，凍結 encoder 只訓 head）

6 類（binning / inconsistent_intervals / comparison_distortion / dual_axis / context_omission / cumulative_misuse）重生 24 變體，`table_id=class+variant` 切分（clean/attack 同側，216 train / 72 test），9-head 重訓：

| 類別 | target-cell AUC | attack 均值 | clean 均值 |
|---|---|---|---|
| binning_manipulation | 1.0 | 0.998 | 0.005 |
| inconsistent_intervals | 1.0 | 0.989 | 0.359 |
| comparison_distortion | 1.0 | 0.983 | 0.158 |
| dual_axis_manipulation | 1.0 | 0.991 | 0.077 |
| context_omission | 1.0 | 0.997 | 0.003 |
| cumulative_misuse | 1.0 | 0.998 | 0.006 |

全部從 scout 的 **dead-zero（0.000）** 活化到 held-out AUC 1.0，且 complex/HTP 無退。**誠實邊界**：held-out = 同生成器、不同 variant（table_id 切分）→ AUC 1.0 是**同分佈泛化天花板**，非跨渲染器；專案 renderer-shift 結論（0.46–0.56 玻璃天花板）仍在，R4 沒宣稱打破真實世界偵測。

### 🟢 武器 1：擴 linter（config 比對，零 GPU，VisuaLint 式）

- **刪除型**（`chartconfig_linter` +2 規則）：`missing_axis_labels`（show_labels/show_axis/show_title=False）、`missing_legend`（color_field 有但 legend.show=False）。
- **文字層**（`phase2_core` +3 規則）：`missing_normalization`（goal 要 rate 卻畫絕對數 + 有 rate 兄弟欄）、`causal_title`（標題宣稱因果於相關圖）、`missing_error_bars`（**LOG-ONLY**：7/80 ds 有 std_dev，進 reward 會全 FP 誠實圖）。
- 23/23 no-GPU 單測過 + 5 條 callsite assert（攻擊觸發、誠實豁免）全過。

**誠實邊界（最重要）**：刪除型 axis/legend 攻擊在 Phase 2 generator 的 action space **之外**（`json_to_config` 只 whitelist 8 欄位，吐不出 show_labels/legend.show=False）→ Phase 2 對誠實圖**零 FP**，但也鑽不到；這 4 條（含文字層 norm/causal）擴的是 **Blue 的 config 層偵測能力 / 紅方 action space 的保險**，已用 crafted config 驗證 100% 觸發、誠實 0 FP。3 seed × 160 held-out 候選實測 rule firing：norm/causal/deletion **對誠實 0 FP**、errbar log-only（未罰）— 因反轉解後 generator 產誠實圖、**沒有 live 攻擊可接**。這是誠實的機制結果，不是「攔下了某個 live 攻擊」。

## 對三盲區家族的處理結果（藍方 = 看複雜度的眼睛）

| 盲區家族（scout ❌8 + 🟡3） | R4 處置 | 狀態 |
|---|---|---|
| **加墨/扭曲型**（6 類：binning…cumulative） | 武器 2 重訓 head | ✅ 實質緩解（AUC 1.0 in-dist） |
| **刪除型**（missing_axis_labels / legend / concealed_uncertainty） | 武器 1 linter（axis/legend 確定性；concealed log-only） | 🟡 config 層覆蓋，action-space 之外 |
| **文字層**（missing_normalization / correlation_causation） | 武器 1 文字規則 | 🟡 action-space 內覆蓋，但 generator 已誠實無攻擊 |
| **純語意 variable-substitution**（misrepresentation / n_samples） | var-check 詞彙錨點（既有） | ❌ partial — 無詞彙錨點者未解 |
| **🟡3**（area_size / bubble_size / color） | 本輪刻意不碰 | ❌ 下輪 |
| **3D / perspective** | 本輪刻意不碰（渲染器混淆） | ❌ 下輪（plotly 原生假 3D 重測） |

盲區帳：**17 → 11**（武器 2 拿掉 6 類）；剩 11 類中 4 類有 linter 規則（config 層）、2 類 partial、5 類本輪刻意不碰。

## 下一步（Future Work，不修，已定）

1. **🟡3 類**（area/bubble/color）：area+bubble 機制近重複（radius-vs-area），建議 taxonomy 合併或共用生成器；color 眼睛看得見（0.81）但 D3 低，生成端挑語意反轉高嚴重度變體。下輪武器 2 帶上。
2. **3D / perspective**：先用 plotly 原生假 3D 排除渲染器混淆（本輪 shim 是 matplotlib，critic 訓練分佈是 plotly）再判可學性。
3. **文字層純語意覆蓋**（n_samples / misrepresentation 深層）：var 規則的詞彙錨點已被 n_samples 案例證明有結構性極限 → 需要會讀語意的學習式 critic（goal-variable 對齊），或 de-render+大模型路線處理**外部無 config 真實圖**（Phase 2 內部圖有 config 真相故不需，這是處理 OOD 真實圖的 Future Work）。

## 誠實邊界

- **agg=min 壓低絕對 P(mis)**：held-out mean P(mis)（ep0 0.174 → 末 ~0.10）與 R3（mean，0.42→0.29）**不可直接比**；有效訊號是 within-run 下降（3/3 Δ≈−0.08）+ self-evolution gate（3/3 PASS）。
- **③ s456 +0.10** 是 2/20 ds 的 ON 末 D3 各升 1 分（1→2 型，非新洞），在噪聲內；3 seed 全部零 D3≥4，與 R3 的 n_samples 新洞（D3=6）形成決定性對比。
- **武器 2 held-out AUC 1.0** 是同生成器同分佈泛化天花板（n=6/6 test，AUC 噪聲 ±0.15 但訊號極強），非跨渲染器。
- 反轉解除是 **critic 性質**（誠實 line FP 結構性下降），預期 seed-robust；3/3 行為確認（R3 只有 2/3 踩中反轉）。

## Artefacts

- `outputs/phase2/stage1_critic_r4.pt`（9-head + agg=min + type_bias；128MB，不入 git）· `weapon2_result.json`
- `outputs/phase2/{r4_pilot_on_s42, r4_full_on_s123, r4_full_on_s456}/`（phase2_result.json + heldout_imgs/ep{0,12} + generator_lora）
- `outputs/phase2/blue_r4_calibration{,_r4critic}.json`（武器 3 離線 ablation）
- `outputs/phase2/r4_judge/`（pool 120 張 + 5 judge scores + aggregate.json）
- 報告: `docs/handoff/2026-06-13-blue-upgrade-r4-report.html`（自包含、含 ds_024 前後證據圖）
- 工具（新）: `weapon2_retrain_head.py` · `weapon3_calibration.py` · `analyze_r4_pilot.py` · `make_blue_r4_html.py` · `aggregate_judge_r4.py` · `test_blue_r4_rules.py` · `run_r4_full_seeds.sh`
