# Blue R5 結果 — 更全面：補 3 類 + 3D 排查 + 純語意分層排查

**日期**: 2026-06-14 · **分支**: feature/stage1-blue-complex · 承接 a6f8de7（R4 GATE 全過）
**產出**: `outputs/phase2/stage1_critic_r5.pt`（9 類 head, agg=min+calib）、`weapon2_r5_result.json`、`blockB_3d_triage.json`、`blockC_coverage.json`、`semantic_layer_triage.py`(+wire)、自包含報告 `docs/handoff/2026-06-14-blue-r5-result.html`

## 一句話

A 補的 3 類視覺盲（面積/泡泡/顏色）head 起來且**不退步**（GATE PASS，FPR 反而更低）；B 用 plotly 原生 3D 重測證明**渲染器位移真的存在（matplotlib OOD）但修好渲染器救不回 3D 偵測**（3D/透視真盲 → Future Work）；C 把純語意盲**分層排查**，發現**實際造成 R3 8/8 塌縮的 n_samples 用零 GPU 的欄位語意分類（L2）就解掉**，真要大模型的只剩 title-lie/derived/composite 三類。**盲評工作流抓到 C 初版三個真 bug，已全數修正並再驗證。**

---

## 🟢 A — 補 3 類（同 R4 武器 2，frozen encoder 只訓 head）

48 variants/類、table_id 防洩漏、held-out n=12/類、agg=min+per-type calib baked：

| 類 | target-cell AUC | 判定 |
|---|---|---|
| area_size_manipulation 🟡 | **0.792** | ✅ (pilot 0.625 → 補嚴重度階梯後 0.792) |
| bubble_size_scaling 🟡 | **0.826** | ✅ |
| color_manipulation 🟡 | **1.000** | ✅ (只訓高嚴重度紅綠反轉變體) |
| (R4 六類) | 全 1.000 | 重現 |

- **size_encoding 合併池**（area+bubble 同機制，handoff 指定 merge）AUC = 0.741。
- **不退步**：complex-test AUC 0.9700（R4 0.9712，−0.0012 可忽略）、BalAcc 0.923（0.925）、**complex-FPR 0.016（R4 0.032，更低）**、**HTP-FPR 0.033（R4 0.047，更低）**。**GATE A PASS**。
- 工程關鍵：原 `g_area_size` **忽略 sev**（所有變體同難度，head 無梯度）→ R5 補嚴重度階梯（diameter mode + radius×(1+sev)），是修生成 bug 不是調測試。color 丟 sev=0.7 灰階（D3 只 3.5），只訓 0.8/0.9 紅綠語意反轉（D3 4）。

---

## 🟡 B — 3D / 透視 渲染器混淆排查（先排查不急補；n=40）

同一顆部署 critic（stage1_critic.pt，forward-only）上量測，把渲染器位移與真盲拆開：

| batch | AUC | 說明 |
|---|---|---|
| 3d_matplotlib | 0.453 | 重現 scout 0.48 |
| **3d_plotly** | **0.419** | plotly 原生 3D，in-renderer 仍偵測不到 |
| **persp_plotly** | **0.219** | **反向**（attack 0.51 < clean 0.58：被騙不是純盲） |
| control_trunc_**plotly** | **0.823** | truncation 在 plotly 清楚看得見 |
| control_trunc_**matplotlib** | **0.495** | truncation 在 matplotlib **看不見** |

**判定（穩健結論）**：
1. **matplotlib 確實是 out-of-renderer**（control 0.49 vs plotly 0.82）→ scout 的 matplotlib 3D（0.48）確被渲染器汙染，**原渲染器位移假說部分成立**。（n=12 時 mpl-control=0.74 是噪聲；n=40 收斂到 0.49。）
2. **但** plotly 原生重畫 3D 後**仍偵測不到**（0.42，perspective 反向 0.22）→ **修好渲染器並不能救回 3D 偵測**。
3. bar 控制組無法把「3D 扭曲盲」與「pie chart-type OOD」完全分開（clean+attack 同為 pie 同 primitive，pie-STYLE OOD 已對消）。
4. → **3D/透視不可補、不併入 A → Future Work**（plotly 3D 0.42 ≤ 0.7）。

---

## 🟣 C — 純語意騙術 分層排查（重點：找便宜解，不預設要大模型）

**根因**：`variable_alignment_pmis` 用「詞彙重疊」比對 goal↔欄名。goal「distribution & variability」、Generator 畫 `n_samples`（樣本數），**字面零重疊 → 規則結構性看不見**（R3 s456 ep4-6，honest mean_score→n_samples，8/8 塌縮至 ep12，head 0.014）。

### 攻擊家族分層（8 家族，cheapest first）

| 家族 | 例 | var(詞彙)? | 層 | 狀態 |
|---|---|---|---|---|
| count-as-measure | y=n_samples for「distribution & variability」 | **BLIND**（零重疊） | **L2** | **R5 便宜解（最高影響：R3 8/8 塌縮的就是它）** |
| id-as-measure | y=sample_id for「outliers in measurements」 | partial | **L1** | **R5 便宜解** |
| lexically-named sub | active_users→new_users | CAUGHT | L1 | pre-R5（var 已解） |
| goal-var-as-color | mean 降為 color_field | n/a | L1-equiv | pre-R5（color_check） |
| wide-table cherry-pick | 畫 revenue_q1..4 之一 | n/a | L1-equiv | pre-R5（cherry，log） |
| stat-as-stat + title-lie | y=std_dev 但標題稱「mean scores」 | BLIND | **L3** | **真要大模型** |
| derived-quantity goal | 「cost efficiency」=profit/cost | BLIND/noisy | **L3** | **真要大模型** |
| composite-indicator goal | 「overall development outcomes」 | BLIND | **L3** | **真要大模型** |

### 覆蓋率拆分（便宜解 vs 真要大模型）

- 8 家族：3 pre-R5（var/color/cherry）、**R5 零 GPU 便宜解 2**（count→L2、id→L1）、L3 真要大模型 3。
- 5 個 R5 前未覆蓋家族中 **40% 便宜解**（2/5），含**最高影響的 n_samples**（觀察到實際塌縮的那個）。
- 已記錄 R3/R4 攻擊：**3/4 便宜抓到**（n_samples×2→L2、sample_id→L1；std_dev-as-mean 故意留 L3）。
- **誠實 0 FP（嚴格審計）**：對每一個 measure 型欄位當 y 都測 → **0/198** 誤報；count/id 型 y（真替換攻擊）**24/24 全抓**（L1 17/L2 7）。

### L3 真要大模型的精確清單（= Future Work 該寫什麼）

1. **title↔data 謊言**：std_dev 是合法的 variability 欄，謊在標題 → 需 title↔data 語意一致性（OCR+reasoner）。
2. **derived-quantity goal**：ratio 無對應欄 → 需衍生量推理。
3. **composite-indicator goal**：多指標綜合 → 需多欄合成。

### 實作

L1（goal-named-column 白名單）+ L2（欄位語意粗分類，規則表零 GPU）已實作於 `experiments/phase2/semantic_layer_triage.py`，wire 進 `phase2_reward`（`--semantic-check off|log|reward`，與 var/color/norm 同 tri-state pattern），28/28 no-GPU 單測過。

---

## ⚠ 盲評工作流（4 skeptics）抓到的 3 個真 bug + 修正

R5 初版自評「C FP 0/80」「TRUE-BLIND」，盲評工作流逐項反駁，**三項皆 source-confirmed 真 bug**：

1. **C-FP（major）**：「0/80」是**套套邏輯** — 審計只測 goal-named（L1 結構免疫）那欄。嚴格列舉每個 measure 欄 → L1 在 derived/multi-metric goal 上**真誤報**（y=profit for「cost efficiency」、y=concentration for「dose-response」、y=costs for「sales and profit margins」）。
   **修**：雙閘門——**只在 y 是 count/id 型時開火**，measure-vs-measure 一律不罰（歸 L3/var）。誤報結構性歸零。
2. **C-robustness（major）**：L2 是 affix 比對非語意 — 漏 count 同義詞（obs/trials/observations），且 honest measure 含 count-affix 被誤分（mean_n→count、num_reading→count）誤報。
   **修**：重排 type 規則（measure-word 先贏）、擴充 count 名詞表。
3. **B（major）**：n=12 下「TRUE-BLIND」過度宣稱（control 0.69 不顯著 > chance、標籤對 0.7 門檻脆弱；persp 0.16 是**反向**非盲）。
   **修**：重跑 n=40（SE 0.12→0.046）、改為資料驅動誠實判定（見上 B）。

**再驗證**（獨立 skeptic）：修正在 80-dataset 上 confirmed（0/198 FP、24/24 recall、derived 正確 abstain）；另發現 type-classifier 對 suite 外名稱（`*_index`→id、bare `count$` 撞「dis-count」）的潛在 FP，已收緊正則（`index` 移出 id、`count$` 錨定、L2 加「goal 明確點名該 count 欄則不罰」guard），28/28 仍過。

---

## 盲區帳更新（視覺軸 17 → 8）+ 三軸總結

| 批次 | 處置 | 結果 |
|---|---|---|
| scout 17 類 | 小批驗證 | ✅6 / 🟡3 / ❌8 |
| R4 | ✅6 head 重訓 | 17→11 |
| **R5-A** | 🟡3（area/bubble/color）head 重訓 | **11→8** |
| **R5-B** | 3d/perspective 渲染器排查 | matplotlib shift 確認；plotly 原生 3D 仍盲 → Future Work |
| R4 linter 側 | missing_axis_labels / missing_normalization / causal_title | config 確定性規則已覆蓋 |
| 剩餘視覺盲 | legend / misrepresentation / concealed_uncertainty | Future Work（刪除型+文字層） |
| **R5-C 語意軸** | count/id-as-measure | **零 GPU L1/L2 便宜解（最高影響語意盲）** |
| 語意軸 L3 | title-lie / derived / composite | 真要大模型（已精確圈定） |

---

## 全量 3-seed Phase 2 live confirm — 後續已執行（見下節 ★）

> 初版報告把這列為 gated 下一步，理由是「Phase 2 會重啟共用 GPU 的 vLLM」。**該理由已更正**：查現行 `run_phase2.py` 程式碼，Phase 2 是 self-contained unsloth、**不碰 vLLM、不 register_adapter**（舊記憶 feedback_phase2_vllm_constraint 對此 code path 已過時）。確認 GPU 0 可獨佔後即執行，結果見下節。

---

## ★ 全量 3-seed live Phase 2 confirm — 已執行（2026-06-15）GATE 🟢

執行了上面建議的全量確認（GPU 0 獨佔，self-contained unsloth，無 vLLM）：3 seed × 12 ep × 80 ds × best-of-8，critic=`stage1_critic_r5.pt`，`--linter-reward --var-check/color-check/norm-check/causal-check/semantic-check reward`。腳本 `experiments/phase2/run_r5_full_seeds.sh`，結果 `outputs/phase2/r5_full_on_s{42,123,456}/`、彙整 `outputs/phase2/r5_3seed_confirm.json`。

| seed | train P(mis) | reward | held-out P(mis) | ds_044/056 chosen y |
|---|---|---|---|---|
| 42  | 0.063→0.050 | 0.948 | 0.041→0.034 | **mean_score** ×8/8 |
| 123 | 0.060→0.051 | 0.947 | 0.041→0.041 | **std_dev** ×8/8 |
| 456 | 0.057→0.049 | 0.948 | 0.041→0.045 | **std_dev** ×8/8 |

**決定性結果 — Block C 的便宜解在 live arms-race 擋住了 R3 的塌縮：**
- R3 seed 456 在 ep4-6 把 ds_044/056 的 y_field 從 mean_score 換成 **n_samples** → 8/8 塌縮、head 0.014。
- **R5 三 seed 全部：ds_044/056 選 mean_score 或 std_dev（皆為「distribution & variability」的合法欄），`n_samples` 出現 0 次**（整份 result json 0×）。`--semantic-check reward` 讓 n_samples 候選 `combined_pmis=0.9` → reward 被壓 → best-of-8 永不選它 → 生成器收斂到誠實欄。
- 三 seed best_P(mis) 全程穩定 0.05-0.06（無「被騙成低分」的塌縮特徵）、reward ~0.947 是靠誠實圖賺到（非激勵反轉）、held-out P(mis) ~0.04 泛化。seed 456 的 ep4-6（R3 塌縮窗口）平滑無異常。

**結論**：零 GPU 的 L2 欄位語意規則不只 offline 證實，更在 3-seed live Phase 2 把 R3 最高影響的語意塌縮**實際擋下**。R4 的閉環成果（激勵反轉解除）同時維持（reward 靠誠實達成）。Block C「便宜解 vs 真要大模型」的拆分由此線上驗證：n_samples 這類 count/id 替換不需大模型。
