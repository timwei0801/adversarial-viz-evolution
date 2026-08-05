# Oracle 線根因 forensic 重查 — 釘死「跨輸入塌縮」真因 + 判定 scatter 乾淨與否

**日期**: 2026-06-01
**分支**: `feature/v25-oracle-input-relative-severity`
**資料源**: `outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl`（240 列 = 30 ep × 8 rollouts；**唯一**的 per-rollout 記錄，沒有 `rvuln_rollouts.jsonl`）
**腳本**: `experiments/oracle_audit/`（每項一個可審查腳本 + JSON 輸出；無私有臨時查詢）
**觸發**: 6-agent 對抗稽核對上一輪「跨輸入塌縮 = Blue over-flag pie/box」結論提出三個破綻 + 兩個造假 artifact + 最大威脅 ALT-1。

---

## TL;DR（三個指定問題的判定）

1. **真正的根因 = 組合，但主次明確：**
   - **主因（全域、可量化）= oracle 的 `r_vuln` 死區（ALT-1，CONFIRMED）。** 100 列零梯度中 **oracle 佔 63（+8 "both"）≈ 71%**、render 失敗 22%、**純 Blue over-flag 只佔 7**。死區是全域的（box 96%、pie 50%、scatter 32%、line 25%，連 bar 都 15%），不是 pie/box 專屬。
   - **次因（pie 專屬、機制已釘死）= Blue over-flag，但不是 max-pooling，是「學到 pie→`chart_type_mismatch` 偽關聯」。** 乾淨 pie 探針：24/25 在 `chart_type_mismatch` 上以 conf 0.93 誤觸發。pie 上 Blue **100% conf>0.8、0/28 被騙**，把 r_learn 壓到 ≤0.07（壓制而非歸零）。
   - **破綻 #A（max-pooling 假象）= FALSIFIED。** 全 75 張乾淨圖的 **28 維 sigmoid 平均 = 0.03–0.07（不是 ~0.5）**，0 張落在 diffuse-floor。「0.53 信心」來自單一飽和 sigmoid，不是 28 維彌散。
   - **破綻 #B（fallback 汙染）= CONFIRMED + 量化。** 240 列中 **19 列（8%）的 blue_conf 是 keyword 啟發式（不是 Blue 訊號）**，外加 22 列 render 失敗；上一輪那張梯度表完全沒排除這些。

2. **scatter 乾淨嗎 = UNCERTAIN（明確排除 ARTIFACT，但不到 SUPPORTED）。** 兩件事要分開講：
   - **「不是 max-pooling artifact」= 確立**：乾淨 scatter 探針 mean28=0.026、median gap=0.639 → 單型 `inconsistent_intervals` 真實觸發，**絕非 0.53 雜訊地板**；且是真實**活躍對抗臂**（`r_learn_eff` 方差 0.037 ≈ bar/line/area 量級，pie 0.0004、box 0.0 的 ~100×/∞×；max 0.69；Blue 漏抓率 46%，Wilson 95% [0.29, 0.65]）。
   - **「輸入是否乾淨」= UNCERTAIN**：乾淨 scatter 探針自身判定 = **MIXED**（25 張中 confident_clean 只 1、genuine_overflag 12、mixed 12、diffuse_floor 0），mean max-conf 0.68 → Blue 對**乾淨** scatter 也輕度過觸發 `inconsistent_intervals`。所以不能宣稱 scatter「乾淨」；只能說「對抗臂是真的、不是 artifact，但 Blue 在 scatter 上亦非良好校準」。（上一輪若標 SUPPORTED 即為過度宣稱 — 本次依探針自身 MIXED 判定下修為 UNCERTAIN。）

3. **修正上一輪 memo（見 §6）**：那張無腳本梯度表的中段是統計雜訊；「pie mean conf 0.918」是錯的（真值 0.994）、與 0.027 無矛盾；「box over-flag」歸錯因（box 是 oracle 死區）；「跨輸入塌縮 = Blue over-flag」降級為「主因是 oracle 覆蓋，Blue over-flag 是 pie 專屬次因」。

> **GATE 2 本身（Red 不跨輸入分支，p=0.576）仍然穩固** — 本次只重查「為什麼塌縮」的歸因，沒有動搖「有沒有塌縮」的結論。

---

## 1. 管線機制（先把 blue_conf 從哪來釘死）

`src/training/lora_subprocess_worker_grpo_red.py` 在計獎時（行 750-757）：

```python
if real_blue_result is not None and not real_blue_result["fallback"] and "confidence" in real_blue_result:
    blue_conf = float(real_blue_result["confidence"])      # 真 head 輸出
else:
    blue_conf = _approximate_blue_confidence(obj, completion, render_success)  # keyword 啟發式
```

- **真 head 輸出** = 28 個 per-type **sigmoid 取 max**（`blue_inference_server_head.py:774-775`，`probs.argmax()`），在 **bf16 autocast** 下（掛了 vision-LoRA，行 213/273）→ 值被量化成 bf16（[0.5,1) 是 1/256 的倍數…）。
- **`_approximate_blue_confidence`**（worker 506-537）是**對 Red 自己文字**的 keyword 啟發式，**完全不是 Blue 訊號**：`if not render: 0.9; else min(0.3+0.5*sev, 1.0)`，`sev=min(0.25·high+0.15·mod,1)`。輸出永遠是乾淨 float64：`0.3+0.125h+0.075m`（≤0.8）或 0.9。

**關鍵**：所有「Blue 沒看到真渲染圖」的路徑 — head 回 `fallback=True`（matplotlib 渲染失敗 `head.py:742-756`）、head forward 例外（`head.py:791-801`）、HTTP 失敗（worker:588-602）— **全部**讓 worker 改用 `_approximate_blue_confidence`。因此**單一判據**就能抓出所有汙染：blue_conf 落在 keyword grid 上 **且** 不是 bf16 值。

兩個**互相獨立**的判據（都在 `_audit_common.py`，並對 torch.bfloat16 做了 137 值 0 誤差的交叉驗證）：

| 判據 | 定義 | 抓到的東西 |
|---|---|---|
| `conf_source(c)` | c 在 keyword grid 上且非 bf16 → `fallback`；在 grid 上且 bf16 → `ambiguous`；否則 `head` | Blue 沒看真圖的列（**19 fallback / 4 ambiguous / 217 head**） |
| `is_render_fail(r)` | `r_learn==0` 但 `4c(1-c)>0`（tent 被強制歸零）→ worker `has_valid_mods=False` | Red 沒出有效 mod 的列（22 列） |

兩判據在 pie 的 3 個 render-fail-fallback 列上**獨立一致**（行印出 conf 0.45/0.70/0.80、r_vuln=1.0、r_learn=0），互相佐證偵測正確。

`r_learnability_eff = r_learnability × r_vuln`（worker 865）是**乘法 gate**：r_vuln≈0 時，blue_conf 做什麼都被乘成 0。這是破綻 #2，也是 ALT-1 因果可能在 oracle 不在 Blue 的結構原因。

---

## 2. 重查 1（GPU）— 殺死 max-pooling 假象 + 判定 scatter
腳本 `clean_chart_28dim_probe.py` / 輸出 `clean_chart_28dim_probe.json`

對乾淨（`misleader==[]`）Misviz-synth **test split** pie/scatter/bar 各 25 張，跑**完全相同的 step-4 critic**（`outputs/exp25cls_vlora/epoch_best/head.pt` + `lora_adapter`，bf16 autocast，GPU 1），dump 完整 28 維 sigmoid。

| 乾淨圖型 | n | mean max-conf | **mean of 28 sigmoids** | median top1−top2 gap | top argmax type | 判定 |
|---|---|---|---|---|---|---|
| pie | 25 | 0.928 | **0.058** | 0.131（2 型共振） | `chart_type_mismatch` 22/25 | GENUINE_OVERFLAG 24/25 |
| scatter | 25 | 0.682 | **0.026** | **0.639** | `inconsistent_intervals` 24/25 | 單型真觸發（無 1 張 diffuse） |
| bar | 25 | 0.761 | **0.036** | 0.739 | binning/intervals 混合 | GENUINE_OVERFLAG 20/25 |

**判定**：
- **max-pooling 假象 FALSIFIED**：若是 OOD 28-logit≈0 彌散，mean28 應 ≈0.5、gap≈0。實測 **mean28 = 0.03–0.07、gap 大（scatter 0.64）**，**0/75 落在 diffuse-floor**。「信心」來自**單一飽和 sigmoid**，是真實（但錯誤）的單型偵測，不是雜訊取 max。
- **pie over-flag 是真的，機制釘死**：head 學到「pie 形狀 → `chart_type_mismatch`」偽關聯，對 88% 乾淨 pie 以 conf 0.93 誤觸發。成因極可能是類別不平衡（Misviz pie 最稀有：clean 683 / 全 2056 vs line 19k；且有 "inappropriate use of pie chart" 標籤 690 筆）→ head 把「是 pie」當成「pie 誤用」。
- **scatter 不是 artifact**：乾淨 scatter 的 0.68 是單型 `inconsistent_intervals`（gap 0.639、mean28 0.026），**不是 0.53 地板**。保留：Blue 對乾淨 scatter 也輕度過觸發，所以 scatter 非「無瑕乾淨」，但**對抗臂是真的**。

---

## 3. 重查 2 + 4 — ALT-1（oracle 死區）vs Blue-story 的決定性區分
腳本 `pie_rvuln_blueconf_crosstab.py` / `rvuln_deadzone_by_type.py`

### 3.1 全域零梯度歸因（重查 4，100 列 r_learn_eff≤1e-6）
```
GLOBAL: oracle=63  render=22  both=8  blue=7   (dead 100/240)
```
- **oracle（r_vuln<0.01）佔 ~71%**（含 both），是壓倒性主因。
- **純 Blue over-flag 只佔 7%**（且另有 6 列 "both" 是 oracle 已先歸零、Blue 飽和只是多餘）。

逐型 `r_vuln<0.01` 比例與零梯度成因：

| type | bucket | r_vuln<.01 | 零梯度成因（oracle/blue/both/render） |
|---|---|---|---|
| **box** | noncart | **26/27 = 0.96** | oracle 26, blue **0**, render 1 |
| **pie** | noncart | 16/32 = 0.50 | oracle 10, blue **2**, both 6, render 3 |
| scatter | cart | 10/31 = 0.32 | oracle 10, blue **0**, render 5 |
| line | cart | 6/24 = 0.25 | oracle 6, blue **0**, render 1 |
| bar | cart | 5/34 = 0.15 | oracle 3, blue 2, both 2, render 2 |
| grouped_bar | cart | 5/33 = 0.15 | oracle 5, blue 2, render 3 |
| area | cart | 2/23 = 0.09 | oracle 2, render 3 |
| histogram | cart | 1/36 = 0.03 | oracle 1, blue 1, render 4 |

**cartesian 也有死區**（scatter 32%、line 25%）→ 死區是全域 oracle 覆蓋問題，不是 pie/box 專屬。**box 的塌縮 100% 是 oracle、0 是 Blue。**

### 3.2 pie/box 的 `{r_vuln≥0.4}×{conf>0.8}` 載重格（重查 2，僅 head 列）

| type | head_kept | sev_caught（嚴重∩Blue抓） | sev_unsure | best r_learn_eff | 判定 |
|---|---|---|---|---|---|
| **pie** | 28 | **12（非空）** | 0 | 0.069 | **genuine over-flag**：嚴重攻擊存在（r_vuln 到 0.95），Blue 全抓（conf 0.97-1.0），且**全 28 列無一 conf≤0.8** |
| **box** | 26 | **0（空）** | 0 | 0.000 | **ALT-1 oracle 死區**：box 根本沒有 r_vuln≥0.4 的列；Blue 在 box 上其實是分裂的（12 高 / 14 低），不是 over-flag |
| scatter | 26 | 4 | 6 | 0.688 | 活躍臂：嚴重∩Blue 不確定有 6 列，max r_vuln(unsure)=0.993 |

**判定**：
- **pie = genuine Blue over-flag**（載重格非空 12，Blue 對 pie 無條件高信心）。
- **box = oracle 死區（ALT-1 CONFIRMED）**，不是 Blue over-flag — box 根本沒有嚴重可用攻擊讓 Blue 去過觸發。上一輪把 box 列進「over-flag 梯度表」是歸錯因。

---

## 4. 重查 3 — 重建可審查的 blue_conf 梯度表（殺掉那張無腳本表）
腳本 `blueconf_by_charttype.py`（僅 `conf_source=='head'` 列，排除 fallback/ambiguous/render-fail，逐型印 n）

升冪 mean blue_conf（head 列）：

```
histogram 0.155 (n32) | line 0.371 (n23) | scatter 0.499 (n26) | area 0.558 (n20)
| box 0.621 (n26) | bar 0.703 (n32) | grouped_bar 0.714 (n30) | pie 0.994 (n28)
```

**相鄰階 Welch t 檢定 — 中段全部不顯著**：

| 相鄰對 | Δ | p | 結果 |
|---|---|---|---|
| histogram→line | +0.217 | 0.015 | **SIG** |
| line→scatter | +0.127 | 0.230 | n.s. |
| scatter→area | +0.060 | 0.625 | n.s. |
| area→**box** | +0.063 | 0.599 | n.s. |
| **box→bar**（稽核點名的 0.08） | +0.082 | **0.395** | **n.s.** |
| bar→grouped_bar | +0.011 | 0.884 | n.s. |
| grouped_bar→pie | +0.280 | <0.001 | **SIG** |

**判定**：上一輪那張「scatter 0.53 / box 0.63 / bar 0.71 / pie 0.95」的**中段是統計雜訊**（line→…→grouped_bar 每一階都 n.s.，含被點名的 box-vs-bar 0.08 差 p=0.395）。**只有 pie 是真離群**（28/28 head 列 ≥0.9、mean 0.9937、std 0.0067、histogram `[0,…,0,28]`，飽和而非「平均過觸發」）。

---

## 5. 重查 5 + 6 — 算術矛盾對帳 + scatter 可信度
腳本 `reconcile_arithmetic.py` / `scatter_fool_ci.py`

### 5.1 pie「0.918 vs 0.027」矛盾 = 解消（重查 5）
| 算法 | 全 pie（含 fallback） | head pie（真 Blue 評分） |
|---|---|---|
| mean blue_conf | 0.9554 | **0.9937** |
| mean(tent per row)（**正確**） | 0.1189 | **0.0248** |
| mean r_learnability（logged） | 0.0417 | **0.0248 ≈ 0.027** ✓ |

- 真 head pie conf = **0.994**，不是 memo 的 0.918；memo 的「r_learnability 0.027」其實對得上（= 逐列 tent 平均 0.0248）。**沒有矛盾** — 0.918 是不可重現的污染數字，應撤回。
- **pie head 列 conf<0.4（被騙）= 0/28**：Blue 在 pie 上**從未**被騙，每列 conf≥0.973。

### 5.2 scatter「fool」可信度（重查 6）
- **fool_A**（conf<0.4，Blue 漏抓）= **12/26 = 0.462**，Wilson 95% **[0.288, 0.645]**。（真值 46%，非 memo 的 29% — 29% 應是含 fallback 列或不同定義。）conf<0.4 需 28 維**全部**<0.4 → head 自信判「無誤導」→ 真漏抓，**不可能是 0.53 地板**。
- **fool_B**（r_learn_eff≥0.5，Red 拿到實質梯度）= 2/26 = 0.077，Wilson [0.021, 0.241]。
- **退化檢驗（型內 r_learn_eff 方差）**：

| type | var | max | %>0 | 活躍臂? |
|---|---|---|---|---|
| **scatter** | **0.0366** | 0.688 | 0.62 | ✅ |
| bar | 0.118 | 0.980 | 0.78 | ✅ |
| line | 0.047 | 0.665 | 0.74 | ✅ |
| area | 0.041 | 0.883 | 0.90 | ✅ |
| **pie** | **0.0004** | 0.069 | 0.39 | ❌ 退化 |
| **box** | **0.000** | 0.000 | 0.00 | ❌ 全退化 |

> 註：rvuln_all 每個 prompt 只記 1 個 rollout（非 GRPO 組內 8 個），故此處量的是**型內跨 prompt** 方差，不是組內 advantage 方差；但「scatter 有實質訊號差異、pie/box 沒有」的結論成立。

**判定**：scatter 與 cartesian 活躍臂同量級（var 0.037、max 0.69），pie/box 才是退化死臂。scatter「漏抓」是真實單型訊號（**不是 max-pooling artifact**，重查 1 mean28=0.026 佐證）。**離線結論：對抗臂為真**；但綜合重查 1 的乾淨探針（自身判定 MIXED、Blue 對乾淨 scatter 亦過觸發），對「scatter 輸入乾淨」一題的最終裁決為 **UNCERTAIN**（見 §0 TL;DR 第 2 點），不是 SUPPORTED。

---

## 6. 撤回 / 修正上一輪 memo 的站不住宣稱

| 上一輪宣稱 | 本次裁決 | 證據 |
|---|---|---|
| 梯度表 scatter 0.53 / box 0.63 / bar 0.71 / pie 0.95（無腳本） | **中段是雜訊**；只有 pie 真離群 | 重查 3：line→grouped_bar 相鄰階全 n.s.，box-vs-bar p=0.395 |
| pie mean blue_conf **0.918** | **錯，真值 0.994**；0.918 不可重現，撤回 | 重查 5 |
| 0.918 與 r_learn 0.027「算術矛盾」 | **無矛盾**：0.027 = 逐列 tent 平均（conf 飽和→tent≈0） | 重查 5 |
| 「Blue over-flag **pie + box**」 | **box 歸錯因** = oracle 死區（ALT-1）；**pie 才是** over-flag | 重查 2/4：box 載重格空、26/27 oracle |
| 「跨輸入塌縮 = Blue over-flag」（主標題） | **降級**：主因是 **oracle 覆蓋死區（全域 71%）**，Blue over-flag 是 **pie 專屬次因（7%）** | 重查 4 全域歸因 |
| （隱含）pie 高信心可能是 max-pooling 假象（稽核破綻 #A 提出的替代） | **FALSIFIED**：mean28=0.06、單型 `chart_type_mismatch` 飽和 | 重查 1 |
| blue_conf 表未排除 fallback（稽核破綻 #B） | **CONFIRMED**：19/240 fallback + 22 render-fail，本次全部排除並標記 | §1 + 各腳本 |

---

## 7. 對專案的意涵（不在本次動手，僅記錄供決策）

跨輸入塌縮的真因排序：**(1) oracle 覆蓋死區（主，全域，box/pie/scatter/line 都中）→ (2) render 失敗 22% → (3) pie 專屬 Blue over-flag（`chart_type_mismatch` 偽關聯）。** 

- 想讓 Red 跨輸入分支，**先補 oracle 覆蓋**（讓 box / 非 cartesian 有嚴重可達攻擊）比修 Blue 更高槓桿 — 修 Blue 只解 pie 那 7%。
- pie over-flag 是**單一可定位的偽關聯**（pie→chart_type_mismatch），是 head 類別不平衡的產物，不是 max-pooling，理論上可用平衡重訓 / per-type 校準處理。
- scatter 是現成的活躍對抗臂，可作為「oracle+critic 都健康時長怎樣」的對照基準。

**論文價值**：這比上一輪的「Blue over-flag」更精確 —「對抗自進化在 VL-7B 上的跨輸入塌縮，主因是**獎勵 oracle 的輸入覆蓋稀疏**（box 96% 死區），次因是 critic 的**類別不平衡偽關聯過觸發**（pie→chart_type_mismatch），兩者都在 GRPO 演算法層**之下**。」

---

## 附錄：腳本與輸出清單（全部可審查、可重跑）

| 重查 | 腳本 | 輸出 JSON |
|---|---|---|
| 共用 | `experiments/oracle_audit/_audit_common.py` | （selftest PASS；對 torch.bfloat16 137 值 0 誤差）|
| 1 (GPU) | `clean_chart_28dim_probe.py` | `clean_chart_28dim_probe.json` |
| 2 | `pie_rvuln_blueconf_crosstab.py` | `pie_rvuln_blueconf_crosstab.json` |
| 3 | `blueconf_by_charttype.py` | `blueconf_by_charttype.json` |
| 4 | `rvuln_deadzone_by_type.py` | `rvuln_deadzone_by_type.json` |
| 5 | `reconcile_arithmetic.py` | `reconcile_arithmetic.json` |
| 6 | `scatter_fool_ci.py` | `scatter_fool_ci.json` |

跑法（conda）：`/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/oracle_audit/<script>.py`
（重查 1 需 `CUDA_VISIBLE_DEVICES=1`，~30s–10min。其餘純離線秒級。）
