# exp33 — Red 動作空間 12→20 擴充 pilot 結果（vocab20，seed 42）

**Date:** 2026-07-06
**Branch:** `feature/expand-combo-vocab`
**定位：** 論文附錄／未來工作前導驗證。**不動論文正文結果，不改 exp30 輸出。**
**前置：** 本機渲染器缺口修復 + 合成矩陣驗證（`docs/analysis/2026-07-06-combo-vocab-expansion-local.md`）。

## TL;DR

- **GATE 0–2 全過**：渲染器修復零回歸、真實 Misviz 池 20/20 usable、冷啟動重建含全部 8 新型。
- **GATE 3（訓練）完成但有 GPU 環境注記**：GPU 0（Blackwell）被他人（maokao_2 ~67 GiB）佔用 →
  線上 Blue-head 步驟每 epoch OOM。依使用者指示改用 `CUDA_VISIBLE_DEVICES=1` 逼到空閒的
  A6000（GPU 1）→ head 正常訓練（steps=129，0 OOM，跑完 20 epoch）。
- **但單卡共置的副作用**：head server(~30 GiB)＋Red GRPO worker(~11 GiB) 擠在 49 GiB A6000，
  Red worker 間歇 `device_map='auto'` CPU-offload 失敗 → **5/20 epoch red=0**（Red 只訓練 16/20）。
  exp30（雙卡各自獨占）0 次此類錯誤、Red 跑滿 20。
- **詞彙擴充本身有效**：Red 在訓練中**實際選用新型**（`inconsistent_intervals` 成為 top-3 攻擊，40 次；
  另見 `dual_axis_manipulation`、`misrepresentation`）。
- **但本 pilot 的「訓練健康度」對照被單卡 workaround 汙染**：Red 多樣性**低於** exp30（收斂更快），
  此結論與訓練不穩定糾纏，非純粹詞彙效應。乾淨結論需待 GPU 0 空閒後的雙卡重跑。

---

## GATE 逐項結果

### GATE 0 — 環境與回歸 ✅
- `pytest tests/agents/ tests/rendering/`：**555 passed**，僅 2 個既有失敗
  （`unknown_pattern_detector::test_mixed_known_unknown`、`::test_magnitude_factor_numeric`）。
- 5 張乾淨圖（bar/line/scatter/pie/histogram）修復前後 **sha256 byte-identical**
  （對照 renderer-fix 的 parent commit `5e3aa18`；`main` 早於 `baseline_chart` 模組，不可比）。
  → default-off 的渲染器新路徑對乾淨輸出零影響。

### GATE 1 — 真實 Misviz 池驗證矩陣 ✅
結果檔：`experiments/results/red_combo_stepC_matrix_realpool_vocab20.json`
- **20/20 usable**，`GATE_C_PASS=true`。
- **原 12 種零回歸**：與 2026-06-02 真實池 matplotlib 基線 **逐格相同（42 usable 格）**。
- **新 8 種每一種至少 1 圖表類型 usable**；共 **+16 新 usable 格（總 58）**。
- `render_failed=0`、`no_op=0`。`chart_type_mismatch` 四類型皆 usable、負值表無 crash（誠實 gate）。
- **修剪**：`color_manipulation/scatter` 在真實池為 CONFIG-ONLY（render_frac 0.0028 < 門檻）→
  從 `USABLE_MANIPULATORS_BY_CHART_TYPE["scatter"]` 移除；型別本身保留（bar/line/pie 仍 usable）。
- `dual_axis_manipulation/area` = 「no applicable case」→ 依規則**不加入** area（與現行碼一致）。
- `area_size_manipulation/pie` 在真實池**翻正**（合成池未過），屬 bonus。

### GATE 2 — 重建冷啟動 SFT ✅
- `data/red_combo_coldstart_sft_vocab20.jsonl`：**2500 筆**，chart type 均衡 625/類。
  8 新型全數出現（最少 `misrepresentation` 52 例），單一型別最高 16.6%（`framing_bias`）< 30%。
- 冷啟動 SFT：**loss 0.293、runtime ~29 min、success**；Red 冷啟動為 `red-agent-evolved-grpo-v1`。
- epoch-0 Red GRPO reward_mean **0.911**；成功 epoch 平均 reward 0.918、parse validity ~0.91。
  `/critique` parse=True/render=True，早期 confidence 分布 0.20–1.00（無崩塌）。

### GATE 3 — Pilot 訓練 ⚠️（完成，但含 GPU 環境注記）
- **第一次（預設 GPU）**：線上 Blue-head 步驟 **每 epoch OOM**。根因＝
  `blue_inference_server_head._load_models` 用 `os.environ.setdefault("CUDA_VISIBLE_DEVICES", gpu_id)`，
  在主進程（CUDA 已初始化）中為 **no-op** → head 不理會 config `gpu_id=1`，載到 cuda:0=Blackwell。
  exp30 當時 GPU 0 空閒故無事；本次 GPU 0 被 maokao_2 佔 ~67 GiB → head 步驟拿不到記憶體。ep0/ep1 皆 OOM 後停跑回報。
- **使用者選擇「逼到 GPU 1」**。
- **重跑（`CUDA_VISIBLE_DEVICES=1`）**：feasibility 先驗證（head 用 `model.device`、無硬編 cuda:1；
  AdapterSwapManager 的 gpu_index 只餵 nvidia-smi；training_device="1" 一致）→
  **head 步驟正常訓練（steps=129）、0 次 head OOM、跑完 20 epoch**（見 `reference_headserver_gpu_placement_bug` 記憶）。
- **單卡共置副作用**：head server(~30 GiB)＋Red GRPO worker(~11 GiB) 同擠 A6000(49 GiB)，
  Red worker 間歇觸發 `device_map='auto'` 把層 offload 到 CPU → `index on cuda:0 vs cpu` /
  `can't train with device_map='auto' in distributed mode` → **5/20 epoch（3,9,13,16,19）red=0**。
  Red 實際訓練 **16/20**（`red_lora_runs=16`）。**exp30（雙卡）0 次此錯、Red 20/20**。
  → 屬單卡 workaround 的記憶體壓力產物，**非詞彙缺陷**（成功的 15 epoch Red 正常發出含新型的合法攻擊）。

---

## 對照表：exp33 vs exp30（seed 42）

> exp33 Red 指標取「成功 epoch」平均（排除 5 個 red=0 failure epoch）；exp30 取 20-epoch 平均。

| 維度 | 指標 | exp33 (ok-only) | exp30 (20ep) | 方向 |
|---|---|---|---|---|
| **Red 有效性** | red_reward_avg | **0.918** | 0.866 | ↑ 較高 |
| | avg_severity | **0.918** | 0.866 | ↑ 較高 |
| | red_win_rate（對 Blue） | **1.236** | 1.132 | ↑ 較高 |
| | red_reward_validity（parse） | 0.908 | **0.994** | ↓ 略低 |
| **Red 多樣性** | type coverage（top_type 去重） | 11/20 | — | 新型 3/8 被選用 |
| | combo_top1_share | 0.455 | **0.232** | ↓ 更集中（收斂更快） |
| | combo_entropy | 1.834 | **2.666** | ↓ 較低 |
| | type_entropy | 1.696 | **2.364** | ↓ 較低 |
| **Blue 偵測** | in-train peak bestJ_BalAcc | 0.7086 (ep12) | 0.7188 (ep19) | ≈（略低） |
| （256-img subset） | in-train peak AUC | 0.7644 (ep18) | 0.7968 (ep19) | ≈（略低） |
| **Blue 偵測（full-test n=2343 post-hoc）** | ep19 best-Youden BalAcc / AUC | **0.7093 / 0.7824** | 0.7188 / 0.7968 | ≈（差 −0.95pp，噪音內）**安全** |
| **訓練穩定** | Red 成功 epoch | 16/20 | 20/20 | ↓（GPU 共置產物） |
| | head-step OOM | 0 | 0(1 transient) | = |

### Blue 偵測 full-test post-hoc（n=2343，與 exp30 同 pipeline）

_（`experiments/exp33_posthoc_fulltest_eval.sh`；結果檔 `exp33_fulltest_ep{0,5,11,15,19}.json`）_

| tag | exp33 AUC | exp33 bestJ_BalAcc | exp30 AUC | exp30 bestJ_BalAcc |
|---|---|---|---|---|
| ep0  | 0.7441 | 0.6831 | 0.7464 | 0.6828 |
| ep5  | 0.7670 | 0.6909 | 0.7882 | 0.7062 |
| ep11 | 0.7833 | 0.7079 | 0.7900 | 0.7124 |
| ep15 | 0.7638 | 0.6887 | 0.7587 | 0.6852 |
| ep19 | 0.7824 | 0.7093 | 0.7968 | 0.7188 |

**判讀**：兩者 ep0 起點相同（0.683，同一 warm-start head）。exp33 全程 climb
0.6831→0.7093（bestJ）、0.7441→0.7824（AUC），**與 exp30 幾乎重合、末點僅低 0.95pp**——
即使 Red 只餵 16/20 epoch 的攻擊，Blue 偵測仍正常上升、無顯著退化 → **符合「不顯著下降即安全」**。

---

## 新 8 種各自的被選用次數與成功率

Red 攻擊經 Blue `/critique` 判定的 **top_type** 分布（全 20-epoch 日誌，含 combo 中的主導型；
注意 top_type 受 Blue label head 類別限制，**低估** Red 原始發出量）：

| top_type | 次數 | 新型? |
|---|---|---|
| inverted_axis | 42 | |
| **inconsistent_intervals** | **40** | ★ 新 |
| non_linear_scale | 20 | |
| binning_manipulation | 6 | |
| aggregation_deception | 6 | |
| aspect_ratio_distortion | 4 | |
| **misrepresentation** | **3** | ★ 新 |
| framing_bias | 3 | |
| truncated_axis | 2 | |
| **dual_axis_manipulation** | **1** | ★ 新 |
| chart_type_mismatch | 1 | |

- **新型作為主導攻擊：3/8**（`inconsistent_intervals`、`dual_axis_manipulation`、`misrepresentation`）。
  其中 `inconsistent_intervals` 為全域 top-3 攻擊型別（40 次），證明新詞彙**確實被 RL 選用並利用**。
- **未見為 top_type 的 5 新型**：`area_size_manipulation`、`bubble_size_scaling`、`color_manipulation`、
  `legend_manipulation`、`missing_axis_labels`。可能原因：(a) Blue head 無對應輸出類別（即使 Red 發出也不會成為 top_type）；
  (b) 對應 chart type（pie/scatter）在訓練池佔比低；(c) 視覺較弱或 severity 較低。
  → 需 Red 端原始 rollout（非 Blue top_type）才能定「真實發出但未主導」的用量，本 pilot 未落盤。

---

## 結論：擴充後訓練是否健康？

**詞彙擴充本身：有效且已驗證。**
- 渲染器缺口修復零回歸（GATE 0）、真實 Misviz 池 20/20 usable 且原 12 逐格無回歸（GATE 1）、
  冷啟動可穩定發出全部 8 新型合法 JSON（GATE 2）、Red 在對抗訓練中**實際選用新型**
  （`inconsistent_intervals` 成 top-3）。→ 8 個修好的操縱器可安全進入動作空間。

**本 pilot 的「訓練健康度對照」：被單卡 workaround 汙染，不作為正文結論。**
- 因 GPU 0 遭他人長時間佔用，被迫把 head + Red-GRPO 共置單張 A6000 → 5/20 Red epoch 失敗、
  且 Red 多樣性（entropy/top1-share）低於 exp30。此差異與訓練不穩定糾纏，**無法歸因於詞彙變更**。
- Red 有效性（reward/severity/win_rate）反而**略高於** exp30；Blue head 亦正常 climb
  （full-test ep19 bestJ **0.7093 ≈ exp30 0.7188**，差 0.95pp 在噪音內，**安全**）。
  故「擴充讓訓練崩壞／Blue 退化」的說法**不成立**；但「擴充讓訓練更多樣／更好」也**尚無乾淨證據**
  （Red 多樣性下降與單卡不穩定糾纏）。

**建議：** 待 GPU 0 空閒後以 exp30 原生雙卡跑法重跑 exp33（不帶 `CUDA_VISIBLE_DEVICES=1`），
取得無共置汙染的 Red 多樣性 / 20-epoch 完整對照，再定「擴充是否改善對抗訓練」的最終結論。
本檔定位為附錄前導驗證，正文與 exp30 結果均未更動。

## 檔案清單
- `src/agents/red_agent/combo_pipeline.py`：GATE 1 修剪 `color_manipulation/scatter` + 更新註解。
- `data/red_combo_coldstart_sft_vocab20.jsonl`：vocab20 冷啟動資料。
- `experiments/results/red_combo_stepC_matrix_realpool_vocab20.json`：GATE 1 真實池矩陣。
- `experiments/exp33_posthoc_fulltest_eval.sh` + `experiments/results/exp33_fulltest_ep*.json`：GATE 4 Blue eval。
- `experiments/results/exp33_redcombo_vocab20_pilot_seed42_20260706_214728.json`：訓練結果。
- `logs/exp33_full/seed42_gpu1.log`：GPU-1 訓練日誌。
