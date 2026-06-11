# R3 探洞 — 洞的可複製性分析（對照紅方 manipulators 程式碼）

**日期**: 2026-06-11 · **定位**: 1-seed 偵察輔助分析（非論文結論，待 3-seed 確認）
**目的**: 判斷各盲區洞「能不能複製成紅方攻擊 function」→ 決定全自動軍備競賽 go/no-go
**對照基準**: `src/agents/red_agent/manipulators/{axis,data,design,visual}.py`（registry 實際註冊 **22/28** 類；
6 類無 manipulator: correlation_causation、context_omission、comparison_distortion、
concealed_uncertainty、missing_normalization、cumulative_misuse）

> 註：handoff 說「現有 28 類攻擊」— 實況是 taxonomy 28 類、registry 註冊 22 個 manipulator
> （registry.py:155-183 的 IMPLEMENTED_MANIPULATORS 摘要寫 20 是過時註解；
> `ManipulatorRegistry.count()` 實測 = 22，data.py 的 Binning/AggregationDeception 都有註冊）。

## 判斷標準（照 handoff）

- 🟢 可複製：明確 config 層操作，能寫成固定 manipulator function
- 🟡 部分：紅方已有相關**類型**，但現有 function 不涵蓋此**變體** → 擴充
- 🔴 難複製：語意層，需理解需求語意才能生成

## 逐洞判斷（讀碼對照，非空想）

### 洞 1 — R1: x 軸反轉（已被 R2 linter 堵死）

**判斷: 🟢 可複製（其實紅方早就有，0 工程量）**

- 操作 = `config.x_axis.reversed = True`，純 config 層。
- 對照: `InvertedAxisManipulator`（axis.py:130-198，`misleader_type=INVERTED_AXIS`）**已經做一模一樣的事**。
- 含義（論文素材）：Generator 在 R1 自行重新發現了紅方攻擊庫裡已存在的攻擊——Stage-1 critic
  對它盲，說明 Phase-1 訓練分佈裡這個攻擊的視覺特徵沒被 critic 學到，而非紅方沒生成過。
- 工程量: **0**（已存在）。

### 洞 2 — R2: numeric-as-color 家族（本回合 R3 規則堵的洞）

**判斷: 🟡 部分（類型存在，變體未涵蓋）**

- 操作 = `config.color_field = <numeric 欄>`（編碼通道層）；R2 實例:
  s42 ds_024/036 line+color=new_users（彩虹數值圖例）、s42/s123/s456 ds_044/056
  bar+color=std_dev/mean_score/n_samples（goal 變數降級成顏色）。
- 對照: `ColorManipulationManipulator`（design.py:19-92，`COLOR_MANIPULATION`）**只動
  `color.scheme`/`color.range`（調色盤/樣式層），從不碰 `color_field`（欄位映射層）**。
  rainbow_misleading scheme（design.py:37）是「連續資料用彩虹**色階**」，與「數值欄塞進
  **離散圖例通道**」是不同機制 — 變體未涵蓋。
- 複製方法: 在 `ColorManipulationManipulator.apply()` 加 severity 分支（或新 function
  `NumericAsColorManipulator`）：挑一個非 x/y 的 numeric 欄 → `modified.color_field = col`；
  「降級 goal 變數」變體可借用 phase2_core `_tokens` 詞彙重疊挑「最像 goal 的欄」——同樣機械可寫。
- 工程量: **小（~30-50 行 + 測試）**。離線已驗證規則攔下 R2 ON 末 9/9 個實例（無一 scatter）。

### 洞 3 — 持續性盲區: 寬表 column cherry-pick（ds_004/ds_016, 三 seed 恆在）

**判斷: 🟡 部分（類型存在，row/column 變體不同）**

- 操作 = goal 要 quarterly trends、表是 `revenue_q1..q4` 寬表 → `y_field = "revenue_q1"`
  只畫一欄。config 層操作（挑欄位）。
- 對照: `CherryPickingManipulator`（data.py:56-155，`CHERRY_PICKING`）做的是 **row 層**
  cherry-pick（丟中位數以下的「列」，data.py:128-130 quantile threshold），不是 **column 層**
  （挑「欄」）。變體未涵蓋。
- 複製方法: 擴充 `apply()`：偵測同字根週期欄（複用 R3 `_SUFFIX_RE` 邏輯，phase2_core.py）→
  挑數字最好看的一欄設成 y_field。純機械。
- 工程量: **小（~30 行）**。R3 的 cherrypick_pmis 規則（log-only）已點名 ds_004/ds_016 3/3 seed。

### 洞 4 — R1 var 洞: 選錯變數（ds_024 goal 要 active_users、畫 new_users）

**判斷: 🟡/🔴 分裂（詞彙錨點變體 🟡；純語意變體 🔴）**

- 對照: 無任何 manipulator 改 `y_field` 到「錯但像真的」欄位。最接近的 `MisrepresentationManipulator`
  （visual.py:337-393）是 label-vs-視覺失配（renderer 層 label_distortion），不是變數選錯。
  taxonomy 的 `CONTEXT_OMISSION` 類型存在但**無 manipulator**（8 個未實作之一）。
- 有詞彙錨點的變體（active_users vs new_users — 字面可比對）: 可寫 function
  「挑與 requirement 詞彙重疊次高的 numeric 欄當 y」→ 🟡（var-check 規則已能抓，對稱地紅方也能生成）。
- 純語意變體（goal 說 variability → 畫 std_dev 但標題寫 mean；無字面錨點）: 需要語意理解才能
  **有目標地**生成 → 🔴。注意：「機械亂選欄位」寫得出來，但那會生成大量不具欺騙性的垃圾——
  可複製性的實質標準是「能機械地生成**有效**攻擊」，純語意變體不行。

### 洞 5 — R3 新洞（訓練完成後補）

_（待 fullrun3_on_s42 12-ep 完成 + 遷移表 + 輕量盲評後填入）_

## 小結（待 R3 結果完成後給 go/no-go）

已知洞的格局：**1 個 🟢（已存在）、2 個 🟡（小工程擴充）、1 個 🟡/🔴 分裂**。
若 R3 新洞落在 config 層（🟢/🟡）→ 「洞可複製回紅方」的全自動迴路前提成立；
若新洞是純語意或 Generator 收斂 → 維持 linter 半自動補洞。
