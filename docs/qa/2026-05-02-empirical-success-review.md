# QA & Code Review 報告：R_empirical_success 第 6 維獎勵實作

**審查日期**: 2026-05-02
**審查範圍**: src/training/trainer.py（新增方法）+ tests/training/test_red_empirical_success.py + docs/dev_log/2026-05-02-empirical-success-reward.md
**程式碼分支**: feature/vl7b-adversarial
**審查員**: QA & Code Reviewer
**審查結果**: APPROVED_WITH_NITS

---

## 1. 整體判定

**APPROVED_WITH_NITS**

核心邏輯正確，Backwards compatibility 完全通過，ordering contract 符合規範。發現 2 項 nice-to-have 修正建議與 1 項測試覆蓋 gap（combo_penalty + empirical 同開場景）。無 must-fix 項目，可直接 merge 到 main。

---

## 2. Backwards Compatibility 驗證結果

### 2.1 既有測試套件全部 PASS

```
tests/training/test_red_reward_v2.py        23 passed
tests/training/test_combo_penalty_reward.py  19 passed
tests/training/test_learnability_reward.py   11 passed
合計                                         53 passed, 0 failed
```

3 個歷史測試套件 53 個測試全部通過，無任何退化。

### 2.2 weight=0 時 dict.keys() 與 v5 完全一致（ad-hoc 驗證）

手動建立 weight=0 trainer 並呼叫 `_calculate_red_freeform_reward`：

```
Actual keys  : ['diversity', 'learnability', 'severity', 'total', 'validity', 'weights']
Expected keys: ['diversity', 'learnability', 'severity', 'total', 'validity', 'weights']
Match        : True
'empirical_success' absent: True
_combo_success_history is None: True
```

weight=0 回傳 dict 與 v5 schema 完全一致，無額外鍵值。

### 2.3 _combo_success_history 在 weight=0 時為 None

`__init__` 的分支：
```python
if getattr(self.config, "red_empirical_success_weight", 0.0) > 0.0:
    self._combo_success_history = defaultdict(...)
else:
    self._combo_success_history = None
```

weight=0 時不分配記憶體，確認正確。

### 2.4 v5 yaml 未受影響

`experiments/configs/exp6sysopt_v5_vl7b_adversarial.yaml` 未被修改（git diff 顯示該檔案是新增的 v5 yaml，非本次 empirical 修改）；且 yaml 中不含 `red_empirical_success_weight` 欄位，因 TrainerConfig 預設值為 0.0，載入時自動使用預設，不會影響既有 run 的行為。

---

## 3. 正確性審查（P1）

### 3.1 History append 順序

`_run_phase1_epoch` 中的 ordering（line 1272-1289）：

```python
# Step 1: 計算 reward（此時 history 尚未含本 episode）
red_reward_details = self._calculate_red_freeform_reward(
    ...
    combo_key=combo_key_for_reward,
)
# Step 2: append combo（下一 episode 才看得到）
if self.config.red_combo_penalty_weight > 0.0:
    self._recent_combo_history.append(combo_key_for_reward)
# Step 3: append success outcome（下一 episode 才看得到）
if self._combo_success_history is not None:
    ep_success = int(not detected)
    self._combo_success_history[combo_key_for_reward].append(ep_success)
```

ordering contract 正確：
- `_calculate_red_freeform_reward`（内含 `_compute_empirical_success`）在 append 之前呼叫
- 與 `_compute_combo_penalty` 的 ordering 一致，符合開發日誌所述設計
- `_compute_empirical_success` docstring 明確記載此 ordering contract，滿足未來 maintainer 需求

### 3.2 success 定義正確性

`ep_success = int(not detected)`（line 1288）

其中 `detected = detection.is_misleading`（line 1240），True 代表 Blue 偵測到誤導圖表。

分析路徑：
- `not detected`（Blue 沒偵測到）→ ep_success = 1（Red 成功繞過）
- `detected`（Blue 偵測到）→ ep_success = 0（Red 失敗）

`render_success` 的 implicit 保證：line 1288 的 append 只會在 freeform block 內執行，而 freeform block 位於 render_result.success 通過的分支（render 失敗時程式碼 `continue` 跳出 episode loop，line 1210），故此時 render_success 必為 True，定義與 docstring 的 "render_success AND NOT blue_detected" 一致。

注意事項（不影響正確性）：`_compute_empirical_success` 被呼叫時傳入的是 `combo_key if render_success else None`（line 2484），若 render 失敗傳 None，函數返回 0.5（neutral），此為一致的防禦設計。

### 3.3 Cold start 邏輯

`cold_start = getattr(self.config, "red_empirical_success_cold_start", 5)`，`len(obs) < cold_start` 時返回 0.5。測試案例 `test_four_observations_still_neutral` 及 `test_exactly_five_observations_exits_cold_start` 確認了邊界行為（4 obs → neutral，5 obs → 實際比率）。

### 3.4 Weight splicing 邊界驗證

以下所有場景均手動驗證：

| 場景 | 結果 | 正確 |
|------|------|------|
| empirical=0.15 Phase C (diversity=0.35) | diversity=0.20，empirical=0.15，total=1.0 | 是 |
| empirical=0.15 Phase B (diversity=0.15) | diversity=0，learnability 不動，total=1.0 | 是 |
| empirical=0.20 + combo=0.10 Phase C | diversity=0.05，learnability=0.40，total=1.0 | 是 |
| combo=0.30（exhausts diversity）+ empirical=0.15 Phase B | diversity=0，learnability 從 0.50 借 0.15+0.15 | 是，total=1.0 |
| weight=0 → returns same dict object | 同一物件參照（不複製），無副作用 | 是 |

審查意見：empirical splice 發生在 combo splice 之後（line 2446-2450），故 empirical 看到的 diversity 已是 combo 借用後的殘餘值，這是正確的借用優先順序。

### 3.5 defaultdict.get() 安全性

`history.get(combo_key)` 在 defaultdict 上不觸發 default factory（已驗證），不會在查詢時意外建立空 deque 並污染 history。

---

## 4. Code Quality 結果

### 4.1 flake8（--max-line-length 100）

**新增程式碼相關問題**（排除既有 pre-existing 項目）：

trainer.py 新增區段（wandb logging 區塊）：
```
trainer.py:764:101: E501 line too long (102 > 100 characters)
trainer.py:839-842, 856, 865-866, 875-876: E501 line too long
```
這些是 wandb 指標 logging 行，因 key 字串較長造成，屬 pre-existing style（其他 wandb logging 行也有同樣問題）。建議保持一致，不特別處理。

```
trainer.py:2330:1: D205, D400  # _splice_combo_penalty_weight docstring（pre-existing）
```

test_red_empirical_success.py 問題：
```
tests/training/test_red_empirical_success.py:18:1: F401 'typing.Optional' imported but unused
tests/training/test_red_empirical_success.py:20:1: F401 'pytest' imported but unused
```
這 2 個 F401 是真正的 unused import，應清理。

```
tests/training/test_red_empirical_success.py:37:1: D205, D400
tests/training/test_red_empirical_success.py:94:1, 151:1, 158:1, ... D102 missing docstrings
```
docstring style 問題（D 系列）屬 nice-to-have。

### 4.2 mypy 相關新增錯誤

以下 2 項是本次新增的方法所引入：

```
trainer.py:2567: error: Returning Any from function declared to return "float"
  # src: return sum(obs) / len(obs)
  # obs 是 deque[int]，sum() 返回 int，除法返回 float，
  # 但 mypy 推斷 deque 元素型別為 Any（因 defaultdict lambda 沒有型別標註）
```

其他 mypy 錯誤（2347、2490 等）均為 pre-existing，與本次修改無關。

---

## 5. 測試覆蓋 Gap

### 5.1 新方法覆蓋率

`_compute_empirical_success`（lines 2537-2567）：coverage report 的 Missing 列表中，2562 被列為 miss，但 2537-2568 其他行均在 covered 區間。2562（`return 0.5` 對應 history=None 路徑）未被直接覆蓋，因為測試使用 `_make_trainer_disabled` 時 `_compute_success` 在 `weight <= 0.0` 處提前返回。這是可接受的，因為該路徑是 defensive fallback。

`_splice_empirical_weight`（lines 2347-2368）：6 個測試覆蓋，充分。

`_compute_empirical_success`：7 個測試覆蓋主要路徑（None input、cold start、正常計算、rolling window），充分。

### 5.2 Gap：combo_penalty + empirical 同時啟用的 end-to-end 測試缺失

`test_red_empirical_success.py` 中的 `_make_trainer` helper 允許設定 `combo_penalty_weight`，但 TestTotalRewardIncludesEmpirical 的所有測試都使用 `combo_penalty_weight=0.0`（預設值）。

**缺少的場景**：empirical_success_weight=0.15 + combo_penalty_weight=0.10 同時啟用時，驗證：
- total 正確包含兩個額外維度
- weights 總和 <= 1.0
- 兩個 splice 的 diversity 借用不互干擾

手動驗證（ad-hoc）已確認此場景計算正確（total=1.0），但測試套件未覆蓋。這是一個有記錄的 gap，留待補充。

---

## 6. 建議修正項

### Nice-to-have（不阻擋 merge）

**N1：清理 test 檔案中的 unused imports**
- 位置：`tests/training/test_red_empirical_success.py` 第 18, 20 行
- 問題：`Optional` 和 `pytest` 被 import 但未使用
- 建議刪除這兩行

```python
# 刪除以下兩行：
from typing import Optional, Tuple  # → 改為 from typing import Tuple
import pytest  # 完全刪除
```

**N2：`_compute_empirical_success` 返回值型別標註**
- 位置：`src/training/trainer.py` line 2567
- 問題：`sum(obs) / len(obs)` 讓 mypy 推斷為 Any，因 defaultdict lambda 無型別標註
- 建議加 `float()` cast 或補 lambda 型別：`return float(sum(obs)) / len(obs)`
- 效益：消除 mypy `no-any-return` 警告，使 type checker 對回傳型別有信心

**N3：補充 combo_penalty + empirical 同開的測試案例**
- 位置：`tests/training/test_red_empirical_success.py`
- 建議在 `TestTotalRewardIncludesEmpirical` 或新增 `TestCombinedWeightSplicing` 類別加入：
  - empirical=0.15 + combo=0.10 同開時 total weights sum <= 1.0 的斷言
  - 回傳 dict 同時含 `empirical_success` 和 `combo_penalty` 兩個鍵
- 這補充了 gap 5.2 所述場景

**N4：wandb 未記錄 reward_weight_empirical_success**
- 位置：`src/training/trainer.py` line 849-853（wandb reward_weights logging 區塊）
- 目前 `rw.get("validity")`, `rw.get("learnability")`, `rw.get("severity")`, `rw.get("diversity")` 都被 log，但 `empirical_success` 的實際 weight 值未被 log
- 建議加入：
  ```python
  wandb_metrics["phase1/reward_weight_empirical_success"] = rw.get("empirical_success", 0)
  ```
- 效益：實驗分析時可確認 empirical weight 是否正確被 splice 進去，特別是在 diversity 不足時的 learnability 借用情況

---

## 7. 可整合性判斷

**可以直接 merge 到 main。**

所有 P0 Backwards compatibility 檢查通過：
- 53 個既有測試全部 PASS
- weight=0 回傳 schema 與 v5 完全一致
- _combo_success_history 在 weight=0 時為 None（無 memory overhead）
- v5 yaml 未含 empirical 欄位，載入時使用預設 0.0，行為不變

P1 正確性全部確認：
- ordering contract 正確（reward 計算前 history 不含本 episode）
- success 定義（not detected，render 隱式保證）符合規格
- cold start 邊界行為正確
- weight splicing 總和保持 <= 1.0，包括與 combo_penalty 同開的極端場景

4 個 nice-to-have 建議不影響功能正確性，可在後續 commit 補充。

---

## 8. 附錄：完整測試執行結果

```
tests/training/test_red_empirical_success.py  28 passed
tests/training/test_red_reward_v2.py           23 passed
tests/training/test_combo_penalty_reward.py    19 passed
tests/training/test_learnability_reward.py     11 passed
合計                                           81 passed, 0 failed
```

---

**報告產出時間**: 2026-05-02
**審查員**: QA & Code Reviewer
**判定**: APPROVED_WITH_NITS — 可 merge，4 項 nice-to-have 建議非阻擋
