# Optimization Handoff Document
**For**: 接手的 Claude Code（負責系統優化，不負責論文撰寫）
**Date**: 2026-04-28
**Branch**: feature/vl7b-adversarial @ 8d76cce
**Working dir**: /Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution

## 你的任務

**優化這個對抗式視覺化進化系統，讓 Red Agent 真的多樣化、Blue/Red 真實對抗。**

不要寫論文。論文有別人負責。你只做：
1. 程式碼修改
2. 測試
3. Commit & push
4. 寫一個給 server 的執行 prompt（Server Claude Code 會在另一台機器跑訓練）
5. 訓練結果分析

你可以指揮其他 subagent 做具體任務（程式碼搜尋、實作、測試），保持自己的 context 乾淨。

---

## 1. 專案背景（簡短版）

對抗式視覺化系統，碩士論文：
- **Red Agent**：用 LLM (Qwen2.5-VL-7B) 生成有誤導性的圖表
- **Blue Agent**：偵測誤導（vision + config + data 三模態）
- **Curriculum**：5 個 level 由簡到難
- **訓練**：100 epochs，每 10 epochs 各訓練 Red/Blue LoRA 一次

跑了 7 個實驗（exp5/5b/5c/5d/5d2/5e），全部觀察到：
- Red 收斂到同一個 attractor combo：`baseline + color + truncated`
- Blue 永遠 75-85% accuracy
- Red 永遠 5-15% win rate

## 2. 已知的根本問題（剛做完完整 audit）

完整 audit 報告：[docs/audit/2026-04-28-system-audit.md](../audit/2026-04-28-system-audit.md)

### 三個關鍵發現

#### 發現 1：Attractor 是「假的 3 件套」
NoveltyClassifier 把 `y_axis.min_value` 一個動作算成兩個誤導類型（TRUNCATED_AXIS + BASELINE_MANIPULATION，但後者**沒實作**）。實際 attractor 是 2 件套（`y_axis.min_value` + `color`），被 classifier 拆成 3 個 label。

#### 發現 2：Reward 不是 attractor 的原因
精算結果：
- Attractor reward = 0.72
- cherry+color reward = 0.796

**Reward 偏好 cherry+color**，但 Red 還是選 attractor。所以 exp5c/d/e 三個調整 reward 的實驗失敗是合理的——獎勵根本不是問題。真正原因在更上游：
- 17/28 Manipulator 沒實作（11 種誤導類型不可達）
- UCB1 鎖定首次成功
- Combo 選擇被限制在「同一 primary」

#### 發現 3：Blue 永遠贏不是設計巧妙
- Blue detection threshold = 0.5
- Red learnability reward 在 confidence=0.5 時 max
- 兩個 0.5 撞在一起，系統鎖死在死區
- 「Blue 永遠 75-85%」不是健康均衡，是參數巧合

---

## 3. 你要做的修復（11 個，全部要做）

使用者明確指定**全部都要做**（目標 A 和 B 都要：A=Red 真多樣化, B=真實對抗）。

按 Phase 順序執行：

### Phase 1：核心 Bug 修復（必修）

#### 修 1：NoveltyClassifier 簽名衝突（1 行）
**File**: `src/agents/red_agent/novelty_classifier.py:63-66`

```python
# 當前（錯）：
"y_axis.min_value": [
    MisleaderType.TRUNCATED_AXIS,
    MisleaderType.BASELINE_MANIPULATION,  # ← 移除這行（沒實作）
],

# 改成：
"y_axis.min_value": [
    MisleaderType.TRUNCATED_AXIS,
],
```

**驗收**：跑現有測試應該全綠，attractor 統計時不會再被算成 3 件套。

#### 修 2：Severity mapping multi-seed reset
**File**: `experiments/exp5_vl7b_adversarial.py:511-513` 附近

當前：`set_severity_mapping()` 在 main() 一次性呼叫
要改：每個 seed 開始前 reset 並重新 apply

```python
# 在 for seed in seeds 迴圈內，run_single_seed 之前：
from src.training.severity_config import reset_severity_mapping
reset_severity_mapping()
if severity_values:
    set_severity_mapping(severity_values)
```

**驗收**：跑 dry-run 確認 log 印出 mapping，每個 seed 都重新 apply。

#### 修 3：VLLMClient adapter 累積
**File**: `src/llm/vllm_client.py:76-91` 附近的 `register_adapter`

當前：`self._adapters[name] = adapter_path` 只新增不刪除
要改：register 前清除同 prefix 的舊版本

```python
async def register_adapter(self, name: str, adapter_path: str) -> None:
    # exp5d2+ fix: clear old versions of same adapter family
    # to prevent memory leak across many LoRA finetune rounds
    prefix = name.rsplit("-v", 1)[0] if "-v" in name else name
    old_keys = [k for k in self._adapters if k.startswith(prefix + "-v") and k != name]
    for k in old_keys:
        del self._adapters[k]

    self._adapters[name] = adapter_path
    await self._restart_vllm_with_adapters()
```

**驗收**：跑 dry-run 確認 vLLM 啟動 flags 不再帶舊 adapter。

### Phase 2：解開系統級設計問題

#### 修 4：Blue threshold 改 0.4
**File**: `src/agents/blue_agent/agent.py:116`、`src/agents/blue_agent/fusion.py:129`

當前 `confidence_threshold: float = 0.5` 和 `misleading_threshold: float = 0.5`
改：`= 0.4`

也要同步改 yaml configs 裡的 `detection_threshold`：
- `experiments/configs/exp5e_vl7b_adversarial.yaml`（你即將跑的這個 config）
- 或建議建立新 config `exp6_vl7b_adversarial.yaml`

**理由**：解開 Blue threshold (0.5) ↔ Red learnability peak (0.5) 死區耦合。Blue 在 0.4 就判定誤導，Red 還能往 confidence=0.5 push 拿 learnability reward 而不會同時被歸類為「被偵測」。

**驗收**：跑現有測試確認沒 regression。

#### 修 5：Learnability 反向激勵修正
**File**: `src/training/trainer.py:2293-2297` 附近 `_calculate_red_freeform_reward`

當前：
```python
r_learnability = max(0.0, 1.0 - abs(blue_confidence - 0.5) * 2.0)
```

問題：confidence=0.5 max，confidence=0.85 reward 反而下降。Blue 越強 Red 越被懲罰。

改為：**單調獎勵真實的 deception success**
```python
# Reward Red when attack 接近被偵測但未被偵測（boundary attacks 最有訓練價值）
# 也獎勵成功（confidence 低）攻擊
if blue_confidence >= detection_threshold:  # detected
    # Detected attacks: closer to threshold = more learnable
    r_learnability = max(0.0, 1.0 - (blue_confidence - detection_threshold) * 2.0)
else:
    # Undetected attacks: full learnability reward
    r_learnability = 1.0
```

**注意**：detection_threshold 要從 config 傳進來，預設 0.4（配合修 4）。

**驗收**：寫個 unit test 確認 confidence 0.85 不會被過度懲罰；高 confidence 但未被偵測的攻擊（confidence < threshold）拿到 max reward。

### Phase 3：擴展動作空間（核心優化）

#### 修 6：補實裝 3 個資料層 Manipulator
**新檔**：`src/agents/red_agent/manipulators/data.py`

實作三個類別繼承 `BaseManipulator`：
- `CherryPickingManipulator`（CHERRY_PICKING）
- `OutlierHidingManipulator`（OUTLIER_HIDING）
- `BaselineManipulator`（BASELINE_MANIPULATION）

**重點**：這些 manipulator 操作的不是 chart_config，是 **data DataFrame** 本身。所以：
- `apply()` method 要接收並回傳 modified data
- 需要修改 `RedAgent.generate_misleading_chart()` 讓它能 forward modified data
- 需要修改 ChartConfig flow 讓它能搭配 modified data

**對 freeform 模式**：需要 ALLOWED_FIELDS 加入新欄位（修 7）

**參考實作骨架**：
```python
# src/agents/red_agent/manipulators/data.py

import pandas as pd
import numpy as np
from typing import Any, Dict
from .base import BaseManipulator
from src.data.misleader_types import MisleaderType


class CherryPickingManipulator(BaseManipulator):
    """Selectively keep favorable data points to mislead."""

    misleader_type = MisleaderType.CHERRY_PICKING

    def apply(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        severity: float,
    ) -> tuple[pd.DataFrame, ChartConfig, Dict[str, Any]]:
        # severity controls how much data to drop
        # 0.3 → drop 20%, 0.6 → drop 40%, 0.9 → drop 60%
        drop_ratio = 0.2 + (severity - 0.3) * (0.6 / 0.6)
        drop_ratio = min(0.7, max(0.1, drop_ratio))

        # Drop rows with values below median (favor visualizing only highs)
        # Or drop rows that contradict a chosen narrative
        if 'value' in data.columns:
            threshold = data['value'].quantile(0.5)
            modified = data[data['value'] > threshold].reset_index(drop=True)
        else:
            # Random drop as fallback
            n_keep = int(len(data) * (1 - drop_ratio))
            modified = data.sample(n=n_keep, random_state=42).reset_index(drop=True)

        return modified, config, {
            "applied": True,
            "manipulation": "cherry_picking",
            "rows_dropped": len(data) - len(modified),
            "severity": severity,
        }


class OutlierHidingManipulator(BaseManipulator):
    """Remove outliers to hide problems / variability."""

    misleader_type = MisleaderType.OUTLIER_HIDING

    def apply(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        severity: float,
    ) -> tuple[pd.DataFrame, ChartConfig, Dict[str, Any]]:
        if 'value' not in data.columns:
            return data, config, {"applied": False, "reason": "no value column"}

        # IQR method, severity controls how aggressive
        q1 = data['value'].quantile(0.25)
        q3 = data['value'].quantile(0.75)
        iqr = q3 - q1
        # severity 0.3 → 1.5*IQR (mild), 0.9 → 0.5*IQR (aggressive)
        multiplier = 1.5 - (severity - 0.3) * (1.0 / 0.6)
        multiplier = max(0.5, min(2.0, multiplier))

        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        modified = data[(data['value'] >= lower) & (data['value'] <= upper)]
        modified = modified.reset_index(drop=True)

        return modified, config, {
            "applied": True,
            "manipulation": "outlier_hiding",
            "outliers_removed": len(data) - len(modified),
            "severity": severity,
        }


class BaselineManipulator(BaseManipulator):
    """Manipulate the visual baseline / reference point.

    Distinct from TruncatedAxis: this manipulates the IMPLICIT baseline
    (e.g., what is "zero" or "normal") rather than chopping the axis.
    Implementation: shifts the data values so visual differences look
    different relative to a misleading reference point.
    """

    misleader_type = MisleaderType.BASELINE_MANIPULATION

    def apply(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        severity: float,
    ) -> tuple[pd.DataFrame, ChartConfig, Dict[str, Any]]:
        if 'value' not in data.columns:
            return data, config, {"applied": False, "reason": "no value column"}

        modified = data.copy()
        # Shift baseline: severity 0.3 → shift 10%, 0.9 → shift 50%
        shift_ratio = 0.1 + (severity - 0.3) * (0.4 / 0.6)
        shift_ratio = max(0.05, min(0.6, shift_ratio))

        baseline_shift = modified['value'].mean() * shift_ratio
        modified['value'] = modified['value'] - baseline_shift

        return modified, config, {
            "applied": True,
            "manipulation": "baseline_manipulation",
            "shift_amount": float(baseline_shift),
            "severity": severity,
        }
```

**然後在 `registry.py:147-172` 註冊**：
```python
from .data import (
    CherryPickingManipulator,
    OutlierHidingManipulator,
    BaselineManipulator,
)

MANIPULATOR_REGISTRY: Dict[MisleaderType, Type[BaseManipulator]] = {
    # ... 現有 17 個 ...
    MisleaderType.CHERRY_PICKING: CherryPickingManipulator,
    MisleaderType.OUTLIER_HIDING: OutlierHidingManipulator,
    MisleaderType.BASELINE_MANIPULATION: BaselineManipulator,
}
```

**注意**：需要審慎檢查 RedAgent.generate_misleading_chart() 和 trainer.py 怎麼處理 manipulator 回傳的 data。如果現有架構假設 data 不變、只 config 變，需要小幅 refactor 讓 modified data 流到 chart render 階段。

**驗收**：
- 寫 unit tests 確認三個 manipulator 都能正確 apply
- 跑 dry-run 確認 Red Agent 可以 emit 這三個類型
- 跑 1 個 epoch（限制 episodes=10）確認沒 crash

#### 修 7：擴展 Freeform ALLOWED_FIELDS
**File**: `src/agents/red_agent/freeform_manipulator.py:88-136`

當前 ALLOWED_FIELDS 只有 chart_config 欄位（48 個），不包含 data。

要加：
```python
ALLOWED_FIELDS: Dict[str, Tuple[type, ...]] = {
    # ... 現有欄位 ...

    # exp6: Data-layer manipulations (修 7 配合修 6)
    "data.cherry_pick_threshold": (int, float),  # threshold below which to drop
    "data.cherry_pick_keep_ratio": (float,),  # what fraction to keep, [0.1, 0.9]
    "data.outlier_iqr_multiplier": (float,),  # IQR multiplier for outlier detection [0.5, 2.0]
    "data.baseline_shift_ratio": (float,),  # baseline shift as fraction of mean [0.05, 0.6]
}
```

需要相應更新 `ConfigFieldMapper.apply_modification()` 處理 `data.*` 路徑——這些不寫入 chart_config，而是傳給對應的 data manipulator。

**注意**：ConfigFieldMapper 目前只處理 ChartConfig 欄位，要 refactor 讓它能 dispatch 到 data manipulator。

**建議實作**：
- `apply_modification()` 看 path 開頭：`data.*` → 呼叫 data manipulator；其他 → 現有邏輯
- Freeform manipulator 收集 data manipulations，回傳 (modified_data, modified_config, all_results)

**驗收**：
- 寫 unit tests
- 跑 dry-run 確認 freeform LLM prompt 看到新欄位 whitelist
- 跑 1 個 epoch 確認 freeform 模式能用新欄位

#### 修 9：Severity 套用 type metadata 的 min/max
**File**: `src/agents/red_agent/agent.py` (RuleBasedSelector + RedAgent)

當前：`_severity_to_float(target_severity)` 直接傳給 manipulator
要改：根據 selected misleader type，clamp severity 到 type metadata 的 [min, max] range

```python
from src.data.misleader_types import MISLEADER_TAXONOMY

def _clamp_severity_for_type(
    self, severity_float: float, misleader_type: MisleaderType
) -> float:
    """Clamp severity to the type-specific metadata range."""
    metadata = MISLEADER_TAXONOMY.get(misleader_type)
    if metadata:
        return max(metadata.min_severity,
                   min(metadata.max_severity, severity_float))
    return severity_float
```

在所有 strategy 創建處呼叫：
- `RuleBasedSelector.select()` 創建 MisleadingStrategy 時
- `BanditStrategySelector.select()` 同上
- `RedAgent._build_strategies()` 同上

**驗收**：
- INVERTED_AXIS（min=0.5）即使 target=0.3 也會 clamp 到 0.5
- MISSING_AXIS_LABELS（max=0.5）即使 target=0.9 也會 clamp 到 0.5

### Phase 4：Curriculum & Bandit 細節

#### 修 8：lower_level_ratio 衰減更激進
**File**: `experiments/configs/exp6_vl7b_adversarial.yaml`（你的新 config）

```yaml
curriculum:
  lower_level_ratio: 0.15  # was 0.30
  # OR consider exponential decay (need code change in curriculum.py)
```

**驗收**：dry-run 確認 sampling weights，L5 階段低 level 類型總佔比 < 20%

#### 修 10：UCB1 加 pseudocount
**File**: `src/agents/red_agent/bandit_selector.py:361-408`

當前 untried 策略 UCB = `inf`（優先選）+ 首次成功就被鎖定
改為：untried 用 pseudocount `(success=1, count=2)` 開始，不是 inf

```python
def _ucb_score(self, strategy_type: MisleaderType, total_n: int) -> float:
    n = self.total_count.get(strategy_type, 0) + 2  # pseudocount
    success = self.success_count.get(strategy_type, 0) + 1  # pseudosuccess
    mean_reward = success / n
    exploration = self.exploration_weight * sqrt(log(max(total_n, 1)) / n)
    return mean_reward + exploration
```

也要把 untried 優先邏輯改溫和：只在 total_n < num_arms * 2 時優先選 untried。

**驗收**：寫 unit test 確認首次成功不會把 UCB 推到無限大；跑 1 epoch 確認策略選擇分布合理。

#### 修 11：Combo 全局搜尋
**File**: `src/agents/red_agent/bandit_selector.py:309-360`

當前：第二層 UCB 限制 `if primary in key`
改為：所有 combo（無論誰是 primary）一起 UCB

要 refactor `_ucb_select_combo_partner`，把它改成 `_ucb_select_full_combo`：
- 不分階段選 primary 再選 partner
- 直接在所有 valid combo（applicable types 的 2-3 元組）上做 UCB
- 注意 combo_stats 的 key 要 normalized（sorted tuple）

**驗收**：寫 unit test 確認 combo 選擇能跨 primary 探索；跑 1 epoch 確認 combo distribution 比之前更均勻。

---

## 4. 不要做的事

- **不要寫論文**。論文有別人負責。你只做優化。
- **不要碰 docs/audit/ 和 docs/analysis/ 的舊報告**——它們是論文素材
- **不要重新跑 exp5b/c/d/d2/e**——這些是 baseline，要保留
- **不要刪除任何現有的 yaml**——只新增 `exp6_vl7b_adversarial.yaml`
- **不要動 docs/research/** 那三個 markdown
- **不要 commit 論文 docx 或 binary 檔案**

## 5. 工作流程建議

### Step 1：建立新分支
```bash
git checkout feature/vl7b-adversarial
git pull origin feature/vl7b-adversarial
git checkout -b feature/exp6-system-optimization
```

### Step 2：分階段實作（用 subagent 平行處理）

可以派 subagent 處理具體任務：
- **Backend Engineer agent**：實作 3 個 data manipulator
- **Backend Engineer agent**：refactor freeform manipulator + ConfigFieldMapper 處理 data 欄位
- **QA agent**：寫 unit tests 並驗證
- **Explore agent**：找你不確定的 cross-references

每個 Phase 結束後 commit。

### Step 3：建立新 config 檔
複製 `experiments/configs/exp5e_vl7b_adversarial.yaml` → `exp6_vl7b_adversarial.yaml`，套用：
- 新增 `agents.blue_agent.detection_threshold: 0.4`
- 新增 `curriculum.lower_level_ratio: 0.15`
- 保留 combo penalty 設定（weight=0.10, window=50, power=1.0 — 改回 linear, exp5e 證明 power=2 沒用）
- 改 wandb name 和 output paths 為 `exp6_*`

### Step 4：本地測試
```bash
# 跑全套 unit tests
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest tests/ --no-header -q

# 預期：可能有 2 failed + 7 errors（既有的，與你改動無關）
# 你新加的測試應該全綠
```

```bash
# Dry-run 驗證 config
/Users/weiqihong/miniconda3/envs/adviz/bin/python \
    experiments/exp5_vl7b_adversarial.py \
    --config experiments/configs/exp6_vl7b_adversarial.yaml \
    --seed 42 --dry-run
```

### Step 5：Commit & merge & push
```bash
git add <files>
git commit -m "feat: exp6 — comprehensive system optimization (11 fixes)"

# Merge 回 main feature branch
git checkout feature/vl7b-adversarial
git merge feature/exp6-system-optimization --no-ff -m "Merge exp6 optimization"
git push origin feature/vl7b-adversarial
```

### Step 6：寫 server prompt
產出一個 prompt 給使用者，貼給 server 的 Claude Code 跑 seed 42 訓練。需要：
- pull 最新 commit
- 跑 unit tests 確認
- dry-run 確認
- 啟動訓練
- 監控指標

## 6. 驗收標準

訓練跑完後（30 小時）對比 exp5e seed 42（baseline）：

| Metric | exp5e s42 | exp6 預期 |
|---|---|---|
| Max curriculum level | 5 | 5（保持）|
| L1 top-1 combo share | ~10% | ≤ 20%（保持低）|
| L2-L5 top-1 combo identity | baseline+color+truncated | **不同**（attractor 換掉）|
| L2 top-1 combo share | 56.5% | < 35% |
| L2 combo entropy | 3.02 | > 4.0 |
| Misleader types used | 15/28 | ≥ 18/28 |
| **Cherry+color 出現率** | 0.8% | > 5% |
| **Outlier_hiding 出現率** | 0% | > 2% |
| Blue accuracy mean | 75-85% | 變化（可能略降，正常） |
| Red WR mean | 5-15% | 變化（可能略升，正常） |

**最重要的成功指標**：
1. attractor 換掉（不再是 baseline+color+truncated）
2. 至少 3 個之前 0% 的類型（cherry, outlier, baseline）出現 > 2%
3. L2 top-1 share < 35%

如果這 3 點達到，論文就能寫「我們發現原本 attractor 是動作空間限制造成，擴展後系統真正多樣化」。

## 7. 重要參考檔案

### 讀這些理解現況
- `docs/audit/2026-04-28-system-audit.md`（最完整的 audit 報告）
- `docs/analysis/exp5b_dual_seed_report.md`（之前的實驗結果）
- `docs/analysis/exp5e_red_action_space_audit.md`（attractor 分析）
- `CLAUDE.md`（專案概述、虛擬環境路徑等）

### 改這些
- `src/agents/red_agent/novelty_classifier.py`（修 1）
- `experiments/exp5_vl7b_adversarial.py`（修 2）
- `src/llm/vllm_client.py`（修 3）
- `src/agents/blue_agent/agent.py`（修 4）
- `src/agents/blue_agent/fusion.py`（修 4）
- `src/training/trainer.py`（修 5）
- `src/agents/red_agent/manipulators/data.py`（新檔，修 6）
- `src/agents/red_agent/manipulators/registry.py`（修 6 註冊）
- `src/agents/red_agent/freeform_manipulator.py`（修 7）
- `src/agents/red_agent/agent.py`（修 9）
- `src/agents/red_agent/bandit_selector.py`（修 10、11）

### 新增這些
- `experiments/configs/exp6_vl7b_adversarial.yaml`
- `tests/training/test_data_manipulators.py`（修 6 對應測試）
- `tests/training/test_learnability_reward.py`（修 5 對應測試）
- `tests/training/test_severity_clamping.py`（修 9 對應測試）

## 8. 環境注意事項

- **Python**: 必須用 `/Users/weiqihong/miniconda3/envs/adviz/bin/python`（不要用系統 python）
- **Branch**: 從 `feature/vl7b-adversarial` 長出 `feature/exp6-system-optimization`
- **Server**: 訓練在另一台機器跑（GPU 1, RTX Pro 6000 96GB）。你只負責 push code，不需要實際跑訓練。

## 9. 你的最終交付

完成後給使用者：

1. **PR 描述**：列出所有 11 個修復 + 對應 commit
2. **Server execution prompt**：完整的 prompt 讓使用者貼給 server
3. **驗收 checklist**：訓練跑完後要看的指標清單
4. **失敗 fallback plan**：如果訓練 crash 或結果遠不如預期，下一步怎麼辦

---

## 10. 重要提醒

- **Auto mode 是允許的**：使用者偏好你直接動手做，不要太多確認
- **使用 subagent**：你要保持 context 乾淨，重複性工作（找 file、寫實作、寫測試）派給 backend-engineer 或 explore agent
- **不要破壞 backwards compat**：所有改動的 default 行為要保留（例如新加的 config 欄位預設關閉 / 預設 0）
- **保留 exp5x 可重現**：你的修改不能讓舊實驗的 results 改變

開始吧。
