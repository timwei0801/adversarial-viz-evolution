# Issue #39: Red Agent Free-form Manipulation

**日期**: 2026-03-12
**狀態**: 完成
**類別**: 功能開發 + Bug Fix

## 背景

Red Agent 受限於 28 種預定義的 `MisleaderType` enum，且 `_get_applicable_types()` 只映射了 4 種策略（14% 覆蓋率），嚴重影響 bandit/rule_based 模式的訓練多樣性，也無法支撐 RQ1 的研究宣稱。

## 決策

### Part A: 策略覆蓋修復

**問題**: `_get_applicable_types()` 只映射 TRUNCATED_AXIS, INVERTED_AXIS, THREE_D_DISTORTION, ASPECT_RATIO_DISTORTION 四種策略。

**解決方案**:
1. 擴展 `AttackSurface` 資料結構，新增 4 類弱點欄位：
   - `data_vulnerabilities`: 數據操縱弱點
   - `design_vulnerabilities`: 設計欺騙弱點
   - `cognitive_vulnerabilities`: 認知利用弱點
   - `statistical_vulnerabilities`: 統計欺騙弱點

2. 擴展 `_analyze_attack_surface()`，新增 4 個弱點掃描方法

3. 補齊 `_get_applicable_types()` 從 4 種 → 28 種完整映射

**結果**: 以 bar chart + 12 筆數據測試，可產生 18+ 種 applicable types（覆蓋率 > 64%，取決於數據特性）

### Part B: Free-form Manipulation 新模式

**核心思路**: `LLM → 直接提出 ChartConfig 修改 → 執行修改 → 事後分類`

**新增模組**:

| 模組 | 位置 | 職責 |
|------|------|------|
| ConfigFieldMapper | `freeform_manipulator.py` | 白名單欄位驗證 + 安全映射 |
| FreeFormManipulator | `freeform_manipulator.py` | 編排 LLM 呼叫 + 處理回應 |
| NoveltyClassifier | `novelty_classifier.py` | 事後分類已知類型 vs 新型態 |

**安全設計決策**:
- ConfigFieldMapper 使用嚴格白名單（38 個允許欄位）
- 每個欄位有明確的類型驗證（int/float/bool/str）
- 特定欄位有範圍驗證（aspect_ratio: 0.1-10.0, width: 100-5000）
- 不允許修改 `chart_type`, `x_field`, `y_field` 等結構性欄位
- annotations 使用 "add" action，只能新增不能刪除

**Novelty 分類邏輯**:
- 基於 field-to-type signature 映射表（_FIELD_TYPE_SIGNATURES）
- 結合 value-based 驗證（例如 y_axis.min_value > 0 才匹配 TRUNCATED_AXIS）
- novelty_score = unmatched_ratio * 0.7 + combo_novelty * 0.3
- combo_novelty 檢查 SYNERGY_MATRIX 中是否有對應組合

## 測試結果

- **新增測試**: 65 個
  - Part A (AttackSurface + coverage): 28 個
  - Part B (ConfigFieldMapper + FreeForm + Novelty + Integration): 37 個
- **全部測試**: 845 passed, 10 skipped, 0 failed
- **無 regression**

## 新增/修改檔案

### 新增
- `src/agents/red_agent/freeform_manipulator.py` — ConfigFieldMapper, FreeFormManipulator, FreeFormManipulationRecord
- `src/agents/red_agent/novelty_classifier.py` — NoveltyClassifier, NoveltyResult
- `tests/agents/test_red_agent_attack_surface.py` — Part A 測試
- `tests/agents/test_freeform_manipulator.py` — Part B 測試

### 修改
- `src/agents/red_agent/agent.py` — 擴展 AttackSurface, 弱點掃描, _get_applicable_types(), freeform mode 整合
- `src/agents/red_agent/__init__.py` — 新增 exports

## 對論文的支撐

- **RQ1**: Free-form manipulation 讓 Red Agent 能探索超越 28 種預定義類型的誤導模式
- **H2**: NoveltyClassifier 可量化「新型態比例」= novelty_score > 0.5 的修改佔比
- **策略覆蓋率**: 修復前 4/28 (14%) → 修復後 28/28 (100%)

## 後續工作

- Issue #40: Blue Agent 需要能應對 freeform 產生的新攻擊
- Issue #18: 實驗中加入 freeform vs bandit 的對比
- 訓練過程中累積 NoveltyClassifier.novel_candidates 清單
