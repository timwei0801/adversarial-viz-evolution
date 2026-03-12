# Issue #40: Blue Agent 未知模式自適應

**日期**: 2026-03-12
**Issue**: #40
**狀態**: 完成

## 背景

Red Agent 透過 Issue #39 的 free-form manipulation 能產生超越 28 種預定義 MisleaderType 的新型態攻擊。Blue Agent 需要自適應能力來偵測並學習這些未知模式，形成共同進化迴路。

## 技術決策

### Config Diff Engine

**設計**：遞迴比對兩個 ChartConfig 的所有可操縱欄位，跳過結構性欄位（chart_type, x_field 等）。

**比對範圍**：
- Top-level: title, subtitle, width, height, aspect_ratio, use_3d, tilt_angle, rotation_angle
- Nested: x_axis/y_axis (11 個欄位), color (6 個欄位), legend (4 個欄位)
- Annotations: 偵測新增的 annotations

**跳過的欄位**：chart_type, x_field, y_field, data_domain, interactive, tooltip, zoom, margin, padding, options

### UnknownPatternDetector

**異常偵測策略**：
1. 計算 config diff
2. 對每個 diff 檢查是否匹配已知 MisleaderType（重用 NoveltyClassifier 的 `_FIELD_TYPE_SIGNATURES`）
3. 無法匹配的 diff → 標記為潛在未知模式
4. anomaly_score = unmatched_ratio * 0.7 + magnitude_factor * 0.3

**選擇重用 `_FIELD_TYPE_SIGNATURES` 的理由**：
- 避免重複定義 field-to-type 映射
- 與 Red Agent 的 NoveltyClassifier 保持一致的分類標準
- 單一真理來源原則

### PatternLibrary

**設計決策**：
- Known patterns 從 `_FIELD_TYPE_SIGNATURES` 反向建構（MisleaderType → field set）
- Learned patterns 用 Jaccard similarity 做相似度比對（threshold=0.7）
- 每個 LearnedPattern 追蹤: occurrence_count, detection_rate, avg_anomaly_score
- `is_well_known` = occurrence_count >= 3（至少出現 3 次才參與決策）

**Sensitivity boost 機制**：
- 對歷史偵測率低的 pattern，提供正向 boost 增加敏感度
- boost = failure_rate * similarity * 0.1（最大 ~0.1）
- 在 `detect_with_anomaly()` 中應用

### EMA 自適應擴展

**`_adjust_for_unknown_pattern()` 策略**：
- 偵測失敗 + 高異常（>0.5）：全面降低閾值（提高警覺）+ 記錄 pattern
- 偵測成功 + 高異常：記錄 pattern 為「可偵測」
- 低異常（<0.3）：不處理（可能是已知攻擊的變體）

**全面降低 vs 針對性降低**：
- 選擇全面降低（所有 type threshold -= 0.05），因為未知攻擊的 type 無法事先知道
- 降低幅度較小（0.05），避免過度反應

### Checkpoint 整合

PatternLibrary 的 state 整合到 BlueAgent 的 `_get_model_state()` / `_load_model_state()`，包含：
- learned_patterns（全部 LearnedPattern 序列化）
- total_recordings, novel_discoveries 計數器

## 檔案變更

### 新增
| 檔案 | 說明 |
|------|------|
| `src/agents/blue_agent/unknown_pattern_detector.py` | ConfigDiff, AnomalyResult, UnknownPatternDetector |
| `src/agents/blue_agent/pattern_library.py` | PatternSignature, LearnedPattern, PatternLibrary |
| `tests/agents/test_unknown_pattern_detector.py` | 19 個單元測試 |
| `tests/agents/test_pattern_library.py` | 32 個單元測試 + 整合測試 |

### 修改
| 檔案 | 修改內容 |
|------|----------|
| `src/agents/blue_agent/agent.py` | 新增 detect_with_anomaly(), _adjust_for_unknown_pattern(), 整合 PatternLibrary checkpoint |
| `src/agents/blue_agent/__init__.py` | 新增 exports |
| `src/training/trainer.py` | 訓練迴圈整合 anomaly detection + pattern_library metrics |

## 測試結果

- 新增測試：51 個（19 + 32）
- 全部測試：896 passed, 10 skipped, 0 failed
- 無 regression

## 對論文的支撐

- **RQ2**：Blue Agent 能透過 PatternLibrary + EMA 自適應，對未知攻擊保持偵測能力
- **共同進化敘事**：Red 創新 → Blue 學會 → Red 被迫再創新 → 雙方能力螺旋上升
- **可視化指標**：pattern_library.learned_patterns 成長曲線、detection_rate 隨 epoch 變化
