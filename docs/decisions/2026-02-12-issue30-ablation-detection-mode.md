# 技術決策記錄：Blue Agent 偵測模式 Ablation Study 支援

- **日期**: 2026-02-12
- **Issue**: #30
- **狀態**: 已完成

## 背景

口試委員審查意見 2.2 指出 Blue Agent 偵測準確率過高（0.94+），可能存在資訊洩漏問題：
- Red Agent 修改 `ChartConfig` 後，Trainer 將修改後的 config 直接傳給 Blue Agent
- Blue Agent 的 `RuleBasedChecker` 可以直接檢查 config 參數，等於把 Red Agent 的修改痕跡暴露給偵測器
- 與 GPT-4V 等只看圖片的 baseline 比較不公平

## 決策

### 選擇方案：Trainer 端控制偵測模式

在 `TrainerConfig` 新增 `blue_detection_mode` 設定，由 Trainer 決定傳遞哪些參數給 `blue_agent.detect()`。

**為何不修改 Blue Agent**：Blue Agent 的 `detect()` 方法已正確支援三種 `DetectionMode`，問題僅在 Trainer 端永遠傳遞所有參數。因此只需修改 Trainer 的呼叫方式。

### 實作細節

1. **Helper 方法設計**：新增 `_get_detection_mode()` 和 `_call_blue_detect()` 兩個 helper，避免在 `_run_phase1_epoch()` 和 `_evaluate_phase1()` 中重複模式切換邏輯。

2. **參數過濾策略**：
   - `visual_only`：只傳 `chart_image`（不傳 config 和 data）
   - `config_aware`：傳 `chart_image` + `chart_config`（不傳 data）
   - `comprehensive`：傳全部三個參數

3. **雙重保險**：除了不傳遞參數外，也顯式傳 `mode=` 參數給 `detect()`，確保即使有預設值也不會走錯分支。

### 實驗配置

新增 `exp5_ablation_mode.yaml`，包含三個 variant 對應三種偵測模式，可透過 `run_experiment.py --exp 5 --variant visual_only` 執行。

## 影響範圍

### 修改檔案
- `src/training/trainer.py`：TrainerConfig 新增欄位、新增 helper 方法、修改 detect() 呼叫（2 處）、metrics 記錄
- `experiments/run_experiment.py`：variant 合併支援 training 覆蓋、解析 blue_detection_mode

### 新增檔案
- `experiments/configs/exp5_ablation_mode.yaml`：Ablation 實驗配置
- `tests/training/test_trainer_ablation.py`：23 個測試

### 向後相容
- `blue_detection_mode` 預設為 `"comprehensive"`，與修改前行為一致
- 既有 checkpoint 不受影響
- 所有 587 個既有測試通過

## 注意事項

- `VISUAL_ONLY` 模式需要 LLM Vision（llava:13b）才有實際偵測能力
- 無 LLM Vision 時 `_fallback_visual_analysis()` 只做寬高比檢查，偵測能力極弱
- Ablation 實驗應在有 Ollama + llava 的環境下執行
