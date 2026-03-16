# Issue #46: Blue Agent LoRA 微調學習機制

**日期**: 2026-03-16
**Issue**: #46
**狀態**: 程式碼實作完成，待實驗驗證

## 背景

Issue #41 實驗結果揭示 Blue Agent accuracy ~56%（接近隨機猜測），根本原因是 LLM backbone 權重從未在對抗訓練中更新。現有的三層統計微調（EMA threshold / fusion weights / pattern library）只是調整門檻，無法提升 LLM 本身的推理能力。

## 技術決策

### 決策 1: 使用 Unsloth + TRL SFTTrainer 進行 LoRA 微調

**選擇原因**：
- Unsloth 原生支援 Qwen2.5 系列，且 4-bit LoRA 只需 ~24GB VRAM（A6000 可負擔）
- TRL SFTTrainer 提供成熟的 ChatML 格式訓練支援
- Unsloth 內建 `save_pretrained_gguf()` 簡化 GGUF 轉換流程

**替代方案**：
- PEFT + transformers 原生：可行但缺少 Unsloth 的記憶體優化
- Ollama ADAPTER 指令：Qwen2.5 不支援，需走合併路線

### 決策 2: 滑動窗口 + 分類平衡的訓練資料策略

**選擇原因**：
- 滑動窗口（每類別 250 筆，共 1000）確保訓練資料反映最新的對抗動態
- TP/TN/FP/FN 分類平衡避免模型偏向某一方
- FN 案例教模型「應該偵測到」，FP 案例教模型「不應誤報」

### 決策 3: 每 10 epochs 觸發一次微調（可配置）

**選擇原因**：
- 需要足夠的新 episodes 才有意義（至少 100 筆）
- 太頻繁會增加訓練時間（每次 LoRA 微調約 10-30 分鐘）
- 太稀疏則模型學習滯後於對抗進度

### 決策 4: 合併 LoRA → GGUF → ollama create 的部署路線

**選擇原因**：
- Qwen2.5 不支援 Ollama 的 ADAPTER 指令
- 合併後轉 GGUF 再用 `ollama create` 是唯一可行路線
- 每個版本獨立命名（`blue-agent-evolved:v1`, `v2`...）方便追蹤

## 實作架構

```
src/training/
├── episode_collector.py  (新增) — 訓練資料收集器
│   ├── EpisodeCollector: 滑動窗口收集 TP/TN/FP/FN
│   ├── to_chatml_messages(): 轉 ChatML 格式
│   └── save_jsonl(): 匯出 JSONL 檔案
│
├── lora_finetuner.py     (新增) — LoRA 微調模組
│   ├── LoRAFineTuner: 管理完整微調 pipeline
│   ├── _load_model(): Unsloth 載入 4-bit 模型
│   ├── _run_sft(): TRL SFTTrainer 訓練
│   ├── _merge_and_save(): 合併 LoRA 權重
│   ├── _convert_to_gguf(): 轉 GGUF 格式
│   └── _register_ollama(): 註冊到 Ollama
│
├── trainer.py            (修改) — 整合到訓練迴圈
│   ├── TrainerConfig: 新增 enable_lora_finetune 等設定
│   ├── _run_phase1_epoch(): 每個 episode 收集資料
│   ├── _train_phase1(): 每 N epochs 觸發微調
│   ├── _trigger_lora_finetune(): 執行微調並切換模型
│   └── _switch_blue_agent_model(): 切換 Ollama 模型
│
└── __init__.py           (修改) — 新增 exports
```

## 設計考量

### 向後相容
- `enable_lora_finetune` 預設為 `False`，不影響現有訓練流程
- 所有 LoRA 相關邏輯用 `if self.lora_finetuner is not None` 保護

### GPU 記憶體管理
- 微調完成後立即釋放 GPU 記憶體（`_cleanup_model()`）
- 避免與 Ollama 推理同時佔用 GPU

### 容錯
- 微調失敗不會中斷訓練，只是 log warning
- 失敗時 finetune_count 回滾，下次重試

## 測試

- 24 個新測試全部通過
- 147 個既有 training 測試全部通過（無回歸）
- 測試覆蓋：EpisodeCollector、LoRAFineTuner config/logic、Trainer integration

## 下一步

1. 在 GPU server 上安裝 Unsloth + TRL 依賴
2. 跑 LoRA 微調版本的 Phase 1 實驗
3. 對比 accuracy: 無 LoRA (~56%) vs 有 LoRA
4. 記錄 LoRA 微調的額外時間成本
