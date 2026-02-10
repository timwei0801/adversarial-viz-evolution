# 技術決策記錄：Red Agent LLM 增強策略整合

## 基本資訊
- **Issue**: #27 [M3] 整合 Red Agent LLM 增強策略
- **日期**: 2026-02-10
- **狀態**: 已完成

## 背景

`llm_strategy.py` 中的 `LLMStrategySelector` 已有完整架構（Issue #6 產出），包含：
- LLM 攻擊面分析
- LLM 策略推薦
- 效能追蹤機制

但 `agent.py` 中的 `LLMEnhancedSelector` 仍是 stub，僅回傳 rule-based 結果。
需要將兩者整合，讓 `strategy_mode="llm_enhanced"` 真正透過 LLM 進行策略選擇。

## 決策

### 1. LLM 客戶端注入模式

採用**建構子注入**，與 Blue Agent (Issue #25) 一致：

```python
agent = RedAgent(config=config, llm_client=ollama_client)
```

**未採用方案**：在 Config 中存放 LLM 客戶端
- `dataclass` 不適合存放非序列化物件
- 與 checkpoint save/load 衝突

### 2. Async → Sync 橋接

`LLMStrategySelector` 的方法都是 async（因為 LLM 呼叫是 async），
但 `RedAgent.generate_misleading_chart()` 是同步的。

採用**多層 fallback 的 event loop 橋接**：
1. 嘗試取得現有 event loop
2. 如果 loop 正在運行（Jupyter/async trainer），用 ThreadPoolExecutor
3. 如果沒有 loop，用 `asyncio.run()`

**理由**：訓練框架（`trainer.py`）可能在 async context 中呼叫 RedAgent，
需要兼容多種執行環境。

### 3. 雙層 Fallback 機制

```
LLMEnhancedSelector.select()
    ├─ 有 data+config → _run_llm_selection()
    │   └─ LLMStrategySelector (內部有 LLM fallback)
    │       ├─ LLM 成功 → LLM 推薦的策略
    │       └─ LLM 失敗 → 內部 fallback 策略 (低 confidence)
    └─ 無 data+config 或例外 → RuleBasedSelector (父類)
```

兩層 fallback 確保系統在任何情況下都能運行：
- **LLM 內部 fallback**：LLMStrategySelector 自帶，返回低 confidence 結果
- **外部 fallback**：LLMEnhancedSelector 退回 rule-based

### 4. 效能追蹤整合

在 `RedAgent.update()` 中，將 Blue Agent 的偵測結果回饋給 `LLMStrategySelector.record_outcome()`。
LLM 在後續策略選擇時可以參考歷史效能數據。

追蹤的指標：
- 各策略的使用次數
- 各策略的成功率（躲過偵測的比例）
- 各策略的平均嚴重度
- Blue Agent 的偵測信心度

## 程式碼變更

### 修改檔案
- `src/agents/red_agent/agent.py`
  - `RedAgentConfig` 新增 `llm_strategy_temperature` 欄位
  - `RedAgent.__init__` 新增 `llm_client` 參數
  - `_init_strategy_selector()` 支援 LLM 客戶端注入（含缺少時自動 fallback）
  - `generate_misleading_chart()` 傳遞 `data`/`config` 給 selector
  - `update()` 整合效能追蹤回饋
  - `LLMEnhancedSelector` 完全重寫，整合 `LLMStrategySelector`
  - `RuleBasedSelector.select()` 和 `RLPolicySelector.select()` 簽名擴展

### 新增檔案
- `tests/agents/test_red_agent_llm_integration.py` — 18 個整合測試

## 測試結果

- 新增整合測試：18 個，全部通過
- 全部測試：431 passed, 5 skipped, 0 failed
- 既有測試未受影響

## 後續工作

- 在 GPU server 上用真實 Ollama 做 smoke test
- 在 Phase 1 實驗中比較 rule_based vs llm_enhanced Red Agent 的效果差異
- 可作為論文 ablation study 的一個維度
