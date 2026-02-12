# Issue #29: 實作 Red/Blue Agent 學習機制 (Bandit + EMA)

**日期**: 2026-02-12
**Issue**: #29
**狀態**: 完成

## 背景

口試委員審查意見 2.1（致命問題）指出 Agent 沒有真正的學習機制：
- Red Agent 策略選擇是均勻隨機 `random.choice()`
- Blue Agent 閾值和融合權重始終是初始值
- 觀察到的改善完全來自 Curriculum 難度變化

## 技術決策

### Red Agent: UCB1 Multi-Armed Bandit

**選擇理由**：
- 不需要大量數據即可開始學習（vs. 神經網路需要大量 episode）
- UCB1 有理論保證（regret bound）
- 實作簡單且可解釋
- 每個 MisleaderType 作為一支 arm，reward = 是否成功騙過 Blue

**UCB1 公式**：
```
score(i) = mean_reward(i) + c * sqrt(ln(N) / n_i)
```
- `c = 1.414 (sqrt(2))`：理論最優的 exploration-exploitation 平衡
- 未嘗試的策略回傳 infinity（優先探索）

**整合方式**：
- 新增 `BanditStrategySelector` 繼承 `RuleBasedSelector`
- `RedAgentConfig` 新增 `strategy_mode = "bandit"` 選項
- 保留 `rule_based` 和 `llm_enhanced` 模式不受影響

### Blue Agent: EMA 自適應

**閾值調整**：
- 漏偵測（false negative）→ EMA 向 0.3 靠近（降低閾值，更敏感）
- 假陽性（false positive）→ EMA 向 0.7 靠近（提高閾值，更保守）
- 學習率 `threshold_lr = 0.1`

**融合權重調整**：
- 根據正確偵測的來源（visual/config/data）增加對應權重
- 學習率 `fusion_lr = 0.05`
- 最小權重 `min_fusion_weight = 0.1`（避免歸零）
- 調整後重新正規化為 sum = 1.0

**閾值整合**：
- `_apply_thresholds()` 在 `_aggregate_results()` 中過濾 issues
- 每個 issue type 的 confidence 必須超過對應的 per-type threshold 才會被保留

### Trainer 配合修改

**豐富的 feedback 傳遞**：
- False negative → `missed_misleader_type`
- False positive → `false_positive_type`
- True positive → `correct_source`（根據 issue location 推斷 visual/config/data）

**新指標追蹤**：
- `bandit_strategy_distribution`：各策略的 success_rate 和 UCB score
- `blue_thresholds`：各 type 的當前閾值
- `blue_fusion_weights`：當前 visual/config/data 權重
- 以上指標都會寫入 wandb

### 預留介面

- `PolicyNetworkSelector`：定義了 `select()` / `update()` / `get_state()` / `load_state()` 介面
- 未來實作 RL policy network 時只需繼承此類並填入邏輯

## 檔案變更

### 新增
| 檔案 | 說明 |
|------|------|
| `src/agents/red_agent/bandit_selector.py` | BanditStrategySelector + PolicyNetworkSelector |
| `tests/agents/test_red_agent_bandit.py` | 26 個 Bandit 單元測試 |
| `tests/agents/test_blue_agent_ema.py` | 24 個 EMA 單元測試 |
| `tests/training/test_trainer_learning.py` | 15 個整合測試 |

### 修改
| 檔案 | 修改內容 |
|------|----------|
| `src/agents/red_agent/agent.py` | 新增 bandit mode、修改 update()、新增 checkpoint |
| `src/agents/blue_agent/agent.py` | 實作 EMA 閾值/融合權重、新增 threshold filtering、checkpoint |
| `src/training/trainer.py` | 豐富 feedback、新增指標追蹤、wandb logging |

## 測試結果

- 新增測試：65 個（26 + 24 + 15）
- 全部測試：564 passed, 5 skipped, 0 failed
- 所有既有測試不受影響

## 注意事項

1. EMA 學習率不宜過大，目前預設 threshold_lr=0.1, fusion_lr=0.05
2. UCB1 exploration_weight 預設 sqrt(2) ≈ 1.414，可根據實驗調整
3. 融合權重有最小值 0.1 保護，避免某個分析模組權重歸零
4. Trainer 中的 `_determine_correct_source()` 是啟發式方法，根據 issue location 推斷
