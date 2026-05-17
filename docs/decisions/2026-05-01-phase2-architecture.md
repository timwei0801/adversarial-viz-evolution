# Phase 2 系統架構技術決策

**日期**：2026-05-01
**狀態**：已決定，待 agent team 實作
**對應 Issue**：Phase 2 自進化系統實作
**相關文件**：[`docs/thesis/phase2_strategy.md`](../thesis/phase2_strategy.md)

---

## 決策 1：採用 α + γ 漸進式架構

詳見 [phase2_strategy.md](../thesis/phase2_strategy.md)。

---

## 決策 2：α/γ 共用基礎元件

### 設計原則
α 是 γ 的子集，90% 程式碼共用，避免雙倍工程量。

### 模組劃分

```
src/training/
├── phase2_pipeline.py         # 共用：Generator + Critic + RewardCalculator pipeline
├── phase2_alpha_runner.py     # α 獨有：no-training inference loop
├── phase2_gamma_trainer.py    # γ 獨有：LoRA training loop with reward feedback
└── phase2_episode_collector.py # 共用：episode 收集 (γ 需要、α 簡化版)

src/agents/generator/
└── agent.py                    # 既有，加 LoRA support hook (γ 需要)

experiments/
├── phase2_alpha.py             # α 主腳本
├── phase2_gamma.py             # γ 主腳本
└── configs/
    ├── phase2_alpha_v4critic.yaml
    ├── phase2_alpha_v5critic.yaml
    └── phase2_gamma_v5critic.yaml
```

---

## 決策 3：Generator 採用既有 GeneratorAgent

### 為何不用 vanilla Qwen2.5-VL

`src/agents/generator/agent.py` 已經實作：
- `generate()` 含迭代式 critic refinement
- 6 個 helper：`_analyze_data`, `_parse_requirement`, `_recommend_chart_type`, etc.
- `set_critic()` 已支援接 Blue Agent

→ α 直接呼叫 `generator.generate(data, requirement)` 即可，不用重寫。

### γ 的 Generator 升級

γ 階段需要在 GeneratorAgent 上加：
- LoRA adapter 載入機制（類似 Blue/Red）
- LLM-driven generation hook（替代部分規則式邏輯）
- 訓練 episode 紀錄

---

## 決策 4：Critic 採用 Phase 1 訓練的 Blue (v4 / v5)

### 載入策略

```python
# Phase 2 載入 Phase 1 LoRA checkpoint
blue = BlueAgent(config)
blue.load_lora_adapter(
    checkpoint_path="outputs/exp6sysopt_v5_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/v4"
)
generator.set_critic(blue)
```

### 跨 Critic 對比設計

α 跑兩次：
1. 用 v4 Blue checkpoint 跑 → 對照組
2. 用 v5 Blue checkpoint 跑 → 主結果

論文敘事：「Critic 能力提升直接傳遞到 Generator 表現」。

---

## 決策 5：6 維度 Reward 由既有 RewardCalculator 提供

### 維度分配

| 維度 | 計算方式 | 權重 |
|------|---------|------|
| `no_misleading` | Blue Agent critique → 1 - severity | 30% |
| `chart_type_fit` | 規則：chart type 是否適配 data | 15% |
| `visual_clarity` | 規則：legend/labels/title 完整性 | 15% |
| `data_ink_ratio` | 規則：Tufte's data-ink ratio | 15% |
| `aesthetic` | 規則：colors/spacing | 10% |
| `accessibility` | 規則：color blindness, contrast | 15% |

→ Blue 只負責 30%，其他 70% 由 [`src/training/reward.py`](../../src/training/reward.py) 既有實作。

---

## 決策 6：測試資料集設計

### 規模
50-100 個資料集，涵蓋多種場景：
- 業務數據（銷售、收入、市佔）
- 時間序列（股價、用戶數、溫度）
- 科學數據（實驗結果、統計分布）
- 公開數據（人口、教育、健康）

### 來源優先順序
1. **ChartQA test set**（如果 server 上已有）
2. **手動構造**（用 LLM 生成 + 程式驗證）
3. **公開資料集抽樣**（Kaggle 等）

### 格式
```json
{
  "id": "ds_001",
  "domain": "business",
  "data": <CSV or JSON>,
  "requirement": "Show quarterly revenue trends across regions",
  "metadata": {"chart_hint": null, "expected_complexity": "medium"}
}
```

---

## 決策 7：γ 訓練範式選擇

### 候選方案
| 方案 | 優點 | 缺點 |
|------|------|------|
| **SFT (best-of-N)** | 簡單、跟 Phase 1 一致 | 仍可能 modal collapse |
| **DPO** | 不會 collapse、TRL 支援 | 需要 winner/loser pair 設計 |
| **PPO/GRPO** | 真正 RL、最強 | 工程複雜、第一次風險高 |

### 決定：先 SFT (best-of-N)，視結果決定要不要升級

理由：
- γ 第一次跑用最熟悉的 SFT 範式（與 Phase 1 一致）
- 如果 γ-SFT 也 collapse → 強化 Phase 1 finding，論文有材料
- 如果有時間（5 月底前）再考慮升 DPO

### SFT (best-of-N) 機制
```
for epoch:
    for dataset in batch:
        candidates = [Generator.generate(data) for _ in range(N=4)]
        scores = [RewardCalc.compute(c) for c in candidates]
        best = candidates[argmax(scores)]
    Generator_LoRA.finetune(best_examples)  # 只訓練 best
```

---

## 決策 8：Mac 開發 + Server 訓練分工

### Mac 端（agent team 工作範圍）
- 寫 `phase2_pipeline.py`, `phase2_alpha_runner.py`, `phase2_gamma_trainer.py`
- 寫 yaml configs
- Smoke test（不啟動 LLM、用 mock）
- 寫 unit tests
- 寫 server execution prompt

### Server 端（後續執行）
- α inference 跑（GPU 0 或 1）
- γ training 跑（GPU 0，避開 v5 在跑的 GPU 1）
- Result JSONs 存 + git push 回 mac

---

## 決策 9：QA 驗收標準

### α 驗收
- [ ] `phase2_alpha.py --smoke-test` 用 mock Blue 跑 5 個 dataset 不出錯
- [ ] 6 維度 reward 數值都在 [0, 1] 範圍
- [ ] 「有 critic」vs「無 critic」分數有差異（不論方向）
- [ ] 輸出 JSON 結構完整（per-dataset scores + summary stats）

### γ 驗收
- [ ] `phase2_gamma.py --smoke-test` 跑 1 個 epoch（5 dataset, N=2）不出錯
- [ ] LoRA adapter 能成功 finetune + reload
- [ ] Reward signal 能進入 SFT 訓練資料
- [ ] Episode JSON 完整

### 整體驗收
- [ ] 所有新 module 有 unit test (≥80% coverage on new code)
- [ ] `pytest tests/training/test_phase2_*.py` 全 pass
- [ ] Git commit history 清楚（每個 logical change 一個 commit）
- [ ] Server execution prompt 完整可用
