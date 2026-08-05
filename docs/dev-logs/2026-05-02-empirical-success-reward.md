# Backend Dev Log: R_empirical_success (exp6sysopt-followup B)

**Date**: 2026-05-02
**Branch**: feature/vl7b-adversarial
**Author**: Backend Engineer

## 實作摘要

為 Phase 1 Red Agent reward 新增第 6 維 `R_empirical_success`，引導 Red 偏好歷史上真正繞過 Blue 偵測的 combo，而非重複使用成功率僅 5.3% 的 attractor。機制源自 OpenAI arXiv:2412.18693。weight=0 預設關閉，100% 向後相容所有既有實驗。

## 修改檔案清單

- `src/training/trainer.py`
  - `TrainerConfig`: 新增 `red_empirical_success_weight`（預設 0.0）、`red_empirical_success_window`（100）、`red_empirical_success_cold_start`（5）
  - `AdversarialTrainer.__init__`: 新增 `_combo_success_history`（defaultdict of deque，weight>0 才分配）
  - 新方法 `_splice_empirical_weight`: 從 diversity→learnability 借權重，total ≤ 1.0
  - 新方法 `_compute_empirical_success`: 查詢 per-combo rolling mean，cold start 前返回中立 0.5
  - `_calculate_red_freeform_reward`: 串接 `_splice_empirical_weight`，條件性加入 empirical_success 項
  - episode loop: 在 reward 計算後（ordering 關鍵），append 當次 success outcome 到 history
  - `freeform_reward_sums` / epoch metrics / wandb logging: 加入 `red_reward_empirical_success` 欄位

- `tests/training/test_red_empirical_success.py`（新建）

## 測試結果

```
tests/training/test_red_empirical_success.py  28 passed
tests/training/test_red_reward_v2.py          23 passed
tests/training/test_combo_penalty_reward.py   19 passed
tests/training/test_learnability_reward.py    11 passed
合計 81 passed, 0 failed
```

既有失敗（`test_create_baseline_chart`、`test_create_trainer_config_updated_epochs`）為本次變更前就存在的 pre-existing failures，與本次修改無關。

## 待整合事項

- 整合後需以 `red_empirical_success_weight: 0.15` 建立 exp6sysopt v6 yaml 進行服務端驗證
- 建議首跑 seed 42，觀察 combo_top1_share 是否收斂到 cherry+color 而非 attractor
- cold_start_min=5 / window=100 為合理初值，可視首跑結果調整
