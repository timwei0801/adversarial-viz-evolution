# 實驗報告：{{ experiment_name }}

## 基本資訊

| 項目 | 內容 |
|------|------|
| 實驗編號 | {{ experiment_id }} |
| 實驗名稱 | {{ experiment_name }} |
| 執行日期 | {{ execution_date }} |
| 執行時間 | {{ duration }} |
| 執行環境 | {{ environment }} |
| 執行者 | {{ executor }} |

## 實驗目標

{{ experiment_objective }}

## 實驗配置

### 訓練參數

| 參數 | 值 |
|------|-----|
| Phase 1 Epochs | {{ phase1_epochs }} |
| Episodes per Epoch | {{ episodes_per_epoch }} |
| Batch Size | {{ batch_size }} |
| Use Curriculum | {{ use_curriculum }} |
| Use Adaptive Curriculum | {{ use_adaptive_curriculum }} |

### 課程學習設定

| Level | Advance Threshold | Regress Threshold |
|-------|-------------------|-------------------|
| 1 | {{ level1_advance }} | {{ level1_regress }} |
| 2 | {{ level2_advance }} | {{ level2_regress }} |
| 3 | {{ level3_advance }} | {{ level3_regress }} |
| 4 | {{ level4_advance }} | {{ level4_regress }} |
| 5 | {{ level5_advance }} | {{ level5_regress }} |

### Agent 設定

| Agent | Backend | Model |
|-------|---------|-------|
| Red Agent | {{ red_backend }} | {{ red_model }} |
| Blue Agent | {{ blue_backend }} | {{ blue_model }} |
| Generator | {{ generator_backend }} | {{ generator_model }} |

## 實驗結果

### 訓練曲線

![Training Curves]({{ training_curves_image }})

### 關鍵指標

| 指標 | 最終值 | 最佳值 | 平均值 |
|------|--------|--------|--------|
| Blue Accuracy | {{ final_blue_accuracy }} | {{ max_blue_accuracy }} | {{ avg_blue_accuracy }} |
| Red Win Rate | {{ final_red_win_rate }} | {{ min_red_win_rate }} | {{ avg_red_win_rate }} |
| Blue Precision | {{ final_blue_precision }} | {{ max_blue_precision }} | {{ avg_blue_precision }} |
| Blue Recall | {{ final_blue_recall }} | {{ max_blue_recall }} | {{ avg_blue_recall }} |

### 課程學習進度

| Level | Epochs Spent | Best Accuracy | Times Visited |
|-------|--------------|---------------|---------------|
| 1 | {{ level1_epochs }} | {{ level1_best }} | {{ level1_visits }} |
| 2 | {{ level2_epochs }} | {{ level2_best }} | {{ level2_visits }} |
| 3 | {{ level3_epochs }} | {{ level3_best }} | {{ level3_visits }} |
| 4 | {{ level4_epochs }} | {{ level4_best }} | {{ level4_visits }} |
| 5 | {{ level5_epochs }} | {{ level5_best }} | {{ level5_visits }} |

### 收斂分析

- **首次達到 80% 準確率**: Epoch {{ convergence_80 }}
- **首次達到 90% 準確率**: Epoch {{ convergence_90 }}
- **最終課程等級**: Level {{ final_level }}
- **Level 轉換次數**: {{ total_transitions }} (Advance: {{ advances }}, Regress: {{ regresses }})

## 分析與討論

### 訓練動態

{{ training_dynamics_analysis }}

### 課程學習效果

{{ curriculum_analysis }}

### 觀察到的現象

1. {{ observation_1 }}
2. {{ observation_2 }}
3. {{ observation_3 }}

### 潛在問題

{{ potential_issues }}

## 結論

{{ conclusion }}

## 後續建議

1. {{ recommendation_1 }}
2. {{ recommendation_2 }}
3. {{ recommendation_3 }}

## 附錄

### A. 完整訓練日誌位置

```
{{ log_directory }}
```

### B. Checkpoint 位置

```
{{ checkpoint_directory }}
```

### C. Wandb Run Link

{{ wandb_link }}

---

*報告產生時間: {{ report_generation_time }}*
