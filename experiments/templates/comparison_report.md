# 實驗比較報告：{{ comparison_title }}

## 基本資訊

| 項目 | 內容 |
|------|------|
| 比較類型 | {{ comparison_type }} |
| 報告日期 | {{ report_date }} |
| 比較實驗數量 | {{ num_experiments }} |

## 比較目標

{{ comparison_objective }}

## 實驗摘要

| 實驗 | Variant | Epochs | Final Accuracy | Final Win Rate | Convergence |
|------|---------|--------|----------------|----------------|-------------|
{% for exp in experiments %}
| {{ exp.name }} | {{ exp.variant }} | {{ exp.epochs }} | {{ exp.final_accuracy }} | {{ exp.final_win_rate }} | {{ exp.convergence }} |
{% endfor %}

## 訓練曲線比較

![Comparison Curves]({{ comparison_curves_image }})

## 統計分析

### 假設檢定

**H0**: 兩種配置的最終準確率沒有顯著差異
**H1**: 兩種配置的最終準確率有顯著差異

| 檢定方法 | 統計量 | p-value | 結論 |
|----------|--------|---------|------|
| {{ test_name }} | {{ test_statistic }} | {{ p_value }} | {{ conclusion }} |

**顯著性水準**: α = 0.05

### 效果量

- **Cohen's d**: {{ cohens_d }}
- **解釋**: {{ effect_interpretation }}

## 詳細比較

### 準確率比較

| 指標 | {{ exp1_name }} | {{ exp2_name }} | 差異 |
|------|-----------------|-----------------|------|
| Final Accuracy | {{ exp1_final_acc }} | {{ exp2_final_acc }} | {{ acc_diff }} |
| Max Accuracy | {{ exp1_max_acc }} | {{ exp2_max_acc }} | {{ max_acc_diff }} |
| Avg Accuracy | {{ exp1_avg_acc }} | {{ exp2_avg_acc }} | {{ avg_acc_diff }} |
| Std Accuracy | {{ exp1_std_acc }} | {{ exp2_std_acc }} | {{ std_acc_diff }} |

### 收斂速度比較

| 指標 | {{ exp1_name }} | {{ exp2_name }} | 差異 |
|------|-----------------|-----------------|------|
| Convergence Epoch (80%) | {{ exp1_conv_80 }} | {{ exp2_conv_80 }} | {{ conv_80_diff }} |
| Convergence Epoch (90%) | {{ exp1_conv_90 }} | {{ exp2_conv_90 }} | {{ conv_90_diff }} |

### 穩定性比較

| 指標 | {{ exp1_name }} | {{ exp2_name }} |
|------|-----------------|-----------------|
| 最後 10 epochs 標準差 | {{ exp1_stability }} | {{ exp2_stability }} |
| Level 轉換次數 | {{ exp1_transitions }} | {{ exp2_transitions }} |

## 關鍵發現

### 主要差異

1. {{ finding_1 }}
2. {{ finding_2 }}
3. {{ finding_3 }}

### 優劣分析

#### {{ exp1_name }} 的優勢
{{ exp1_advantages }}

#### {{ exp2_name }} 的優勢
{{ exp2_advantages }}

## 結論與建議

### 結論

{{ conclusion }}

### 建議

{{ recommendation }}

## 附錄

### 完整配置比較

```yaml
# {{ exp1_name }} 配置
{{ exp1_config }}

# {{ exp2_name }} 配置
{{ exp2_config }}
```

---

*報告產生時間: {{ report_generation_time }}*
