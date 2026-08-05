# experiments/ 導覽

📖 **Language / 語言:** [English](README.md) · **繁體中文**

實驗腳本與設定檔。每個實驗的**結果分析**在 [docs/analysis/](../docs/analysis/)，
**執行產出**在 [outputs/](../outputs/README.zh-TW.md)（該處有實驗 ↔ 論文章節對照表）。

## 重點入口

| 位置 | 內容 |
|------|------|
| [configs/](configs/) | 全部實驗的正式 YAML 設定檔（100+，依 exp 編號命名；exp30/exp31 為 Dual-GRPO 定版、v25cls 為分類頭） |
| `v25cls_*.py` | **分類頭主結果**：特徵抽取 → 訓練 → 評測三部曲 |
| `exp7_vl7b_adversarial.py` | Phase 1 Dual-GRPO 對抗訓練主 runner |
| `run_full_fusion_ablation.py`、`run_modality_ablation.py` | §5.5 融合消融、模態消融 |
| `run_*_eval.py`、`aggregate_external_eval.py` | 外部基準評測與彙整 |
| [results/](results/) | 實驗結果 JSON（依實驗＋seed＋時間戳命名） |

## 子資料夾

| 資料夾 | 內容 |
|--------|------|
| `analysis/` | 結果分析輔助腳本 |
| `phase2/` | Phase 2 Generator 自進化實驗腳本 |
| `red_combo/` | Red combo 攻擊管線實驗（含渲染驗證矩陣） |
| `stage1/` | Stage 1 藍方複雜圖補訓練 |
| `blindspot17/` | 17 類盲點掃描 |
| `oracle_step1/`、`oracle_audit/` | Oracle 標註實驗與稽核 |
| `render_audit/` | 渲染器稽核 |
| `idea3/` | 第三方渲染器（Plotly）重現實驗 |
| `scout/` | 前導掃描（scout run）腳本 |
| `thesis_demos/` | 論文展示圖表生成 |
| `templates/` | 實驗模板 |
| `validation_charts_v7e/`、`validation_results/` | Claude judge 驗證圖表與結果 |
| `audit/` | 實驗稽核 |
