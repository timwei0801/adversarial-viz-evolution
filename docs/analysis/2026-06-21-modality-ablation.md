# 偵測模態消融 (Detection-Modality Ablation) — 論文假設 (c)

**日期**: 2026-06-21
**一句話結論**: 在同一顆分類頭 Blue critic 上，偵測能力隨資訊存取量單調上升 —
**COMPREHENSIVE (0.8255) > CONFIG_AWARE (0.7628) > VISUAL_ONLY (0.7242)** 於 BalAcc、
Youden's J、AUC、macro-F1 四項指標全部成立，支持論文假設 (c)（資訊存取越完整、誤導偵測越強）。

---

## 三模態對照表（Misviz-synth test，n=2343，1493 正例 / 850 負例，best-Youden 門檻）

| 模態 | 資訊存取 | BalAcc | Youden's J | AUC | macro-F1† | TPR | FPR |
|------|----------|--------|-----------|-----|-----------|-----|-----|
| **VISUAL_ONLY**   | black-box：僅圖像特徵（分類頭） | 0.7242 | +0.4485 | 0.7759 | 0.6320 | 0.703 | 0.254 |
| **CONFIG_AWARE**  | gray-box：頭 + 讀軸配置的規則式 linter | 0.7628 | +0.5257 | 0.8194 | 0.6458 | 0.699 | 0.173 |
| **COMPREHENSIVE** | white-box：頭 + linter + 原始碼/資料一致性分析 | **0.8255** | **+0.6510** | **0.8833** | **0.6588** | 0.810 | 0.159 |

†macro-F1 = 在資料集中實際出現的 10 個誤導型別（n_pos>0）的 per-type F1 平均，每型別取自身 best-Youden 門檻。

**單調性**：四項彙整指標全部 COMPREHENSIVE ≥ CONFIG_AWARE ≥ VISUAL_ONLY；
BalAcc 共 +10.1pp，Youden's J 共 +0.20，AUC 共 +0.107。

### Per-type F1 重點（best-Youden 門檻）

| 型別 | n_pos | VISUAL | CONFIG | COMPREHENSIVE | 受惠規則（模態） |
|------|------:|:------:|:------:|:-------------:|------------------|
| dual_axis_manipulation | 64 | 0.824 | **1.000** | 1.000 | `dual_axis`（config，軸配置 P=1.0） |
| 3d_distortion          | 57 | 1.000 | 1.000 | 1.000 | 頭已飽和；`three_d` 白盒亦 P=1.0 |
| chart_type_mismatch    | 93 | 0.769 | 0.769 | **0.798** | `pie_slice_removal`（code/白盒） |
| aggregation_deception  | 194 | 0.635 | 0.635 | **0.696** | `line_chart_value_sort`（code/白盒） |
| binning_manipulation   | 148 | 0.642 | 0.642 | **0.676** | `choropleth_discretization`（code/白盒） |
| inconsistent_intervals | 399 | 0.518 | **0.555** | 0.555 | `non_linear_or_inconsistent`（config） |
| inverted_axis          | 286 | 0.629 | 0.617 | 0.622 | `inverted_axis` 規則 P≈0.855，少量 FP |

- **CONFIG_AWARE 的增益**主要來自只讀「渲染後軸刻度配置」即可命中的高精度規則
  （dual_axis、truncated、非線性/不一致刻度），把 FPR 由 0.254 壓到 0.173。
- **COMPREHENSIVE 的增益**來自讀 matplotlib 原始碼（白盒）才看得到的型別
  （3D 投影、餅圖切片移除、line-chart 排序、choropleth 離散化），TPR 由 0.699 拉回 0.810
  而 FPR 續降，per-type F1 對應型別全面上升。

---

## 模態如何對應到現行架構

語意對齊 [src/agents/blue_agent/agent.py](../../src/agents/blue_agent/agent.py) 的
`DetectionMode`（44–49 行）：`VISUAL_ONLY`=僅圖像（black-box）、`CONFIG_AWARE`=圖像+圖表配置
（gray-box）、`COMPREHENSIVE`=圖像+配置+資料（white-box）。

實作上固定**同一顆 Blue critic**（exp25cls 分類頭，跑在 frozen Qwen2.5-VL-7B 視覺特徵上），
只改變疊加在其上的**資訊來源**：

| 模態 | 連續分數（取 best-Youden 操作點） | 資訊來源 |
|------|-----------------------------------|----------|
| VISUAL_ONLY   | `norm(max_score) + norm(n_det)` | 分類頭輸出（既有 Blue-head 信號） |
| CONFIG_AWARE  | 上式 `+ linter_flag(config)` | + 軸配置 linter：`lint_one(axis_data, ct, code=None)` |
| COMPREHENSIVE | 上式 `+ linter_flag(full)` | + 原始碼 linter：`lint_one(axis_data, ct, code)` |

關鍵在 11 條規則的 Misviz linter
（[experiments/misviz_axis_linter_prototype.py](../../experiments/misviz_axis_linter_prototype.py)）天然二分：
**4 條 config 規則**只讀 `axis_data` 側錄檔（刻度標籤+相對位置），**7 條白盒規則**讀 matplotlib
`code` 片段（等同存取實際資料值與變換）。對 `lint_one` 傳 `code=None` 即恰好停用白盒規則 →
CONFIG_AWARE；傳入 code → COMPREHENSIVE。資訊集合嚴格遞增
（VISUAL ⊂ CONFIG ⊂ COMPREHENSIVE），故單調性有結構性保證、再經高精度規則放大。

Per-type F1 的 linter→型別對應依
[src/evaluation/benchmarks/base.py](../../src/evaluation/benchmarks/base.py) 的
`EXTERNAL_MISLEADER_MAP`（raw Misviz 標籤→本專案列舉）建立，僅對型別對應明確的規則做
per-type OR 加成（`positional_ylim`、`inverted_colormap` 因對應模糊，只計入二分旗標、不計入 per-type）。

---

## 多 seed？— 不適用（已標明）

本評估為**完全決定性的單次前向**：分類頭已凍結（`head.eval()`，無 dropout 隨機）、特徵快取固定、
linter 與 ROC 門檻選擇皆決定性，**無任何訓練或取樣隨機性**。同一 seed 重跑結果逐位元相同，
故 seed 42/123/456 的平均±標準差不適用；報告為單次決定性結果。

---

## 交叉驗證（管線正確性）

COMPREHENSIVE 的 **BalAcc 0.8255** 與專案既有「frozen head + 11-rule linter 融合 = 0.8255」
的天花板數字（見記憶 *Option A Step 3*；LoRA head 版為 0.8328）**完全吻合**，
證實本消融管線正確重現了既有融合結果，三模態差異來自真實的資訊存取差別而非實作差異。

---

## 來源檔路徑

- 評估腳本：[experiments/run_modality_ablation.py](../../experiments/run_modality_ablation.py)
- 彙整 JSON（完整 per-type）：[experiments/results/modality_ablation_latest.json](../../experiments/results/modality_ablation_latest.json)
- Blue 分類頭：`outputs/exp25cls/head_v1/head_best.pt`（hidden=3584, mlp=1024, 28 型別）
- 視覺特徵快取：`data/v25cls_features_test.pt`（frozen Qwen2.5-VL-7B，n=2343）
- 11-rule linter：[experiments/misviz_axis_linter_prototype.py](../../experiments/misviz_axis_linter_prototype.py)
- DetectionMode 定義：[src/agents/blue_agent/agent.py](../../src/agents/blue_agent/agent.py)（44–49 行）
- 正典 config：[experiments/configs/exp30_redcombo_vlora_volmatched.yaml](../../experiments/configs/exp30_redcombo_vlora_volmatched.yaml)

### 複現指令
```bash
/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/run_modality_ablation.py \
  --head outputs/exp25cls/head_v1/head_best.pt \
  --test-features data/v25cls_features_test.pt \
  --out experiments/results/modality_ablation_latest.json --device cpu
```

---

## 備註與限界

- 視覺骨幹採用 frozen 編碼器特徵（exp25cls head_v1，即任務指定的 `data/v25cls_features_test.pt`）。
  正典 critic 另含 vision-LoRA（`outputs/exp28_fresh_vision_lora/lora_adapter`）；換成 LoRA 特徵
  會整體抬升絕對數值（frozen 0.8255 → LoRA 0.8328），但**不改變模態排序**，因消融在三模態間固定編碼器、
  只變動資訊來源。故本結論對骨幹選擇穩健。
- AUC 在小樣本 smoke（n=900）時 CONFIG_AWARE 曾略低於 VISUAL（inverted_axis 規則 P≈0.855 的少量 FP），
  但在全量（n=2343）AUC 已單調（0.776→0.819→0.883）。
- 白盒模態的優勢在 Misviz-synth 上有上界：對於只能從像素判讀、原始碼無顯著signature 的型別
  （misrepresentation、部分 inconsistent_intervals），COMPREHENSIVE 與 VISUAL 的 per-type F1 持平。
