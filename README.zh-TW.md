# ADVIZ — 對抗式自進化視覺化系統

**Adversarial Self-Evolving Visualization System：透過紅藍對抗訓練 AI 視覺化智能體**

*碩士論文 — 淡江大學統計與資料科學學系數據科學碩士班（Master's Program in Applied Statistics, Department of Statistics and Data Science, Tamkang University）*

作者：**魏祺紘（Chi-Hung Wei）** · 指導教授：**高君豪 博士（Chiun-How Kao, Ph.D.）** · 畢業時間：2026 年 7 月

📄 **論文全文：**[論文正式版.pdf](<thesis-latex/論文正式版.pdf>)（正式定稿，2026 年 7 月）· [Release v1.0.0](https://github.com/timwei0801/adversarial-viz-evolution/releases/tag/v1.0.0) · [淡江大學電子學位論文服務](https://etds.lib.tku.edu.tw/ETDS/Home/Detail/U0002-2407202622405700)

[![CI](https://github.com/timwei0801/adversarial-viz-evolution/actions/workflows/ci.yml/badge.svg)](https://github.com/timwei0801/adversarial-viz-evolution/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/live-demo-brightgreen.svg)](https://timwei0801.github.io/adversarial-viz-evolution/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Base model: Qwen2.5-VL](https://img.shields.io/badge/base--model-Qwen2.5--VL-purple.svg)](https://github.com/QwenLM/Qwen2.5-VL)
[![Thesis](https://img.shields.io/badge/thesis-PDF-red.svg)](https://github.com/timwei0801/adversarial-viz-evolution/releases/download/v1.0.0/thesis.pdf)

📖 **Language / 語言:** [English](README.md) · **繁體中文**

<p align="center">
  <img src="docs/readme-assets/system-architecture.png" alt="兩階段系統：紅藍對抗自進化，再由 Critic 引導合作生成" width="820">
</p>

<p align="center">
  🕹️ <b><a href="https://timwei0801.github.io/adversarial-viz-evolution/">開啟互動展示</a></b> —
  換你當 Red 攻擊方，看訓練後的 Blue Critic 能不能抓到你的誤導圖。
</p>

---

## 一句話總結（TL;DR）

本研究透過**紅藍對抗自我對弈**訓練 AI **偵測誤導性資料視覺化**，再以進化後的偵測器作為 Critic **引導生成器**產出誠實圖表。核心是一個**機制性發現**：

> 誤導圖表偵測的瓶頸，是模型的**解碼介面，而非表徵容量**。在*相同*的視覺語言模型特徵上，把生成式 JSON 解碼介面換成凍結編碼器之上的 **Sigmoid 分類頭**，平衡準確率由 **0.57 → 0.70**；再與規則式檢查器融合後達 **0.83**。

我們同樣誠實地交代限制：分布內的提升穩健，但在分布外的*野生*圖表上，偵測能力遭遇**結構性天花板**，本研究對此（及其與「渲染器位移」的關聯）如實刻畫。

---

## 目錄

- [系統概述](#系統概述)
- [運作原理](#運作原理)
- [研究問題與假設](#研究問題與假設)
- [核心發現](#核心發現)
- [互動展示（Live Demo）](#互動展示live-demo)
- [設計重點](#設計重點)
- [專案結構](#專案結構)
- [安裝](#安裝)
- [快速開始](#快速開始)
- [資料集](#資料集)
- [模型與基礎設施](#模型與基礎設施)
- [測試](#測試) · [引用](#引用) · [授權](#授權)

---

## 系統概述

資料視覺化已成為資訊傳播的核心媒介，但誤導性視覺化（截斷軸、3D 扭曲、櫻桃挑選、框架偏誤等）也成為操縱工具。現有偵測方法普遍存在三項局限：**擴展性**不足、缺乏**上下文感知**、以及無法**自我改進**。本研究提出一個核心問題：

> *AI 能否透過對抗式自我進化，學會偵測視覺化圖表中的誤導設計，並進而指導高品質視覺化的生成？*

不同於人工撰寫視覺化規則，本系統讓兩個智能體在一個*可驗證環境*中**共同進化**——圖表渲染引擎扮演的角色，就如同程式合成中的程式碼執行器：它能確定性地驗證一個攻擊是否真的被施加。

<div align="center">
  <img src="thesis-latex/figures/fig3-1.png" width="92%" alt="系統架構：Phase 1 紅藍對抗訓練、Phase 2 Critic 引導生成、與基礎設施層。">
  <br>
  <sub><i><b>圖 1.</b> 系統整體架構。<b>Phase 1</b>：Red Agent（VL-3B）輸出 Combo 攻擊決策 → 可驗證管線施加
  → Matplotlib 渲染 → Blue Agent（凍結 VL-7B 編碼器上的分類頭）評分 → 雙方以 Dual-GRPO 更新。
  <b>Phase 2</b>：進化後的 Blue Agent 作為凍結 Critic，引導 Generator 產出誠實圖表。（論文圖 3-1）</i></sub>
</div>

---

## 運作原理

### 單一對抗回合（Phase 1 Episode）

```text
 ① 抽樣資料 + 課程級別（固定混合 L1/L2/L3 = 30/50/20）
        │
 ② Red Agent  ── 攻擊面分析 ──►  結構化 Combo 攻擊決策（JSON）
        │            {"attacks":[{"misleader_type":"truncated_axis","severity":0.8},
        │                        {"misleader_type":"framing_bias","severity":0.5}]}
        ▼
 ③ RedComboPipeline  ── 只施加「經渲染驗證」的操縱 ──►  誤導圖表
        │              （標籤 = 實際成功施加的手法 → 零標籤雜訊）
        ▼
 ④ Matplotlib 渲染 → PNG（「可驗證環境」）
        │
 ⑤ Blue Agent  ── 凍結 VL-7B 編碼器 → 28 維 Sigmoid 分類頭 ──►  信心度
        │            （＋規則式檢查器、統計式分析作為輔助證據）
        ▼
 ⑥ 計算獎勵  →  Dual-GRPO 更新（Red 學更難的攻擊・Blue 學會偵測）
```

兩個智能體形成**軍備競賽**：Blue 越強，Red 就被迫發明更難、更多樣的攻擊——而這正是逼 Blue
學會泛化、而非死記單一攻擊者的關鍵。

### 為什麼用分類頭？（核心構想）

生成式介面（要求視覺語言模型「寫出」JSON 判斷）會使其信心度陷入**雙峰坍縮**——幾乎所有預測都
落在約 0 或約 1 的兩端，中段為空，輸出無法校準。在*相同的凍結特徵*上，**Sigmoid 分類頭**依其
數學特性天然產生連續、可校準的分布（不需任何訓練資料技巧）。同一組視覺語言模型表徵，一種介面得
0.57、另一種得 0.70，正是「瓶頸在介面、而非模型」的因果證據。

---

## 研究問題與假設

RQ1、RQ2 為核心；RQ3–RQ4 刻畫邊界。

| RQ | 問題 | 結論 |
|----|------|------|
| **RQ1** | 在*相同*視覺語言模型表徵下，偵測**介面**（生成式解碼 vs. 分類頭）是否造成顯著能力落差？ | **是** — 0.57 → 0.70 平衡準確率 |
| **RQ2** | 分類頭是否從架構上消除生成式介面的**雙峰坍縮**？ | **是** — `mid_frac` 0 → 0.26 |
| **RQ3** | 分類頭與規則式 **linter** 融合能否再提升偵測？ | **是** — 0.83 平衡準確率 |
| **RQ4** | 偵測器在分布外的真實基準上**泛化**如何？ | **結構性天花板**（如實刻畫） |

---

## 核心發現

### ✅ 分布內：機制性突破

於 **Misviz-synth** 測試集（*n* = 2,343；誤導 1,493 / 正常 850）：

<div align="center">
  <img src="thesis-latex/figures/fig5-interface.png" width="56%" alt="不同偵測介面的平衡準確率：生成式 0.57 → 分類頭 0.70 → 融合 0.83。">
  <br>
  <sub><i><b>圖 2.</b> 控制視覺語言模型表徵不變，三種偵測介面的平衡準確率對照：
  生成式解碼 0.57 → 分類頭 0.70 → 與 linter 融合 0.83。（論文圖 5-1）</i></sub>
</div>

| 偵測介面 | 平衡準確率 | Youden's J | AUC |
|----------|:---------:|:----------:|:---:|
| 生成式 JSON 解碼 | 0.573 | 0.146 | — |
| 分類頭（凍結編碼器） | 0.704 | — | 0.776 |
| 分類頭（＋視覺 LoRA） | 0.722 | 0.445 | 0.801 |
| 規則式 linter（單獨） | 0.809 | 0.618 | — |
| **分類頭 ＋ linter（融合）** | **0.833** | **0.666** | — |

- **破解雙峰坍縮。** 分類頭的中段佔比（`mid_frac`）為 0.26，相對生成式解碼的近乎 0；且整個分類頭僅約
  **370 萬個可訓練參數**（`3584 → 1024 → 28`），建構於完全凍結的編碼器之上。
- **勝過基準 linter。** 11 條規則的 linter 單獨即達 0.809 平衡準確率，已超越 Misviz 基準論文的 F1 0.749；
  其中 10 條規則達 100% 精確度。

**偵測模態消融（假設 c）。** 在*同一顆*凍結分類頭上，偵測能力隨資訊存取量單調上升——黑盒（僅圖像）
→ ＋軸配置（灰盒）→ ＋繪圖原始碼（白盒）：

<div align="center">
  <img src="thesis-latex/figures/fig5-modality.png" width="56%" alt="模態消融：VISUAL 0.724 → CONFIG 0.763 → COMPREHENSIVE 0.825 平衡準確率。">
  <br>
  <sub><i><b>圖 3.</b> 偵測能力隨資訊存取量單調上升：
  VISUAL_ONLY 0.724 → CONFIG_AWARE 0.763 → COMPREHENSIVE 0.825 平衡準確率（＋10.1 個百分點）。（論文圖 5-7）</i></sub>
</div>

**與通用大型模型的對照（合成對抗圖表）。** 輕量的領域內偵測器在*領域內*圖表上顯著勝過通用大型模型：

<div align="center">
  <img src="thesis-latex/figures/fig5-fourjudge.png" width="60%" alt="四方判定者：本研究偵測器 0.943 vs Claude Opus 0.743、Sonnet 0.514、LLaVA-13B 0.457。">
  <br>
  <sub><i><b>圖 4.</b> 合成複雜對抗圖表：本研究偵測器達平衡準確率 0.943 / AUC 0.997 / 假陽性率 0.000，
  顯著領先 Claude Opus、Claude Sonnet 與 LLaVA-13B。（論文圖 5-9）</i></sub>
</div>

| 判定者 | 平衡準確率 | AUC | 召回率 | 假陽性率 |
|--------|:---------:|:---:|:------:|:-------:|
| **本研究（領域偵測器）** | **0.943** | **0.997** | 0.886 | **0.000** |
| Claude Opus | 0.743 | 0.887 | 0.571 | 0.086 |
| Claude Sonnet | 0.514 | 0.672 | 0.771 | 0.743 |
| LLaVA-13B | 0.457 | 0.629 | 0.771 | 0.857 |

### ⚠️ 分布外：誠實的天花板

在真實世界分布外基準（Misleading ChartQA ＋ HTP）上，橫跨完整消融歷程的**全部 12 個偵測器**皆落在
平衡準確率 0.45–0.50、**Youden's J ≤ 0**——這個天花板*為對抗訓練與純監督式訓練的偵測器所共有*。它們
坍縮至兩個對立的吸引子：**過度標記型**（什麼都判誤導；召回率 ≈ 0.65、假陽性率 ≈ 0.69）與**過度保守型**
（什麼都判正常；召回率 ≈ 假陽性率 ≈ 0.02）。資料層面的介入可使其在兩吸引子間翻轉，但無法逃離二元坍縮。

此表觀天花板有相當部分源自**渲染器位移**，而非偵測能力不足：

<div align="center">
  <img src="thesis-latex/figures/fig5-renderer.png" width="52%" alt="跨渲染器 AUC：Matplotlib 0.856、Plotly 0.897、未見過的 D3.js 0.730。">
  <br>
  <sub><i><b>圖 5.</b> 跨渲染器泛化：在訓練渲染器（Matplotlib）與風格相近的 Plotly 上維持高 AUC，
  但在從未見過的 D3.js 上退化（0.730）。將評估集改為與訓練一致的渲染後，平均 Youden's J 由 0.011 → 0.098（約 9 倍）。（論文圖 5-2）</i></sub>
</div>

複雜多序列版面*並非*天生就誤導（誠實 vs 誤導 AUC 0.853、集成 0.904；部署偵測器維持 AUC 0.97、假陽性率 0.016）。
真正的殘餘盲區（3D／透視扭曲）明確界定為後續工作。

### 🔁 Phase 2：Critic 引導生成器（並湧現軍備競賽）

<div align="center">
  <img src="thesis-latex/figures/fig5-phase2.png" width="56%" alt="Phase 2：Critic 開啟組保留集誤導機率 0.42 → 0.26，對照組維持不變。">
  <br>
  <sub><i><b>圖 6.</b> 以凍結的進化後偵測器作為 Critic，保留集誤導機率由 0.42 → 0.26
  （對照組維持約 0.40），三個隨機種子一致。（論文圖 5-8）</i></sub>
</div>

盲評分析進一步揭示一條完整的**攻擊遷移 → 補洞 → 再遷移**軍備競賽鏈（R1→R5）：生成器先鑽 Critic 的盲區
（獎勵駭客），每次都以零額外運算的規則層補上，直到殘餘誤導機率收斂至約 0.04——此鏈條本身即構成本研究在
對抗評估方法論上的貢獻。

> **範圍誠實性。** 分布內提升穩健；野生圖表的泛化落差如實刻畫並列為未來工作。論文以一條刻意的雙主軸呈現：
> *分布內的機制性突破* ＋ *分布外的誠實天花板*。

---

## 互動展示（Live Demo）

**→ [timwei0801.github.io/adversarial-viz-evolution](https://timwei0801.github.io/adversarial-viz-evolution/)**

單頁互動網站，把整篇論文的故事走一遍，免安裝。最好玩的部分：**換你當 Red 攻擊方**——
勾選誤導手法（截斷 Y 軸、cherry-picking、3D 透視……）套用到即時圖表上，送給訓練後的
Blue Critic 評分。如果你的圖真的誤導、而 Blue 又漏看，就是找到 AI 盲點、贏一局。

<div align="center">
  <a href="https://timwei0801.github.io/adversarial-viz-evolution/">
    <img src="docs/readme-assets/showcase-battle.png" width="88%" alt="互動展示：換你當 Red 攻擊方，勾選誤導手法挑戰 Blue Critic。">
  </a>
  <br>
  <sub><i>展示中的「挑戰 Critic」對戰模式。另含攻擊組合實驗室、Critic 基準測試瀏覽器、
  以及 Phase 2 軍備競賽故事。</i></sub>
</div>

---

## 設計重點

### 統一分類學 — 28 種誤導類型、6 大類別

整合 Pandey 等人、Lo 等人、Lisnic 等人、Misviz、Misleading ChartQA 等研究，並新增*統計欺騙*類別。每種類型
標註偵測難度、生成難度、嚴重度範圍，以及**上下文相依規則**——例如截斷 Y 軸在長條圖中構成誤導、但在股票圖中
屬業界慣例——以 `DataDomain` 查找表（`GENERAL` / `STOCK` / `TEMPERATURE`）處理。

<div align="center">
  <img src="thesis-latex/figures/fig3-4.png" width="80%" alt="28 種誤導類型組織為 6 大類別與課程級別。">
  <br>
  <sub><i><b>圖 7.</b> 28 種誤導類型，分屬 6 大類別（軸操縱、視覺扭曲、資料操縱、設計欺騙、認知利用、統計欺騙），
  並附課程級別分配。（論文圖 3-3）</i></sub>
</div>

### 可驗證、嚴重度可控的攻擊

Red Agent 輸出的結構化決策交由固定、經渲染驗證的管線（`RedComboPipeline`）執行，支援 12 種可靠渲染的類型——
因此**標籤由實際施加的手法決定**，消除標籤雜訊。**輸入相對嚴重度 Oracle** 只獎勵*對該特定圖表*真正可感知的攻擊：

<div align="center">
  <img src="thesis-latex/figures/fig-red-ladder.png" width="92%" alt="Red Agent 截斷軸嚴重度階梯：由 clean 到 severity 0.9，逐步誇大類別差異。">
  <br>
  <sub><i><b>圖 8.</b> 嚴重度可控攻擊階梯（截斷軸）。相同資料下，Red Agent 可由「幾乎無誤導」（clean）
  調至「嚴重誇大」（severity 0.9）。（論文圖 3-4）</i></sub>
</div>

### 穩定的對抗訓練 — Dual-GRPO

Red 與 Blue 各自以獨立的 GRPO 流程訓練（群組大小 8），搭配角色條件化優勢估計（**SPIRAL RAE**）、非對稱裁剪
（**DAPO** Clip-Higher）、組合頻率懲罰（**GAPO**），以及在雙邊進化下仍穩定的**固定混合課程**（L1/L2/L3 = 30/50/20）
——取代早期一旦雙方同時進化便劇烈震盪的勝率動態課程。分類頭輸出的連續信心度，正是讓 Red 的*可學習性獎勵*可微、可穩定學習的關鍵。

---

## 專案結構

```text
adversarial-viz-evolution/
├── src/
│   ├── agents/
│   │   ├── red_agent/        # combo_pipeline、manipulators、bandit/freeform（舊）、novelty
│   │   ├── blue_agent/        # classifier_head、fusion、linters、vision_analyzer、reasoner
│   │   └── generator/         # Phase 2 生成器
│   ├── data/                  # misleader_types（28 類）、chart_config、data_pool、splitting
│   ├── training/              # ngrpo_trainer、dual-GRPO workers、blue_inference_server_head、
│   │                          #   reward、curriculum、RAE baseline、phase2_* runner
│   ├── evaluation/            # metrics、benchmark、input_relative_severity、transfer_test
│   │   └── benchmarks/        # misviz_synth、misleading_chartqa、htp、misviz loader
│   ├── rendering/             # matplotlib / plotly / altair 渲染器（可驗證環境）
│   ├── llm/                   # anthropic / ollama / vllm client ＋ prompts
│   └── knowledge/ utils/      # 知識庫、工具函數
├── experiments/
│   ├── configs/               # 正典 YAML（exp30/exp31 = Dual-GRPO；v25cls = 分類頭）
│   ├── v25cls_*.py            # 分類頭特徵抽取／訓練／評估
│   ├── exp7_vl7b_adversarial.py   # Dual-GRPO Phase-1 runner
│   ├── run_full_fusion_ablation.py、run_modality_ablation.py、run_*_eval.py
│   └── ...                    # 消融、外部評估、盲區補訓、彙整
├── tests/                     # pytest 測試（agents、data、training、rendering、eval）
├── thesis-latex/              # LaTeX 原始碼 ＋ figures/ ＋ 已編譯 main.pdf
├── showcase/                  # 互動式論文敘事儀表板（Vite）
├── docs/                      # 研究文檔 — 請從 docs/README.md 的導覽開始
│   ├── analysis/              #   90+ 篇依日期排序的實驗分析備忘（研究歷程主線）
│   ├── decisions/             #   技術決策記錄 · handoff/（口試簡報、server prompt，見其 README 索引）
│   └── ...                    #   開發日誌、文獻筆記、審查記錄、測試報告
├── scripts/                   # vLLM 啟動、SFT 資料生成、展示後端 API（見 README）
├── outputs/                   # 實驗產出 — outputs/README.md 有「實驗 ↔ 論文章節」對照表
├── data/                      # SFT 資料集與基準資料（見 data/README.md）
└── checkpoints/ logs/         # 訓練後適配器與訓練日誌（僅本機，git-ignored）
```

> **各主要資料夾都有自己的中英雙語 README 導覽**（docs/、experiments/、outputs/、data/、scripts/），
> 從任何入口點進來都不會迷路。想了解研究歷程請從 [docs/README.zh-TW.md](docs/README.zh-TW.md) 開始；
> 想從論文結果回溯到實驗產出，請看 [outputs/README.zh-TW.md](outputs/README.zh-TW.md)。

---

## 安裝

### 環境需求
- Python 3.10+
- 訓練：CUDA 12.x GPU（7B 分類頭 ＋ 3B Red rollout 可於單張 24 GB+ GPU 上運行）
- 僅訓練分類頭：因視覺編碼器凍結、特徵可快取，CPU 也很快

### 安裝步驟
```bash
git clone https://github.com/timwei0801/adversarial-viz-evolution.git
cd adversarial-viz-evolution

conda create -n adviz python=3.10
conda activate adviz

pip install -r requirements.txt
pip install -e .

# 進行 VL-7B/3B 微調與 vLLM rollout 時（選用）：
#   pip install unsloth trl vllm
```

### API 金鑰（選用 — 僅用於 LLM 對照基線）
於專案根目錄建立 `.env`（參考 `.env.example`）：
```bash
ANTHROPIC_API_KEY=your_anthropic_key   # Claude Opus/Sonnet 對照基線
OPENAI_API_KEY=your_openai_key         # 選用
```

---

## 快速開始

### 1. 訓練 Blue 分類頭（核心突破）
視覺編碼器凍結，故特徵只需抽取一次並快取——之後每個 epoch 僅需數秒。

```bash
# (a) 為各切分快取凍結 VL-7B 視覺特徵
python experiments/v25cls_extract_features.py --split train --out data/v25cls_features_train.pt
python experiments/v25cls_extract_features.py --split val   --out data/v25cls_features_val.pt

# (b) 訓練 28 維 Sigmoid 分類頭（約 370 萬參數）
python experiments/v25cls_train_head.py \
    --train-features data/v25cls_features_train.pt \
    --val-features   data/v25cls_features_val.pt \
    --output-dir outputs/exp25cls/head_v1 \
    --epochs 15 --batch-size 64 --lr 1e-3

# (c) 選用：以輕量 LoRA 解凍視覺編碼器（0.704 → 0.722 平衡準確率）
python experiments/v25cls_train_vlora.py --output-dir outputs/exp25cls/vlora_v1
```

### 2. 執行 Phase-1 Dual-GRPO 對抗訓練
```bash
# 預先啟動 Red VL-3B vLLM rollout 伺服器（依正典組態）
bash scripts/start_vllm_exp31.sh    # 於 :8001 提供 Qwen2.5-VL-3B

# 啟動 Dual-GRPO（Red Combo 攻擊方 ⇄ Blue 分類頭偵測方）
python experiments/exp7_vl7b_adversarial.py \
    --config experiments/configs/exp31_exp2stab_warmstart_3seed_seed42.yaml
```

### 3. 重現主要評估
```bash
# 介面 ＋ 融合消融（生成式 vs 分類頭 vs 分類頭+linter → 圖 2 / 表）
python experiments/run_full_fusion_ablation.py

# 模態消融（VISUAL / CONFIG_AWARE / COMPREHENSIVE → 圖 3，假設 c）
python experiments/run_modality_ablation.py

# 分布外外部評估（ChartQA ＋ HTP → 分布外天花板）
python experiments/run_v18_external_eval.py
```

> 訓練伺服器的 conda 環境路徑為固定值；確切的伺服器指令與 GPU 配置見 [CLAUDE.md](CLAUDE.md) 與
> [docs/SETUP_GPU_SERVER.md](docs/SETUP_GPU_SERVER.md)。

---

## 資料集

| 資料集 | 角色 | 說明 |
|--------|------|------|
| **Misviz-synth** | 主要 train / val / test | 依 Misviz 分類體系程式化合成、由 Matplotlib 渲染。切分 5,522 / 1,858 / 2,343（測試集：誤導 1,493 / 正常 850）。 |
| **Misleading ChartQA** | 分布外外部基準 | 真實誤導圖表問答基準。 |
| **HTP（Human-Twitter-Posted）** | 分布外假陽性測試 | 500 張真實、*正常*圖表。 |
| **Misviz（真實子集）** | 分布外外部基準 | 真實世界出版圖表；跨渲染器。 |

---

## 模型與基礎設施

- **基礎模型** — Red Agent：`Qwen2.5-VL-3B-Instruct`（rollout 成本較低）；Blue Agent：建構於凍結
  `Qwen2.5-VL-7B-Instruct` 視覺編碼器之上的分類頭。兩者為獨立模型、各自的 LoRA 適配器。
- **微調** — Unsloth ＋ TRL（`finetune_vision_layers=True` 支援視覺編碼器 LoRA）。
- **Rollout／服務** — Red GRPO 取樣採 HuggingFace `generate`；Blue 分類頭透過獨立的 **Head Inference
  Server**（HTTP）提供，使同一基礎模型可在 Red 與 Blue 角色間於同一 GPU 切換。
- **渲染** — Matplotlib 作為可驗證環境（Plotly／Altair 用於渲染器位移研究）。

---

## 測試

```bash
pytest                                  # 全部測試
pytest tests/agents/ -v                 # 特定模組
pytest --cov=src --cov-report=term-missing
```

---

## 引用

```bibtex
@mastersthesis{wei2026adversarialviz,
  title  = {Adversarial Self-Evolving Visualization System:
            Training Visualization Agents through Red-Blue Competition},
  author = {Wei, Chi-Hung},
  year   = {2026},
  school = {Department of Statistics and Data Science, Tamkang University},
  type   = {Master's thesis},
  note   = {Advisor: Chiun-How Kao}
}
```

本研究建立於 Misviz [Tonglet et al., 2025]、Misleading ChartQA [Chen et al., 2025]、GRPO
[Shao et al., 2024]、SPIRAL RAE [Liu et al., 2025]、LoRA [Hu et al., 2022] 及 Qwen2.5-VL 模型家族之上。
完整參考文獻見 [thesis-latex/chapters/99-references.tex](thesis-latex/chapters/99-references.tex)。

---

## 授權

採用 MIT 授權 — 詳見 [LICENSE](LICENSE)。

## 誌謝

- 指導教授：**高君豪 博士（Chiun-How Kao, Ph.D.）**，淡江大學
- 使用 PyTorch、Unsloth、TRL、vLLM、Matplotlib、Plotly 與 Qwen2.5-VL 模型家族建構。

---

**狀態：** Phase-1 穩定核心完成 · 論文定稿（100 頁）· Phase-2 以分離實驗軌道驗證。**最後更新：** 2026-06-21。
