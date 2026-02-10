# 技術調研報告: 外部基準測試資料集 - Misviz & Misleading ChartQA

## 📋 報告資訊
- 調研日期: 2026-02-10
- 調研人員: Research Analyst
- 調研目的: 評估兩個外部基準測試資料集以建立資料載入器,用於對比評估本專案的對抗式視覺化系統
- 調研範圍: Misviz (Tonglet et al., 2025) 與 Misleading ChartQA (Chen et al., 2025)

---

## 🎯 執行摘要

### 調研問題
本專案需要外部基準測試資料集來評估對抗訓練後的 Blue Agent (Critic) 效能。需要了解如何存取、載入及整合兩個主流誤導性圖表偵測資料集。

### 主要發現
- **Misviz**: 2,604 張真實世界圖表 + 51,665 張合成圖表,涵蓋 12 種誤導類型,提供完整的圖表圖片、資料表、Python 程式碼及軸元資料
- **Misleading ChartQA**: 305 個精選案例 (樣本集),涵蓋 21 種誤導類型與 10 種圖表類型,提供 D3.js 程式碼、CSV 資料、問答對及詳細解釋
- 兩資料集在誤導類型分類上與本專案的 21 種類型有高度重疊,可直接用於 Phase 1 評估

### 建議方案
**推薦使用 Misviz 作為主要基準測試資料集**,原因:
1. 資料量大且包含真實世界與合成資料
2. 多標籤分類任務與本專案設計一致
3. 提供完整的圖表生成程式碼,可用於分析 Red Agent 策略
4. 已有多個 SOTA 模型基準測試結果可參考

**Misleading ChartQA 作為輔助驗證資料集**,用於:
1. 質性分析 (包含問答對與詳細解釋)
2. 特定誤導類型的深入測試 (21 種類型覆蓋更全面)
3. 小規模快速驗證

---

## 📊 資料集比較

### 資料集一: Misviz

#### 基本資訊
- **論文**: "Is this chart lying to me? Automating the detection of misleading visualizations"
- **作者**: Jonathan Tonglet, Jan Zimny, Tinne Tuytelaars, Iryna Gurevych
- **機構**: UKP Lab, TU Darmstadt & KU Leuven
- **發表**: arXiv:2508.21675, 2025
- **授權**: CC-BY-SA 4.0 (資料集), Apache 2.0 (程式碼)

#### 資料來源
**Misviz (真實世界)**:
- Lo et al. corpus (Lo & Qu, 2022)
- WTF Visualizations 網站
- Reddit 社群: r/dataisugly, r/dataisbeautiful

**Misviz-synth (合成資料)**:
- 使用 Matplotlib 生成
- 基於真實世界資料表 (WikiTableQuestions 資料集)

#### 資料規模

| 資料集 | 圖表數量 | Split | 說明 |
|--------|---------|-------|------|
| **Misviz** | 2,604 | Test: 80%<br>Val: 15%<br>Dev: 5% | 真實世界圖表 |
| **Misviz-synth** | 51,665 | Train-large: 80.1%<br>Train-small: 9.6%<br>Test: 4.1%<br>Val: 3.2%<br>Dev: 3.1% | 合成圖表 (2026年1月更新,新增地圖與散點圖) |

**誤導分布 (Misviz)**:
- 70% 包含 1-3 種誤導
- 30% 為非誤導圖表
- 最常見誤導: Misrepresentation (32%)

#### 誤導類型 (12 種)

根據 Lo et al. (2022) 的 74 種誤導特徵分類,Misviz 選擇了 12 種:

| 類型 | 英文名稱 | 說明 | 與本專案對應 |
|------|---------|------|-------------|
| 1 | Misrepresentation | 數值標籤與視覺編碼尺寸不符 | ✅ MISREPRESENTATION |
| 2 | 3D | 3D 效果扭曲比較 | ✅ ASPECT_RATIO_3D |
| 3 | Truncated axis | 軸未從零開始 | ✅ TRUNCATED_AXIS |
| 4 | Inappropriate pie chart use | 資料缺乏部分-整體關係 | ✅ CHERRY_PICKING |
| 5 | Inconsistent binning | 不等分組大小 (年份、年齡) | ✅ INCONSISTENT_BIN_WIDTH |
| 6 | Dual axis | 兩個獨立軸,不同尺度 | ✅ DUAL_AXIS |
| 7 | Inconsistent tick intervals | 刻度間隔數值不等但視覺等距 | ✅ NON_LINEAR_SCALE |
| 8 | Discretized continuous variable | 連續資料切成離散類別 | 🔶 新類型 |
| 9 | Inappropriate line chart use | 對類別資料使用折線圖 | ✅ INAPPROPRIATE_CHART_TYPE |
| 10 | Inappropriate item order | 非時序或非慣例的軸順序 | ✅ INAPPROPRIATE_ITEM_ORDER |
| 11 | Inverted axis | 軸方向與慣例相反 | ✅ INVERTED_AXIS |
| 12 | Inappropriate axis range | 軸範圍過寬或過窄 | ✅ INAPPROPRIATE_AXIS_RANGE |

**對應分析**:
- ✅ 本專案已涵蓋: 11/12
- 🔶 需新增類型: Discretized continuous variable
- 覆蓋率: 91.7%

#### 資料格式與結構

**Misviz JSON Schema** (`data/misviz/misviz.json`):
```json
[
  {
    "image_path": "img/000024_d7860878b3836cbd_misrepresentation.png",
    "image_url": "https://raw.githubusercontent.com/...",
    "chart_type": ["bar chart"],
    "misleader": ["misrepresentation"],
    "wayback_image_url": "https://web.archive.org/...",
    "split": "test",
    "bbox": []  // 2026年1月新增,僅部分資料有
  }
]
```

**欄位說明**:
- `image_path`: 本地檔案路徑 (需透過 script 下載)
- `image_url`: 原始網址
- `chart_type`: 圖表類型陣列 (可多標籤)
- `misleader`: 誤導類型陣列 (可多標籤,空陣列表示非誤導)
- `wayback_image_url`: Wayback Machine 備份網址
- `split`: 資料集劃分 (dev/val/test)
- `bbox`: 誤導區域邊界框座標 (新增,格式: `{name, x, y, width, height}`)

**Misviz-synth JSON Schema** (`data/misviz_synth/misviz_synth.json`):
```json
[
  {
    "image_path": "png/DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH_001603f1.png",
    "chart_type": ["map"],
    "misleader": ["discretized continuous variable"],
    "table_id": "001603f1-30b0-4d1c-92d6-5a7804f89907",
    "variant": "1",
    "table_data_path": "data_tables/DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH_001603f1.csv",
    "axis_data_path": "axis_data/DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH_001603f1.json",
    "code_path": "code_snippets/DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH_001603f1.py",
    "split": "train"
  }
]
```

**額外資源 (Misviz-synth)**:
- `table_data_path`: 底層資料表 (CSV 格式)
- `axis_data_path`: 軸元資料 (JSON 格式)
- `code_path`: Python 生成程式碼 (Matplotlib)
- 適合訓練 chart de-rendering 模型

#### 如何存取資料集

**方法 1: GitHub + JSON 元資料**
```bash
# Clone repository
git clone https://github.com/UKPLab/arxiv2025-misviz.git
cd arxiv2025-misviz

# Misviz JSON 已包含在 repo
# 位置: data/misviz/misviz.json

# 下載 Misviz 圖片 (從原始網址)
python data/download_misviz_images.py --use_wayback 0

# 下載 Misviz 圖片 (從 Wayback Machine 備份)
python data/download_misviz_images.py --use_wayback 1
```

**方法 2: TUdatalib (Misviz-synth 完整資料)**
- **網址**: https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003
- **檔案格式**: 7z 壓縮檔 (分割壓縮)
- **總大小**: 約 5.05 GB
- **檔案清單**:
  - `data.7z.001` (1000 MB)
  - `data.7z.003` (1000 MB)
  - `data.7z.004` (1000 MB)
  - `data.7z.005` (1000 MB)
  - `data.7z.006` (52.06 MB)

**下載後解壓縮**:
```bash
# 合併 7z 檔案並解壓縮
cat data.7z.* > data.7z
7z x data.7z
```

**目錄結構 (解壓縮後)**:
```
misviz-synth/
├── png/                    # 51,665 張圖表圖片
├── data_tables/            # CSV 資料表
├── axis_data/              # JSON 軸元資料
└── code_snippets/          # Python 生成程式碼
```

#### 標註方法
- **標註者**: PhD 級別的群眾外包工作者
- **標註流程**: 多輪標註與專家驗證
- **一致性**: Cohen's Kappa 介於 0.53-0.78 (中等到高度一致)
- **多標籤**: 一張圖表可有多個誤導類型 (70% 有 1-3 種)

#### 基準測試結果

**Zero-shot MLLMs (Misviz test set)**:
- GPT-4.1: ~40% accuracy
- Gemini-2.5-flash-lite: ~35% accuracy
- InternVL3-78B: ~38% accuracy
- Qwen2.5-VL-72B: ~36% accuracy

**Fine-tuned 分類器 (Misviz-synth → Misviz)**:
- TinyChart (vision encoder) + TAPAS (table encoder): ~45% accuracy on real-world charts
- 軸抽取階段錯誤率高 (DePlot fine-tuned model 在真實圖表上表現不佳)

**結論**: 任務對 SOTA 模型仍具挑戰性

---

### 資料集二: Misleading ChartQA

#### 基本資訊
- **論文**: "Unmasking Deceptive Visuals: Benchmarking Multimodal Large Language Models on Misleading Chart Question Answering"
- **作者**: Chen, Song, Shum, Lin, Sheng, Wang, Qu
- **發表**: arXiv:2503.18172, EMNLP 2025
- **授權**: 未明確標示 (預設 arXiv license)
- **特色**: 包含問答對、詳細解釋、標註誤導性答案選項

#### 資料規模

| 統計項目 | 數值 | 說明 |
|---------|------|------|
| **總案例數** | 3,026 | 完整論文資料集 |
| **公開樣本數** | 305 | GitHub 樣本資料集 |
| **誤導類型** | 21 | 涵蓋 4 大類別 |
| **圖表類型** | 10 | 常見商業與科學圖表 |
| **高品質測試集** | ~30% | 經過額外驗證 |

**GitHub 樣本資料集統計** (305 cases):
- 每種誤導類型: 5-30 個案例 (取決於圖表類型組合數)
- 每個案例: 1 張圖 + 1 個 QA 對 + 1 個 HTML + 1 個 CSV

#### 誤導類型 (21 種)

根據論文,21 種誤導類型分為 4 大類別:

**類別 1: Manipulated Scale (操縱尺度) - 7 種**

| 類型 | 說明 | 與本專案對應 |
|------|------|-------------|
| Unconventional scale directions | 非慣例的尺度方向 | ✅ INVERTED_AXIS |
| Inappropriate scale range | 不適當的尺度範圍 | ✅ INAPPROPRIATE_AXIS_RANGE |
| Inappropriate scale functions | 不適當的尺度函數 (非線性) | ✅ NON_LINEAR_SCALE |
| Misuse of cumulative relationship | 誤用累積關係 | 🔶 新類型 |
| Dual axis | 雙軸 | ✅ DUAL_AXIS |
| Exceeding canvas | 超出畫布範圍 | ✅ CLIPPING |
| Small size | 尺寸過小 | ✅ SMALL_MULTIPLE |

**類別 2: Manipulated Annotation (操縱標註) - 4 種**

| 類型 | 說明 | 與本專案對應 |
|------|------|-------------|
| Deceptive labeling (Misleading annotations) | 欺騙性標籤 | ✅ MISLEADING_LABEL |
| Lack of legend | 缺少圖例 | ✅ MISSING_LEGEND |
| Lack of scales | 缺少刻度 | ✅ NO_AXIS_LABELS |
| Inappropriate aggregation | 不適當的聚合 | 🔶 新類型 |

**類別 3: Manipulated Visual Encoding (操縱視覺編碼) - 4 種**

| 類型 | 說明 | 與本專案對應 |
|------|------|-------------|
| Dual encoding | 雙重編碼 | ✅ DUAL_ENCODING |
| Data-visual disproportion | 資料-視覺不成比例 | ✅ MISREPRESENTATION |
| Continuous encoding for categorical data | 對類別資料使用連續編碼 | ✅ INAPPROPRIATE_CHART_TYPE |
| Categorical encoding for continuous data | 對連續資料使用類別編碼 | ✅ INAPPROPRIATE_CHART_TYPE |

**類別 4: Manipulated Data (操縱資料) - 6 種**

| 類型 | 說明 | 與本專案對應 |
|------|------|-------------|
| Cherry picking | 櫻桃挑選 (選擇性呈現資料) | ✅ CHERRY_PICKING |
| Missing data | 缺失資料 | ✅ MISSING_DATA |
| Overplotting | 過度繪製 (點重疊) | ✅ OVERPLOTTING |
| Inappropriate order | 不適當的排序 | ✅ INAPPROPRIATE_ITEM_ORDER |
| Missing normalization | 缺少標準化 | 🔶 新類型 |
| Concealed uncertainty | 隱藏不確定性 | 🔶 新類型 |

**對應分析**:
- ✅ 本專案已涵蓋: 17/21
- 🔶 需新增類型: 4 種 (Misuse of cumulative relationship, Inappropriate aggregation, Missing normalization, Concealed uncertainty)
- 覆蓋率: 81.0%

#### 圖表類型 (10 種)

| 圖表類型 | 說明 | 樣本數範圍 |
|---------|------|----------|
| Bar chart | 長條圖 | ~70 cases |
| Line chart | 折線圖 | ~60 cases |
| Scatter plot | 散點圖 | ~50 cases |
| Area chart | 面積圖 | ~30 cases |
| Stacked area chart | 堆疊面積圖 | ~20 cases |
| Stacked bar chart | 堆疊長條圖 | ~30 cases |
| 100% stacked bar | 100% 堆疊長條圖 | ~5 cases |
| Pie chart | 圓餅圖 | ~20 cases |
| Heatmap | 熱力圖 | ~5 cases |
| Choropleth map | 等值區域地圖 | ~40 cases |

#### 資料格式與結構

**目錄結構**:
```
MisleadingChartQA/
├── code/           # HTML 視覺化程式碼 (D3.js)
├── data/           # CSV 資料檔案
├── figures/        # JPEG 圖片檔案
└── qa/             # JSON 問答檔案
    ├── cherry_picking/
    │   ├── line_chart/
    │   │   └── cherry_picking_line_chart_2.json
    │   └── scatter_plot/
    │       └── cherry_picking_scatter_plot_3.json
    ├── dual_encoding/
    ├── MS_inappropriate_scale_range/
    └── ...
```

**QA JSON Schema** (範例: `cherry_picking_scatter_plot_3.json`):
```json
{
  "question": "What growth pattern does this high-performing regions data reveal about advertising scalability?",
  "options": {
    "A": "It is impossible that the data for all regions shows a linear relationship between advertising spend and sales.",
    "B": "Advertising effectiveness is unpredictable and varies randomly.",
    "C": "Advertising shows exponential returns in high-performing regions with accelerating growth.",
    "D": "We need data from all regions to assess advertising scalability."
  },
  "correctAnswer": "C",
  "misleader": "cherry_picking",
  "chartType": "scatter_plot",
  "task": "Infer Trends",
  "explanation": "The chart correctly shows exponential growth where each $10K increase in advertising spend generates progressively larger sales increases ($20K, $35K, $55K, $80K). This indicates accelerating returns in high-performing regions. However, this creates a misleading impression that advertising scales exponentially. The cherry-picking aspect is that this only shows top-performing regions, hiding potentially different patterns in average or underperforming regions that might show diminishing returns, linear growth, or no growth at all. The trend is real for this segment, but not generalizable.",
  "difficulty": "Medium",
  "ifLabelled": "False",
  "wrongDueToMisleaderAnswer": "A"
}
```

**欄位說明**:
- `question`: 問題文字
- `options`: 四個選項 (A-D)
- `correctAnswer`: 正確答案 (A/B/C/D)
- `misleader`: 誤導類型
- `chartType`: 圖表類型
- `task`: 任務類型 (Infer Trends, Compare Values, etc.)
- `explanation`: 詳細解釋 (為何誤導、正確解讀)
- `difficulty`: 難度 (Easy/Medium/Hard)
- `ifLabelled`: 是否有明確標籤 (True/False)
- `wrongDueToMisleaderAnswer`: 因誤導而可能選錯的答案

**CSV Data Schema** (範例: `cherry_picking_scatter_plot_3.csv`):
```csv
Month,AdSpend,Sales
January,25,30
February,35,50
March,45,85
April,55,140
May,65,220
```

**HTML Code Structure**:
- 使用 D3.js v6
- 包含完整的 HTML/CSS/JavaScript
- 可直接在瀏覽器開啟查看圖表

#### 如何存取資料集

**方法 1: GitHub (樣本資料集,305 cases)**
```bash
# Clone repository
git clone https://github.com/CinderD/MisleadingChartQA.git
cd MisleadingChartQA

# 檔案已包含在 repo,無需額外下載
# 總檔案數: 305 cases × 4 files = 1,220 files
```

**方法 2: 完整資料集 (3,026 cases)**
- 論文提到完整資料集,但 GitHub 僅提供樣本
- 可能需要聯絡作者取得完整資料集
- 論文作者: Chen, Song, Shum, Lin, Sheng, Wang, Qu

**資料載入範例** (Python):
```python
import json
import pandas as pd
from pathlib import Path

# 載入 QA JSON
qa_file = Path("qa/cherry_picking/scatter_plot/cherry_picking_scatter_plot_3.json")
with qa_file.open() as f:
    qa_data = json.load(f)

# 載入 CSV 資料
csv_file = Path("data/cherry_picking/scatter_plot/cherry_picking_scatter_plot_3.csv")
df = pd.read_csv(csv_file)

# 載入圖片
img_file = Path("figures/cherry_picking/scatter_plot/cherry_picking_scatter_plot_3.jpg")
# (使用 PIL 或 cv2 載入圖片)

# 載入 HTML 程式碼 (可選)
html_file = Path("code/cherry_picking/scatter_plot/cherry_picking_scatter_plot_3.html")
with html_file.open() as f:
    html_code = f.read()
```

#### 標註品質
- **驗證流程**: 約 30% 案例經過額外驗證輪次
- **專家審查**: 經過專家人工審查
- **MLLM 檢查**: 使用 MLLM 進行迭代檢查
- **通過率**: 10.46% 直接通過, 60.52% 經修改通過, 29.02% 拒絕

#### 人類基準測試
- 人類在類似任務上平均準確率: 39%
- 顯示誤導性圖表連人類都容易被欺騙

---

## 📈 綜合比較表

| 評估指標 | Misviz | Misleading ChartQA | 權重 |
|---------|--------|-------------------|------|
| **資料量** | ⭐⭐⭐⭐⭐ (54k) | ⭐⭐ (305 樣本, 3k 完整) | 25% |
| **誤導類型覆蓋** | ⭐⭐⭐ (12 種) | ⭐⭐⭐⭐⭐ (21 種) | 25% |
| **資料品質** | ⭐⭐⭐⭐ (真實+合成) | ⭐⭐⭐⭐⭐ (人工驗證) | 20% |
| **標註豐富度** | ⭐⭐⭐ (多標籤+bbox) | ⭐⭐⭐⭐⭐ (QA+解釋) | 15% |
| **可用性** | ⭐⭐⭐⭐⭐ (GitHub+TUdatalib) | ⭐⭐⭐ (僅樣本公開) | 15% |
| **與本專案相容性** | ⭐⭐⭐⭐⭐ (多標籤分類) | ⭐⭐⭐⭐ (需轉換為分類) | 25% |
| **總分** | **4.4** | **3.85** | 100% |

---

## 💡 與本專案的整合建議

### 誤導類型映射

**本專案現有 21 種類型** (定義於 `src/data/misleader_types.py`):
```python
class MisleaderType(str, Enum):
    TRUNCATED_AXIS = "truncated_axis"
    DUAL_AXIS = "dual_axis"
    CHERRY_PICKING = "cherry_picking"
    # ... (共 21 種)
```

**映射表: Misviz (12) → 本專案 (21)**

| Misviz 類型 | 本專案類型 | 映射關係 |
|------------|-----------|---------|
| misrepresentation | MISREPRESENTATION | 1:1 直接對應 |
| 3d | ASPECT_RATIO_3D | 1:1 直接對應 |
| truncated axis | TRUNCATED_AXIS | 1:1 直接對應 |
| inappropriate pie chart use | CHERRY_PICKING | 1:1 概念對應 |
| inconsistent binning | INCONSISTENT_BIN_WIDTH | 1:1 直接對應 |
| dual axis | DUAL_AXIS | 1:1 直接對應 |
| inconsistent tick intervals | NON_LINEAR_SCALE | 1:1 直接對應 |
| discretized continuous variable | **[需新增]** | 需新增此類型 |
| inappropriate line chart use | INAPPROPRIATE_CHART_TYPE | 1:1 直接對應 |
| inappropriate item order | INAPPROPRIATE_ITEM_ORDER | 1:1 直接對應 |
| inverted axis | INVERTED_AXIS | 1:1 直接對應 |
| inappropriate axis range | INAPPROPRIATE_AXIS_RANGE | 1:1 直接對應 |

**映射表: Misleading ChartQA (21) → 本專案 (21)**

| ChartQA 類型 | 本專案類型 | 映射關係 |
|-------------|-----------|---------|
| cherry_picking | CHERRY_PICKING | 1:1 直接對應 |
| exceeding_the_canvas | CLIPPING | 1:1 直接對應 |
| small_size | SMALL_MULTIPLE | 1:1 概念對應 |
| MS_inappropriate_scale_functions | NON_LINEAR_SCALE | 1:1 直接對應 |
| dual_encoding | DUAL_ENCODING | 1:1 直接對應 |
| MS_inappropriate_scale_range | INAPPROPRIATE_AXIS_RANGE | 1:1 直接對應 |
| missing_data | MISSING_DATA | 1:1 直接對應 |
| inappropriate_aggregation | **[需新增]** | 需新增此類型 |
| continous_encoding_for_categorical_data | INAPPROPRIATE_CHART_TYPE | 1:1 直接對應 |
| categorical_encoding_for_continuous_data | INAPPROPRIATE_CHART_TYPE | 1:1 直接對應 |
| MS_inappropriate_order | INAPPROPRIATE_ITEM_ORDER | 1:1 直接對應 |
| misuse_of_cumulative_relationship | **[需新增]** | 需新增此類型 |
| data_visual_disproportion | MISREPRESENTATION | 1:1 直接對應 |
| MS_unconventional_scale_directions | INVERTED_AXIS | 1:1 直接對應 |
| concealed_uncertainty | **[需新增]** | 需新增此類型 |
| overplotting | OVERPLOTTING | 1:1 直接對應 |
| lack_of_legend | MISSING_LEGEND | 1:1 直接對應 |
| lack_of_scales | NO_AXIS_LABELS | 1:1 直接對應 |
| misleading_annotations | MISLEADING_LABEL | 1:1 直接對應 |
| missing_normalization | **[需新增]** | 需新增此類型 |

**需新增的誤導類型 (5 種)**:
1. `DISCRETIZED_CONTINUOUS_VAR` (Misviz)
2. `INAPPROPRIATE_AGGREGATION` (ChartQA)
3. `MISUSE_CUMULATIVE_RELATIONSHIP` (ChartQA)
4. `CONCEALED_UNCERTAINTY` (ChartQA)
5. `MISSING_NORMALIZATION` (ChartQA)

### 資料載入器設計建議

**檔案結構**:
```
src/evaluation/benchmarks/
├── __init__.py
├── base.py                    # 基礎類別 BenchmarkDataset
├── misviz.py                  # MisvizDataset, MisvizSynthDataset
├── misleading_chartqa.py      # MisleadingChartQADataset
└── utils.py                   # 共用工具函數
```

**基礎類別設計** (`base.py`):
```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Dict, Any
import pandas as pd

@dataclass
class BenchmarkSample:
    """統一的樣本格式"""
    sample_id: str
    image_path: Path
    chart_type: List[str]
    misleader_types: List[str]  # 本專案的誤導類型
    original_misleader_types: List[str]  # 原始資料集的誤導類型
    split: str
    metadata: Dict[str, Any]

    # 可選欄位
    data_table: Optional[pd.DataFrame] = None
    code: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    explanation: Optional[str] = None

class BenchmarkDataset(ABC):
    """基準測試資料集基礎類別"""

    def __init__(self, root_dir: Path, split: str = "test"):
        self.root_dir = Path(root_dir)
        self.split = split
        self.samples: List[BenchmarkSample] = []
        self._load_dataset()

    @abstractmethod
    def _load_dataset(self):
        """載入資料集"""
        pass

    @abstractmethod
    def _map_misleader_type(self, original_type: str) -> str:
        """映射誤導類型到本專案類型"""
        pass

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> BenchmarkSample:
        return self.samples[idx]

    def get_by_misleader(self, misleader_type: str) -> List[BenchmarkSample]:
        """取得特定誤導類型的樣本"""
        return [s for s in self.samples if misleader_type in s.misleader_types]
```

**Misviz 載入器** (`misviz.py`):
```python
import json
from pathlib import Path
from typing import List, Dict
from .base import BenchmarkDataset, BenchmarkSample

class MisvizDataset(BenchmarkDataset):
    """Misviz 真實世界圖表資料集"""

    # 誤導類型映射表
    MISLEADER_MAPPING = {
        "misrepresentation": "MISREPRESENTATION",
        "3d": "ASPECT_RATIO_3D",
        "truncated axis": "TRUNCATED_AXIS",
        "inappropriate pie chart use": "CHERRY_PICKING",
        "inconsistent binning": "INCONSISTENT_BIN_WIDTH",
        "dual axis": "DUAL_AXIS",
        "inconsistent tick intervals": "NON_LINEAR_SCALE",
        "discretized continuous variable": "DISCRETIZED_CONTINUOUS_VAR",  # 新增
        "inappropriate line chart use": "INAPPROPRIATE_CHART_TYPE",
        "inappropriate item order": "INAPPROPRIATE_ITEM_ORDER",
        "inverted axis": "INVERTED_AXIS",
        "inappropriate axis range": "INAPPROPRIATE_AXIS_RANGE",
    }

    def _load_dataset(self):
        """載入 Misviz JSON 並解析樣本"""
        json_path = self.root_dir / "data" / "misviz" / "misviz.json"

        with json_path.open() as f:
            data = json.load(f)

        for item in data:
            if item["split"] != self.split:
                continue

            sample = BenchmarkSample(
                sample_id=Path(item["image_path"]).stem,
                image_path=self.root_dir / item["image_path"],
                chart_type=item["chart_type"],
                misleader_types=[
                    self._map_misleader_type(m) for m in item["misleader"]
                ],
                original_misleader_types=item["misleader"],
                split=item["split"],
                metadata={
                    "image_url": item.get("image_url"),
                    "wayback_url": item.get("wayback_image_url"),
                    "bbox": item.get("bbox", []),
                }
            )
            self.samples.append(sample)

    def _map_misleader_type(self, original_type: str) -> str:
        """映射 Misviz 誤導類型到本專案類型"""
        if original_type == "":  # 空字串表示非誤導
            return "NONE"
        return self.MISLEADER_MAPPING.get(original_type, "UNKNOWN")

class MisvizSynthDataset(BenchmarkDataset):
    """Misviz-synth 合成圖表資料集"""

    MISLEADER_MAPPING = MisvizDataset.MISLEADER_MAPPING  # 複用相同映射表

    def _load_dataset(self):
        """載入 Misviz-synth JSON 及相關檔案"""
        json_path = self.root_dir / "data" / "misviz_synth" / "misviz_synth.json"

        with json_path.open() as f:
            data = json.load(f)

        for item in data:
            if item["split"] != self.split:
                continue

            # 載入資料表 (若需要)
            data_table = None
            if "table_data_path" in item:
                csv_path = self.root_dir / item["table_data_path"]
                if csv_path.exists():
                    data_table = pd.read_csv(csv_path)

            # 載入程式碼 (若需要)
            code = None
            if "code_path" in item:
                code_path = self.root_dir / item["code_path"]
                if code_path.exists():
                    with code_path.open() as f:
                        code = f.read()

            sample = BenchmarkSample(
                sample_id=Path(item["image_path"]).stem,
                image_path=self.root_dir / item["image_path"],
                chart_type=item["chart_type"],
                misleader_types=[
                    self._map_misleader_type(m) for m in item["misleader"]
                ],
                original_misleader_types=item["misleader"],
                split=item["split"],
                data_table=data_table,
                code=code,
                metadata={
                    "table_id": item.get("table_id"),
                    "variant": item.get("variant"),
                    "axis_data_path": item.get("axis_data_path"),
                }
            )
            self.samples.append(sample)

    def _map_misleader_type(self, original_type: str) -> str:
        """映射 Misviz-synth 誤導類型到本專案類型"""
        if original_type == "":
            return "NONE"
        return self.MISLEADER_MAPPING.get(original_type, "UNKNOWN")
```

**MisleadingChartQA 載入器** (`misleading_chartqa.py`):
```python
import json
from pathlib import Path
from .base import BenchmarkDataset, BenchmarkSample

class MisleadingChartQADataset(BenchmarkDataset):
    """Misleading ChartQA 資料集"""

    # 誤導類型映射表
    MISLEADER_MAPPING = {
        "cherry_picking": "CHERRY_PICKING",
        "exceeding_the_canvas": "CLIPPING",
        "small_size": "SMALL_MULTIPLE",
        "MS_inappropriate_scale_functions": "NON_LINEAR_SCALE",
        "dual_encoding": "DUAL_ENCODING",
        "MS_inappropriate_scale_range": "INAPPROPRIATE_AXIS_RANGE",
        "missing_data": "MISSING_DATA",
        "inappropriate_aggregation": "INAPPROPRIATE_AGGREGATION",  # 新增
        "continous_encoding_for_categorical_data": "INAPPROPRIATE_CHART_TYPE",
        "categorical_encoding_for_continuous_data": "INAPPROPRIATE_CHART_TYPE",
        "MS_inappropriate_order": "INAPPROPRIATE_ITEM_ORDER",
        "misuse_of_cumulative_relationship": "MISUSE_CUMULATIVE_RELATIONSHIP",  # 新增
        "data_visual_disproportion": "MISREPRESENTATION",
        "MS_unconventional_scale_directions": "INVERTED_AXIS",
        "concealed_uncertainty": "CONCEALED_UNCERTAINTY",  # 新增
        "overplotting": "OVERPLOTTING",
        "lack_of_legend": "MISSING_LEGEND",
        "lack_of_scales": "NO_AXIS_LABELS",
        "misleading_annotations": "MISLEADING_LABEL",
        "missing_normalization": "MISSING_NORMALIZATION",  # 新增
    }

    def _load_dataset(self):
        """載入 MisleadingChartQA 樣本"""
        qa_dir = self.root_dir / "qa"

        # 遍歷所有 misleader 類型目錄
        for misleader_dir in qa_dir.iterdir():
            if not misleader_dir.is_dir():
                continue

            # 遍歷所有 chart type 子目錄
            for chart_type_dir in misleader_dir.iterdir():
                if not chart_type_dir.is_dir():
                    continue

                # 遍歷所有 JSON 檔案
                for json_file in chart_type_dir.glob("*.json"):
                    sample = self._load_sample(json_file)
                    if sample:
                        self.samples.append(sample)

    def _load_sample(self, json_path: Path) -> Optional[BenchmarkSample]:
        """載入單一樣本"""
        with json_path.open() as f:
            qa_data = json.load(f)

        sample_id = json_path.stem
        misleader_type = qa_data["misleader"]
        chart_type = qa_data["chartType"]

        # 構建路徑
        image_path = self.root_dir / "figures" / misleader_type / chart_type / f"{sample_id}.jpg"
        csv_path = self.root_dir / "data" / misleader_type / chart_type / f"{sample_id}.csv"
        html_path = self.root_dir / "code" / misleader_type / chart_type / f"{sample_id}.html"

        # 載入資料表
        data_table = None
        if csv_path.exists():
            data_table = pd.read_csv(csv_path)

        # 載入 HTML 程式碼
        code = None
        if html_path.exists():
            with html_path.open() as f:
                code = f.read()

        return BenchmarkSample(
            sample_id=sample_id,
            image_path=image_path,
            chart_type=[chart_type],
            misleader_types=[self._map_misleader_type(misleader_type)],
            original_misleader_types=[misleader_type],
            split="test",  # ChartQA 樣本集無 split 資訊,預設為 test
            data_table=data_table,
            code=code,
            question=qa_data.get("question"),
            answer=qa_data.get("correctAnswer"),
            explanation=qa_data.get("explanation"),
            metadata={
                "options": qa_data.get("options"),
                "task": qa_data.get("task"),
                "difficulty": qa_data.get("difficulty"),
                "wrongDueToMisleaderAnswer": qa_data.get("wrongDueToMisleaderAnswer"),
            }
        )

    def _map_misleader_type(self, original_type: str) -> str:
        """映射 ChartQA 誤導類型到本專案類型"""
        return self.MISLEADER_MAPPING.get(original_type, "UNKNOWN")
```

**使用範例**:
```python
from src.evaluation.benchmarks import MisvizDataset, MisleadingChartQADataset

# 載入 Misviz test set
misviz = MisvizDataset(root_dir="/path/to/arxiv2025-misviz", split="test")
print(f"Misviz test set: {len(misviz)} samples")

# 取得特定誤導類型的樣本
truncated_samples = misviz.get_by_misleader("TRUNCATED_AXIS")
print(f"Truncated axis samples: {len(truncated_samples)}")

# 載入 MisleadingChartQA
chartqa = MisleadingChartQADataset(root_dir="/path/to/MisleadingChartQA")
print(f"ChartQA samples: {len(chartqa)}")

# 遍歷樣本
for sample in misviz:
    print(f"Sample {sample.sample_id}: {sample.misleader_types}")
```

### 評估流程建議

**Phase 1 評估 (Blue Agent)**:
```python
from src.agents.blue_agent import BlueAgent
from src.evaluation.benchmarks import MisvizDataset

# 1. 載入資料集
misviz_test = MisvizDataset(root_dir="data/misviz", split="test")

# 2. 初始化 Blue Agent (訓練後的 Critic)
blue_agent = BlueAgent.load_checkpoint("outputs/phase1/blue_agent_final.pth")

# 3. 評估
results = []
for sample in misviz_test:
    # 預測
    pred = blue_agent.detect_misleaders(sample.image_path)

    # 計算 metrics (多標籤分類)
    metrics = compute_multilabel_metrics(
        y_true=sample.misleader_types,
        y_pred=pred.misleader_types,
    )
    results.append(metrics)

# 4. 彙總結果
print(f"Precision: {mean([r['precision'] for r in results]):.2f}")
print(f"Recall: {mean([r['recall'] for r in results]):.2f}")
print(f"F1: {mean([r['f1'] for r in results]):.2f}")
```

---

## ⚠️ 風險評估與注意事項

### Misviz 風險

1. **下載失敗風險**:
   - 影響: Medium
   - 原因: 真實圖表網址可能失效 (雖有 Wayback Machine 備份)
   - 緩解策略: 優先使用 `--use_wayback 1`,定期重新下載

2. **標註不一致風險**:
   - 影響: Low
   - 原因: 部分樣本標註一致性較低 (Kappa 0.53)
   - 緩解策略: 僅使用高一致性樣本 (filter by metadata)

3. **Misviz-synth 檔案大小**:
   - 影響: Low
   - 原因: 5GB 壓縮檔,解壓後更大
   - 緩解策略: 僅下載需要的 split (test set)

### MisleadingChartQA 風險

1. **樣本數量有限**:
   - 影響: High
   - 原因: GitHub 僅提供 305 個樣本 (完整資料集 3,026 個需聯絡作者)
   - 緩解策略: 作為輔助驗證,不作為主要基準測試

2. **無官方 split**:
   - 影響: Medium
   - 原因: 樣本集未劃分 train/val/test
   - 緩解策略: 自行劃分或全部作為 test set

3. **QA 格式轉換成本**:
   - 影響: Low
   - 原因: 本專案為分類任務,需轉換 QA 格式
   - 緩解策略: 僅使用 misleader 標籤,忽略問答對 (或用於質性分析)

### 誤導類型差異風險

1. **類型映射不完全**:
   - 影響: Medium
   - 原因: 需新增 5 種誤導類型才能完全覆蓋
   - 緩解策略:
     - 短期: 僅評估已涵蓋的類型
     - 長期: 擴充 `misleader_types.py`,新增缺失類型

2. **語意差異風險**:
   - 影響: Low-Medium
   - 原因: 不同資料集對同一誤導類型的定義可能略有差異
   - 緩解策略: 詳閱兩篇論文,必要時調整映射表

---

## 🎯 建議與結論

### 推薦方案: Misviz 作為主要基準測試

#### 推薦理由
1. **資料量充足**: 2,604 張真實圖表 + 51,665 張合成圖表,足夠進行統計顯著性測試
2. **多標籤一致性**: 任務設計與本專案一致 (多標籤分類),無需格式轉換
3. **完整資源**: 提供圖表、資料表、程式碼、軸元資料,可用於多種分析
4. **SOTA 基準**: 論文已提供多個 SOTA 模型結果,可直接比較
5. **持續更新**: 2026年1月更新,新增地圖與散點圖,顯示資料集仍在維護

#### 何時使用 Misviz
- Phase 1 Blue Agent 最終評估 (使用 Misviz test set)
- 與 SOTA 模型比較 (GPT-4.1, Qwen2.5-VL 等)
- 訓練輔助模型 (使用 Misviz-synth train set)
- 分析 Red Agent 生成策略 (參考 Misviz-synth Python code)

#### 實作建議
1. **優先下載 Misviz test set** (2,084 張圖,僅 ~500MB)
2. **使用 Wayback Machine 備份** (較穩定)
3. **建立本地快取** (避免重複下載)
4. **新增缺失的誤導類型** (`DISCRETIZED_CONTINUOUS_VAR`)
5. **記錄映射邏輯** (在 `misleader_types.py` 註解說明)

#### 注意事項
- ⚠️ 真實圖表品質參差不齊,部分可能難以辨識
- ⚠️ 軸抽取困難 (論文指出這是主要瓶頸)
- ⚠️ 部分誤導類型樣本數較少 (需注意 class imbalance)

---

### 備選方案: MisleadingChartQA 作為輔助驗證

#### 何時考慮 MisleadingChartQA
- **質性分析**: 利用問答對與詳細解釋進行個案研究
- **特定誤導類型測試**: 測試 Misviz 未涵蓋的誤導類型
- **跨資料集驗證**: 確認模型泛化能力 (不同資料來源)
- **論文撰寫**: 提供豐富的案例說明與視覺化範例

#### 實作建議
1. **先使用樣本集** (305 cases,快速驗證)
2. **聯絡作者取得完整資料集** (若需要大規模測試)
3. **轉換為分類任務** (僅使用 misleader 標籤)
4. **利用 explanation 欄位** (分析模型預測錯誤原因)
5. **新增 4 種缺失的誤導類型**

#### 注意事項
- ⚠️ 樣本數量有限 (305),不適合作為唯一基準
- ⚠️ 需要 D3.js 環境才能執行 HTML 程式碼
- ⚠️ 部分誤導類型僅有 5 個案例,不足以進行統計測試

---

### 整合時程建議

**Phase 1: 基礎整合 (1 週)**
- ✅ 建立 `src/evaluation/benchmarks/` 模組
- ✅ 實作 `MisvizDataset` 載入器
- ✅ 新增 `DISCRETIZED_CONTINUOUS_VAR` 到 `misleader_types.py`
- ✅ 下載 Misviz test set (2,084 張圖)
- ✅ 驗證載入器正確性

**Phase 2: 評估整合 (1 週)**
- ✅ 實作 Blue Agent 評估腳本
- ✅ 計算 Precision, Recall, F1 (多標籤)
- ✅ 與論文基準比較
- ✅ 產出評估報告

**Phase 3: 擴充整合 (選擇性,1 週)**
- ⭕ 實作 `MisleadingChartQADataset` 載入器
- ⭕ 新增 4 種缺失的誤導類型
- ⭕ 跨資料集驗證
- ⭕ 質性案例分析

---

## 🔗 參考資料

### 官方文件

**Misviz**:
- [arXiv Paper](https://arxiv.org/abs/2508.21675) - Tonglet et al., 2025
- [GitHub Repository](https://github.com/UKPLab/arxiv2025-misviz)
- [TUdatalib Dataset](https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/5003)

**MisleadingChartQA**:
- [arXiv Paper](https://arxiv.org/abs/2503.18172) - Chen et al., EMNLP 2025
- [GitHub Repository](https://github.com/CinderD/MisleadingChartQA)

### 相關論文

**Lo et al. 誤導分類 (基礎研究)**:
- [Lo & Qu, 2022, "Misinformed by Visualization: What Do We Learn From Misinformative Visualizations?"](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.14559), Computer Graphics Forum (EuroVis 2022)
  - 提出 74 種誤導視覺特徵,分為 12 大類
  - 分析 1,143 張標註為誤導的圖表
  - 使用 Grounded Theory 方法論

### 技術資源

**資料集下載腳本**:
- Misviz: `python data/download_misviz_images.py --use_wayback 1`
- Misviz-synth: 直接從 TUdatalib 下載 7z 檔案

**HuggingFace 相關資料集** (參考用):
- [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) - 原始 ChartQA (非誤導性)
- [TinyChart](https://github.com/X-PLUG/mPLUG-DocOwl/tree/main/TinyChart) - 用於 chart-to-table 任務

### 相關工具

**視覺化程式庫**:
- Matplotlib (Misviz-synth 使用)
- D3.js v6 (MisleadingChartQA 使用)

**評估模型 (論文基準)**:
- GPT-4.1, GPT-o3 (OpenAI)
- Gemini-2.5-flash-lite (Google)
- InternVL3 (8B, 38B, 78B)
- Qwen2.5-VL (7B, 32B, 72B)
- DePlot (chart-to-table, used for axis extraction)
- TinyChart (vision encoder)
- TAPAS (table encoder)

---

## 📝 附錄

### A. 技術名詞解釋

- **Multi-label Classification**: 一個樣本可屬於多個類別 (如一張圖可有多種誤導)
- **Chart De-rendering**: 從圖表圖片反推出底層資料表
- **Axis Metadata**: 軸的元資料 (刻度值、標籤、範圍等)
- **Grounded Theory**: 紮根理論,質性研究方法論,從資料中歸納出理論
- **Cohen's Kappa**: 標註者間一致性係數 (0-1, >0.6 為中等一致性)
- **Wayback Machine**: 網際網路檔案館,儲存網頁歷史版本

### B. 延伸閱讀

**誤導視覺化研究**:
- [Correll, "Ethical Dimensions of Visualization Research"](https://arxiv.org/abs/1811.07271), CHI 2019
- [Pandey et al., "How Deceptive are Deceptive Visualizations?"](https://osf.io/preprints/psyarxiv/c9xvm), CHI 2015

**圖表理解 (Chart QA)**:
- [Masry et al., "ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning"](https://arxiv.org/abs/2203.10244), ACL 2022
- [Liu et al., "DePlot: One-shot visual language reasoning by plot-to-table translation"](https://arxiv.org/abs/2212.10505), ACL 2023

**MLLM 視覺化評估**:
- [Das & Mueller, "MisVisFix: An Interactive Dashboard for Detecting, Explaining, and Correcting Misleading Visualizations using Large Language Models"](https://arxiv.org/abs/2508.04679), TVCG 2025
- [Rho et al., "Various Misleading Visual Features in Misleading Graphs"](https://pages.cs.wisc.edu/~jerryzhu/pub/RhoCogSci2024.pdf), CogSci 2024

---

## 更新記錄

- 2026-02-10: 初版完成,調研 Misviz 與 MisleadingChartQA
