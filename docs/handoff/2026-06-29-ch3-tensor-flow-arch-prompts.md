# Red / Blue 正式「資料張量流」架構圖 — GPT 生圖 Prompt

> 使用者要求：像參考圖（時空預測模型那種）的正式神經網路架構圖——方塊堆疊、張量維度標註、
> 虛線框分區、箭頭資料流。但**忠於真實程式碼結構**（不誇大層數）。
>
> **真實結構事實（從 src/ 程式碼確認，務必照畫，勿捏造不存在的層）**：
> - Blue 分類頭（src/agents/blue_agent/classifier_head.py）：
>   凍結 VL-7B 視覺編碼器 → 3584 維特徵 → fc1 Linear(3584→1024) → ReLU → Dropout(0.1)
>   → fc2 Linear(1024→28) → Sigmoid → 28 維 per-class 機率。約 370 萬可訓練參數。
> - Red（src/agents/red_agent/）：Qwen2.5-VL-3B + LoRA 輸出結構化 JSON 決策
>   → RedComboPipeline（**規則式執行管線，非神經網路**）→ 渲染。
>
> **統一風格**：扁平化、白底、繁中＋英文、虛線框分區、張量維度標在箭頭上、配色 Red 紅/Blue 藍、
> 無整體大標題（caption 提供）、⚠️ 生完逐字校對中文。

---

## 圖 H：Blue Agent 分類頭「資料張量流」架構圖（label 建議 `fig:blue-tensor`）

> 這張最適合做成參考圖那種正式 tensor-flow 風格，因為 Blue 確實是個前饋網路。

```
請畫一張學術論文用的神經網路架構圖（model architecture diagram），參考時空預測模型那種正式風格：方塊由左到右堆疊、箭頭上標張量維度、用虛線圓角框分區、扁平化設計、白底、藍色系為主、繁體中文＋英文專有名詞，橫向約 16:9。

整體分三個由虛線框標示的區段（左到右）：

【區段一 · 輸入 Input】（灰色虛線框）
  一個方塊「圖表影像 Chart Image」，下標「(H×W×3)」。

【區段二 · 凍結視覺編碼器 Frozen Vision Encoder】（淺藍虛線框，框上角放一個雪花❄圖示標「凍結 Frozen / 不更新」）
  方塊「Qwen2.5-VL-7B 視覺編碼器 Vision Encoder」。
  輸出箭頭標張量維度「→ 3584-d（平均池化特徵 Avg-Pooled Feature）」。

【區段三 · 分類頭 Classifier Head（可訓練 Trainable，約 3.7M 參數）】（深藍虛線框，這是核心、框線加粗、標「本研究核心技術貢獻」）
  由左到右的層堆疊，每層一個方塊，箭頭上標維度：
    [3584-d] →【FC1：Linear(3584→1024)】→ [1024-d] →【ReLU】→【Dropout(p=0.1)】
    → [1024-d] →【FC2：Linear(1024→28)】→ [28-d logits] →【Sigmoid】→ [28-d 機率]
  最後一個方塊「28 維 per-class 誤導機率 28-way Misleading Probability」，
  其右側分出一個小箭頭「→ 取最大值 max → 整體誤導信心度 p ∈ [0,1]」。

底部一行小字註記：「視覺編碼器凍結，特徵可預先抽取並快取；僅分類頭（約 370 萬參數）以二元交叉熵 BCE 訓練」。

風格要點：方塊用圓角、可訓練層用實心藍填色、凍結模組用淺藍加雪花圖示、張量維度用等寬字標在箭頭上方（如 3584-d、1024-d、28-d）。整體像一條清楚的前饋資料流。不要畫整體大標題。⚠️ 注意：分類頭就是「FC→ReLU→Dropout→FC→Sigmoid」這 5 步，不要多加 attention/GCN/residual 等不存在的模組。
```

**置入**：存 `figures/fig3-blue-tensor.png`，可放 §3.4.1 分類頭偵測介面（與既有 fig3-blue-arch 互補——arch 是三層偵測全貌、tensor 是分類頭內部張量流）。

---

## 圖 I：Red Agent「決策—執行」資料流架構圖（label 建議 `fig:red-tensor`）

> Red 主體是 VLM+LoRA（生成式）+ 規則式管線，不是前饋網路。所以畫成「VLM 生成決策 → 規則管線執行」的資料流，誠實標明哪部分是神經網路、哪部分是確定性管線。

```
請畫一張學術論文用的架構/資料流圖（architecture & data-flow diagram），正式風格：方塊堆疊、箭頭標資料型態、虛線框分區、扁平化、白底、紅色系為主、繁體中文＋英文，橫向約 16:9。

由左到右分三個虛線框區段：

【區段一 · 輸入 Input】（灰虛線框）
  兩個方塊：「原始資料 Dataset（表格 Tabular）」與「基礎圖表配置 ChartConfig（JSON）」。

【區段二 · 攻擊決策（神經網路）Attack Decision — Neural】（紅色虛線框，框上標「可訓練 Trainable / GRPO」）
  方塊「Qwen2.5-VL-3B + LoRA」，下標「視覺語言模型 VLM」。
  其上方一個小輸入箭頭來自「攻擊面分析 Attack Surface Analysis（8 類弱點）」。
  輸出箭頭標「→ 結構化攻擊決策（JSON）Structured Attack Decision」，
  並在輸出處放一個 JSON 小卡：
  {"attacks":[{"misleader_type":"truncated_axis","severity":0.8},
              {"misleader_type":"framing_bias","severity":0.5}]}

【區段三 · 操縱執行（確定性管線，非神經網路）Manipulation — Deterministic Pipeline】（橙/紅虛線框，框上明確標「規則式 Rule-based / 非神經網路 Not a Neural Net」）
  方塊「RedComboPipeline」，內標「12 種已驗證可渲染操縱」「保證標籤正確」「無效操縱防護」。
  → 接方塊「Matplotlib 渲染引擎 Render Engine」→ 輸出「誤導圖表 PNG + 多標籤（由實際施加手法決定）」。

底部回饋線：從輸出「誤導圖表」拉一條虛線箭頭，經「Blue 分類頭評分 → 信心度 p」彎回區段二的 VLM，標「可學習性獎勵 Learnability Reward（GRPO 訓練訊號）」。

風格要點：明確用「神經網路（紅實心框）vs 確定性管線（橙虛線框）」的視覺區分，誠實呈現 Red 只有 VLM+LoRA 是可學習的、管線是規則式的。資料型態標在箭頭上（Tabular / JSON / PNG）。不要畫整體大標題。⚠️ 不要把 RedComboPipeline 畫成神經網路層，它是規則式執行器。
```

**置入**：存 `figures/fig3-red-tensor.png`，可放 §3.3.2 Combo 結構化攻擊生成（與既有 fig3-red-arch 互補）。

---

## 生圖後置入待辦

| 圖 | 檔名 | 位置 | label |
|---|---|---|---|
| H Blue 張量流 | fig3-blue-tensor.png | §3.4.1 | fig:blue-tensor |
| I Red 決策-執行流 | fig3-red-tensor.png | §3.3.2 | fig:red-tensor |

> ⚠️ 誠實提醒：這兩張刻意忠於真實結構——Blue 是輕量 2 層 MLP（賣點就是輕量）、
> Red 是 VLM+LoRA+規則管線。不要被參考圖的複雜度帶偏而捏造不存在的模組，
> 否則口委對程式碼一查就穿幫，違反真實原則。生完圖跟我說，我接進論文。
