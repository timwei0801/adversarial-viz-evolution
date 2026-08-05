# 圖 2-3 Qwen2.5-VL-7B Vision Encoder LoRA 聯合微調架構 — GPT/AI 生圖 Prompt

> 用途：取代 `figures/fig2-3.png`，風格比照圖 2-1（扁平化、白底）。
> 內容對應論文 2.3.3 節。**舊圖右半畫的是 vLLM 適配器載入流程（已改 head-server），本 prompt 改為單純呈現「聯合微調架構」技術本身**，不畫過時的推論部署流程。
> ⚠️ 生完逐字檢查中文/專有名詞。

---

## 中文版 Prompt

```
請畫一張學術論文用的「Vision-Language Model 聯合 LoRA 微調架構圖」，扁平化設計、白底、繁體中文＋英文專有名詞，橫向約 16:9，適合放進碩士論文。

主體是 Qwen2.5-VL 的資料流，由左到右三大組件，每個組件用圓角方塊，下方都掛一個小小的「LoRA 注入」標記：

(1)「視覺編碼器 Vision Encoder（ViT / SigLIP）」：輸入是一張圖表影像縮圖，輸出視覺特徵。
(2)「跨模態連接器 Connector / Projector」：把視覺特徵映射到語言模型嵌入空間。
(3)「大型語言模型 LLM（Qwen2.5）」：輸入視覺 token + 文字提示，輸出推理/判斷。

關鍵對比：在「視覺編碼器」與「LLM」的 Attention 層上，各畫一個小的 LoRA 旁路模組，標示「凍結權重 W₀（灰、鎖頭圖示）＋ 低秩旁路 ΔW = B·A（彩色、可訓練）」。用一個圖例說明：傳統 LoRA 只在 LLM 加旁路（視覺編碼器凍結）；本研究的「聯合微調」同時在視覺編碼器 + LLM 加 LoRA（finetune_vision_layers=True）。把「視覺編碼器也加 LoRA」這條用紅色強調，標「本研究：聯合微調」。

底部一個小框標訓練工具鏈：「Unsloth + TRL（finetune_vision_layers=True）」。右下角一個淺色備註小標籤：「本研究中 Vision Encoder LoRA 作為分類頭偵測器之外的『輔助離線增益』」。

配色：視覺編碼器藍、連接器灰、LLM 綠、LoRA 旁路用暖色（橘/紅）強調。線條簡潔、圓角、留白適度。不要畫整體標題文字（由論文 caption 提供）。不要畫 vLLM 推論部署/適配器熱載入流程（已過時）。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。

```
Create a clean flat-design "Vision-Language Model joint LoRA fine-tuning architecture" diagram for an academic thesis, white background, ~16:9 landscape. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere.

Main data flow of Qwen2.5-VL, left to right, three rounded-box components, each with a small "LoRA injected" marker below:
(1) "Vision Encoder (ViT / SigLIP)": input a chart image thumbnail, output visual features.
(2) "Connector / Projector": map visual features into the LLM embedding space.
(3) "LLM (Qwen2.5)": input visual tokens + text prompt, output reasoning/judgement.

Key contrast: on the Attention layers of BOTH the Vision Encoder and the LLM, draw a small LoRA side-branch labeled "Frozen weights W0 (grey, lock icon) + low-rank branch dW = B*A (colored, trainable)". Add a legend: traditional LoRA adds branches only on the LLM (vision encoder frozen); this work's "joint fine-tuning" adds LoRA on BOTH vision encoder + LLM (finetune_vision_layers=True). Emphasize the "vision encoder also gets LoRA" branch in red, labeled "This work: joint fine-tuning".

Bottom: a small box for the training toolchain "Unsloth + TRL (finetune_vision_layers=True)". Bottom-right light note tag: "In this work, Vision Encoder LoRA serves as an auxiliary offline gain on top of the classification-head detector".

Colors: vision encoder blue, connector grey, LLM green, LoRA branches warm (orange/red) emphasis. Clean lines, rounded corners. No overall title text inside (caption from thesis). Do NOT draw vLLM inference deployment / adapter hot-loading flow (deprecated).
```

---

## 檢查重點
- 三組件順序（視覺編碼器→連接器→LLM）、LoRA 同時加在視覺編碼器+LLM 的「聯合微調」對比是否清楚；右下「輔助離線增益」備註是否在；**不要**出現 vLLM 推論部署流程。
