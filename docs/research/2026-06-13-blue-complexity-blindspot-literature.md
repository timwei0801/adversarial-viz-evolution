# 藍方「看複雜度不看誤導」盲區文獻研究

**日期**: 2026-06-13
**問題**: 17 類盲區偵察顯示，紅方 17/17 都能生圖，但藍方對「加墨/扭曲」較敏感，對「刪除型」反向，對「文字/語意層」近乎全盲。這份 memo 查文獻確認：這是不是已知問題？有沒有解法？

## TL;DR

**有解，但不是「把 8 類卡住樣本餵給同一顆 pixel-only critic」這種解。** 文獻的共同方向是把老師拆成多模組：

1. **視覺設計規則 / 軸 metadata linter**：抓截斷軸、不等距刻度、雙軸、不合理排序等「圖形設計違規」。
2. **chart derendering / chart-to-table**：把圖片還原成表格、軸、圖例、文字位置，讓後端能做規則檢查。
3. **chart fact-checking / claim verification**：把標題、caption、legend、變數名稱、結論句當作 claim，和資料表/圖表證據做支援或反駁判斷。
4. **reward ensemble / uncertainty gate**：不要讓紅方只優化單一 p_mis，否則仍會 reward hack 老師的盲區。

因此，本專案的結論可以寫得更強：**我們不是單純發現資料缺口，而是實證指出單一視覺 critic 的可學邊界。** 加墨型盲區可補；刪除型要走 spec/linter；文字層要走 claim-chart reasoning；reward 層要走 ensemble/保守優化。

## 1. 這個現象在文獻裡叫什麼？

### 1.1 Misleading visualization 是多型態問題，不是單一分類問題

Lo et al. (2022) 從一千多個真實世界 misleading visualization open-code 出 **74 種問題類型**，並把未來研究方向分成 informal fallacies、conventions/data literacy、uncommon charts、designer dilemma。這支撐我們的發現：28 類不是同一種視覺訊號，混成單一 multi-label head 很容易讓模型只學到一種代理特徵。

來源: Lo et al., *Misinformed by Visualization*, EuroVis 2022. https://arxiv.org/abs/2204.09548

### 1.2 最新 Misviz benchmark 也把「設計違規」和「語意推理」切開

Tonglet et al. 的 Misviz (ACL 2026) 收 12 類 misleader，包含 misrepresentation、3D、truncated axis、inconsistent tick intervals、dual axis、inverted axis 等。關鍵是：他們明確排除了 reasoning misleaders，因為這類錯誤不是單靠 chart design rule 就能判斷，必須看特定 claim 的語境。

這和我們的 8 類卡住高度一致：

- 可補組多是 axis/encoding/design rule。
- 卡住組裡的 correlation_causation、missing_normalization、misrepresentation 屬於 reasoning/claim 層。
- missing_axis_labels、legend hide、concealed_uncertainty 則是 construction/completeness 層，不該只靠 p_mis 視覺分數。

來源: Tonglet et al., *Is this chart lying to me?*, ACL 2026. https://arxiv.org/abs/2508.21675

### 1.3 2026 VLM paper 直接支持「visual errors 比 reasoning misinformation 好抓」

Lalai et al. (2026) 評估 VLM 判 misleading visualization-caption pairs，結論是模型對 **visual design errors** 的偵測明顯比 **reasoning-based misinformation** 可靠，且常把非誤導圖誤判成 deception。這幾乎就是我們的「加墨會起疑、語意騙術全盲/亂判」。

來源: Lalai et al., *When Visuals Aren't the Problem*, 2026. https://arxiv.org/abs/2603.22368

## 2. 三種盲區分別有沒有解？

## A. 加墨 / 視覺設計違規：有解，且可直接補

**對應本專案**: ✅ 可補 6 類 + 🟡 部分類。

這類包含 dual axis、inconsistent intervals、binning、truncated/inverted axis、item order 等。Misviz 的一個 baseline 就是 **axis metadata linter**：檢查軸 metadata 是否違反設計規則。它覆蓋 truncated axis、inverted axis、dual axis、inconsistent tick intervals、inconsistent binning size、inappropriate item order。若有 ground-truth 或高品質 axis metadata，rule-based linter precision 可以很高。

但限制也很清楚：這種 linter 不處理 misrepresentation 或需要語境的 axis range 問題。

**本專案做法**:

- Batch 1/2 仍然值得補資料重訓，因為 p_mis AUC 已經看得到。
- 同時把 axis 類攻擊做成 linter sidecar，不要只靠 neural head。
- 對 generated charts，我們不需要先 OCR；直接用 ChartConfig/data/spec 就能得到更準的 axis metadata。

主來源:
- Tonglet et al., Misviz. https://arxiv.org/abs/2508.21675
- Chen et al., *VizLinter*. https://arxiv.org/abs/2108.10299

## B. 刪除型 / completeness error：有解，但應走 spec/linter，不應只靠圖片分類

**對應本專案**: missing_axis_labels、legend_manipulation、concealed_uncertainty。

這組最容易讓 pixel critic 出現反向：東西被拿掉，畫面更乾淨，p_mis 下降。文獻裡比較接近的解法不是「多餵圖片」，而是 **visualization linter / rule checker**：在 chart spec 或 rendered metadata 層檢查必要欄位是否存在。

VizLinter 的定位就是對 already-built visualization 做 flaw detection 和 fixer，實作在 Vega-Lite editor 上，用設計 guideline + ASP 找 violation，再建議修正。它的限制是目前規則多集中在 basic construction errors，rule coverage 需要擴充。

**本專案做法**:

- missing_axis_labels：hard rule。若 x/y channel 存在，title/axis title 缺失即 flag。
- legend_manipulation：若 color/shape encodes categories，legend 缺失或 label mismatch 即 flag。
- concealed_uncertainty：若 data/spec 有 uncertainty/error/CI 欄位，但 chart 沒 render error band/bar，即 flag。
- 這些規則最好輸出 evidence，不只輸出一個分數。例如：「y 欄位存在但 y-axis title 為空」、「series 使用 color encoding 但 legend hidden」。

主來源:
- VizLinter. https://arxiv.org/abs/2108.10299
- Surfacing Visualization Mirages. https://arxiv.org/abs/2001.02316

## C. 文字 / 語意 / claim 層：有解的研究路線，但不是成熟到可當小 patch

**對應本專案**: misrepresentation、correlation_causation、missing_normalization、legend swap / variable substitution。

這組要解的不是「圖像分類」，而是 **chart-based fact-checking**：

- ChartFC / ChartBERT 把任務定義成：給 claim + chart，判斷 chart support/refute claim。它明確說 chart fact-checking 必須同時考慮 chart text、structure、visual information，因為文字可出現在 bar labels、title、legend 等位置。
- ChartCheck 進一步做 real-world charts + human-written claims/explanations；baseline 分成直接看圖的 VL model 和先 chart-to-table 再 reasoning 的 pipeline。結果中 chart-to-table + DeBERTa 的 baseline 優於直接 VL baseline。
- DePlot / MatCha / ChartReader 代表 chart derendering 路線：先把圖轉成 table 或結構化表示，再交給 LLM/表格模型推理。這正好對應我們的「老師要會讀字、懂變數」。

**本專案做法**:

- 不要把文字層 4 類硬塞進原本 D3/p_mis head；新增 `D_text` 或 `semantic_misleading` 任務。
- 對 generated charts，用 source table + ChartConfig + attack description 直接形成 evidence，不必先 OCR。
- 建一個 `claim_verifier`：
  - title/caption claim: 標題是否把 correlation 說成 causation？
  - variable consistency: title/y-axis/legend 宣稱的變數是否等於實際 y column？
  - normalization: claim 用「風險/比例/率」語言，但 y column 是否只是 absolute count？
  - legend mapping: legend label/color 與 source series 是否一致？
- 若未來要處理外部真實圖片，再接 DePlot/ChartReader 做 table/axis/text extraction。

主來源:
- ChartFC / ChartBERT. https://arxiv.org/abs/2301.11843
- ChartCheck. https://arxiv.org/abs/2311.07453
- DePlot. https://arxiv.org/abs/2212.10505
- MatCha. https://arxiv.org/abs/2212.09662
- ChartQA. https://arxiv.org/abs/2203.10244
- ChartReader. https://arxiv.org/abs/2304.02173

## D. Reward hacking / 激勵反轉：沒有完全解，但有 mitigation

**對應本專案**: R3 generator 鑽 misrepresentation / variable substitution，且 critic 對誠實複雜圖 over-flag、對簡單欺騙圖放行。

這在 RLHF 文獻裡就是 reward model overoptimization / reward hacking：

- Gao et al. 說，reward model 是 imperfect proxy，優化太久會讓 proxy 分數升高但 ground-truth performance 下降。
- Skalse et al. 給 reward hacking formal definition，指出 proxy 和 true reward 的 unhackability 條件非常強，不能期待單一 proxy 永遠不被鑽。
- Coste et al. 顯示 reward model ensembles + conservative objectives 可以緩解 overoptimization，但不是把問題神奇消掉。

**本專案做法**:

- 不要讓 Red 只看單一 `p_mis`。
- 最低限度用 ensemble score：
  - neural p_mis
  - linter hard violations
  - text claim verifier
  - uncertainty / disagreement
- reward 建議用 `max(hard_rule, semantic_refute, calibrated_visual)` 或 conservative ensemble，而不是加權平均後讓某一路被稀釋。
- 一旦 Red 的 reward 上升但 external D3/D-text 下降，要 early stop 或保留 best checkpoint。

主來源:
- Gao et al., *Scaling Laws for Reward Model Overoptimization*. https://arxiv.org/abs/2210.10760
- Skalse et al., *Defining and Characterizing Reward Hacking*. https://arxiv.org/abs/2209.13085
- Coste et al., *Reward Model Ensembles Help Mitigate Overoptimization*. https://arxiv.org/abs/2310.02743

## 3. 本專案可落地的解法設計

### 3.1 把 Blue 拆成四個老師

```text
Blue_total(chart_image, chart_spec, source_table, claim_text)
  = evidence_fusion(
      Blue_visual(image),
      Blue_linter(spec, table),
      Blue_derender(image) optional,
      Blue_claim(spec/table/text/claim)
    )
```

- `Blue_visual`: 現有 stage1 critic / retrained head。負責加墨、扭曲、怪刻度。
- `Blue_linter`: deterministic/spec-aware。負責 missing label、hidden legend、missing uncertainty、tick monotonicity、axis interval、normalization denominator presence。
- `Blue_derender`: only needed for real-world screenshots。generated charts 直接用 sidecar metadata。
- `Blue_claim`: semantic verifier。負責 misrepresentation、correlation causation、normalization、legend swap、variable substitution。

### 3.2 分批修，不要一鍋全補

| 家族 | 本專案盲區 | 解法 | 研究風險 |
|---|---|---|---|
| 加墨/axis/design | ✅6 + 🟡3 | 生成資料 + retrain + linter sidecar | 低 |
| 刪除型 | missing_axis_labels, legend hide, concealed_uncertainty | spec linter / completeness checker | 低到中 |
| 文字/claim | misrepresentation, correlation_causation, missing_normalization, legend swap | chart fact-checking / claim verifier | 中到高 |
| reward 層 | R3 variable substitution | ensemble + uncertainty gate + external eval early stop | 中 |

### 3.3 對論文最有利的表述

可以把發現寫成：

> Our adversarial loop exposes a modality boundary of visual-only critics. The critic is effective for additive visual distortions that leave salient graphical traces, partially effective for subtle perceptual distortions, but structurally brittle for subtractive and semantic attacks. The appropriate remedy is not merely more examples of the same label space, but a decomposed evaluator combining visual detection, specification linting, chart derendering, and claim-level fact checking.

中文版本：

> 我們的對抗循環暴露出視覺式 critic 的模態邊界：它能抓到會在畫面上留下明顯痕跡的加法型扭曲，對細微感知扭曲只能部分辨識，卻會在刪除型攻擊上反向、在文字與語意攻擊上失效。因此修補方向不是單純增加同一標籤空間的圖片，而是把評估器拆成視覺偵測、規格檢查、圖表反解析與 claim-level fact-checking 的組合。

## 4. 直接回答「有沒有解法？」

**有，但分層：**

- ✅ 加墨型：有成熟路線，補資料 + axis/spec linter。
- ✅ 刪除型：有工程解，spec-aware completeness checker 比 pixel head 更合理。
- 🟡 文字層：有研究路線，ChartFC/ChartCheck/DePlot/MatCha 證明可行，但要新增 claim-verification 任務，不是小改 head。
- 🟡 reward hacking：只能 mitigation，不能保證單一 reward 永不被鑽；需要 ensemble、uncertainty、external eval、early stop。

**所以最準確的結論是**：這問題不是無解；它是「單一 pixel-only Blue 無解」。你的實驗價值正在於把這條邊界用對抗生成的方式找出來，並指出下一代 Blue 必須是多模態、多證據、多老師融合。
