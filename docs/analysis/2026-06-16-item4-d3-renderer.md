# Item 4 — D3.js 渲染器泛化測試

**日期**: 2026-06-16 · **branch**: feature/stage1-blue-complex · **定位**: 純評估，不訓練

## 定位（要準）
測「藍方 critic 對**沒見過的第三方網頁渲染器 (D3)** 泛化多少」——延續 idea3 的渲染器位移線：
**matplotlib（訓練）→ plotly（idea3 已測）→ D3（本測）**。
**不是**「解決街頭海報圖」：D3 產出的仍是乾淨圖，不是海報/混合真實圖。

## 做法
- 合成 42 對 honest/misleading（bar/line/scatter，單序列+多序列），誤導手法取自已練 combo（severity 0.85）。
- **同一張 chart spec 用三個渲染器各畫一次**：matplotlib、plotly、D3.js。誤導手法寫在共享 spec（截斷 y_min / log scale / 反轉軸 / 長寬比，或攻擊後的資料），所以三者畫的是**同一張邏輯圖、唯一變因＝渲染器**。
- D3：node + d3\@7 → SVG → headless **google-chrome**（puppeteer-core）→ PNG。（vega-lite 降級備案未使用，D3 環境可建。）
- 用**部署藍方** `Phase2Critic`（`stage1_critic_r5.pt`）對三組圖打 pmis，算 honest-vs-misleading AUC / BalAcc / FPR。

## 結果
| 渲染器 | AUC | BalAcc(best-Youden) | recall/FPR | BalAcc@部署τ |
|---|---|---|---|---|
| matplotlib（訓練） | 0.856 | 0.810 | 0.90 / 0.29 | 0.655 |
| plotly（idea3 已測） | 0.897 | 0.821 | 0.88 / 0.24 | 0.667 |
| **D3.js（本測，未見過）** | **0.730** | 0.702 | 0.74 / 0.33 | 0.500 |

- **渲染器位移退化**：D3 vs matplotlib(訓練) AUC **−0.126**；vs plotly **−0.167**。
- 藍方在**未見過的 D3** 上仍 AUC 0.730（遠高於亂猜 0.5）→ 誤導訊號**大致可遷移**到第三方網頁渲染器，但渲染風格差異（D3 的軸刻度/字體/抗鋸齒）造成**可量測的退化**。
- plotly > matplotlib 並不意外：R5 critic 也訓練於 plotly 複雜對抗圖，plotly 屬 in-distribution；matplotlib 略低；D3 為真正未見、最低。
- 部署 τ=0.853 對這些**單純合成圖**偏保守（@τ BalAcc 明顯低於 best-Youden），與 item 5 藍方「單序列輕微攻擊易漏報」一致。

## 寫法（誠實定位）
- 標題＝「渲染器泛化」；AUC 掉多少 = 對第三方網頁渲染器的泛化能力。
- **明標**：D3 是乾淨圖，**不代表解決真實混合/海報圖**。
- 與 idea3 的 matplotlib/plotly 數字不直接等同（本測用部署 Phase2Critic 對三渲染器一致打分，apples-to-apples 互比；idea3 用 A/B head）。

## 產出
- HTML（自包含，base64）：`docs/handoff/2026-06-16-item4-d3-renderer.html`
- 腳本：`experiments/thesis_demos/demo_d3_renderer.py`（build/score）+ `d3render/render_d3.mjs`
- 資料：`data/thesis_demos/d3/{specs.json, d3_renderer_result.json, matplotlib/, plotly/, d3/}`
