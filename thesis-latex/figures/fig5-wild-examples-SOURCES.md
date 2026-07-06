# fig5-wild-examples.png 圖片出處（2026-07-06）

組合圖，用於第五章 §5.3（訓練分布 vs 野生真實誤導圖表的分布落差）。

## (a) 訓練分布合成圖
- 本專案產物：`outputs/exp6sysopt_vl7b_adversarial/blue_sft_data_seed42/chart_images/ep_000000_TP.png`

## (b)–(e) 野生真實誤導圖表
選自公開基準 **Misviz**（Tonglet et al., 2025；`tonglet2025misviz`），
repo: https://github.com/UKPLab/arxiv2025-misviz （CC BY-SA 4.0）。
metadata `misviz.json` 之 `image_url` 指向 bad-vis-browser 公開圖庫，
以下 URL 已逐張 sha256 比對確認為圖中所用原檔：

- **(b) 新聞截圖之截斷 Y 軸**（misleader: truncated axis）
  https://raw.githubusercontent.com/leoyuholo/bad-vis-browser/refs/heads/master/gallery/Stage%202%3A%20Visualization%20Design/Choice%20of%20Axis/Truncated%20Axis/000057_bce3633c432c5bc4_truncated%20axis.png
- **(c) 像形資訊圖**（misleader: misrepresentation）
  https://raw.githubusercontent.com/leoyuholo/bad-vis-browser/refs/heads/master/gallery/Stage%203%3A%20Plotting/Inconsistency/Misrepresentation/000024_d7860878b3836cbd_missing%20title-misrepresentation.png
- **(d) 3D 圓餅＋旗幟裝飾**（misleader: 3d + misrepresentation）
  https://raw.githubusercontent.com/leoyuholo/bad-vis-browser/refs/heads/master/gallery/Stage%204%3A%20Perception/Visual%20Illusion/3D/000137_e84aad3d8f3e820b_3d-misrepresentation.png
- **(e) 地圖式資訊圖**（misleader: ineffective color scheme + misrepresentation + discretized continuous variable）
  https://raw.githubusercontent.com/leoyuholo/bad-vis-browser/refs/heads/master/gallery/Stage%201%3A%20Input/Lie%20with%20Stats/Discretized%20Continuous%20Variable/000277_d4419f3b631d3983_ineffective%20color%20scheme-misrepresentation-discretized%20continuous%20variable.png

## 重製方式
組圖腳本邏輯：左欄 (a) 藍框、右 2×2 (b)–(e) 紅框，Heiti TC 標題，
matplotlib 13.2×6.4 in @150 dpi。腳本存於 session scratchpad
（`compose_wild_fig.py`），如需重製可依上列 URL 重新下載後重跑。
