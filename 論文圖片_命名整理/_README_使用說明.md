# 論文圖片整理 — 使用說明

## 資料夾位置
`/Users/weiqihong/Projects/碩士班/論文/adversarial-viz-evolution/論文圖片_命名整理/`

## 圖片清單（按論文新編號排序）

| 編號 | 檔名 | 來源 | 狀態 |
|------|------|------|------|
| 圖 2-1 | `圖2-1_自我對弈演進時間軸.png` | 從 docx backup 抽出 | ✅ 可直接用 |
| 圖 2-2 | `圖2-2_對抗訓練穩定性問題的解決方案分類.png` | 從 docx backup 抽出 | ✅ 可直接用 |
| 圖 2-3 | `圖2-3_Qwen2.5-VL-7B_Vision_Encoder_LoRA_聯合微調架構.png` | 從 docx backup 抽出 | ✅ 可直接用 |
| 圖 2-4 | `圖2-4_本研究在文獻中的定位.png` | 從 docx backup 抽出 | ✅ 可直接用 |
| 圖 3-1 | `圖3-1_對抗式自進化視覺化系統整體架構.png` | 從 docx backup 抽出 | ✅ 可直接用 |
| 圖 3-2 | **缺！紅藍對抗訓練示意圖** | 沒來源 | ❌ 需要重繪 |
| 圖 3-3 | `圖3-3_Generator生成圖表示意圖.png` | 從 docx backup 的 .tif 轉 PNG | ✅ 可直接用 |
| 圖 3-4 | `圖3-4_28種視覺化誤導類型分類.png` | 從 docx backup 抽出（原為 image8） | ✅ 可直接用 |
| 圖 3-5 | `圖3-5_Red_Agent_誤導生成流程.png` | 從 docx backup 抽出（原為 image9） | ✅ 可直接用 |
| 圖 3-6 | `圖3-6_UCB1多臂老虎機策略選擇示意.png` | 從 docx backup 抽出（原為 image10） | ✅ 可直接用 |
| 圖 3-7 | `圖3-7_Blue_Agent_多模態偵測管線.png` | 從 SVG `figure_3-5_blue_agent_pipeline.svg` 轉換 | ✅ 可直接用 |

## 缺的圖：圖 3-2

**圖 3-2 紅藍對抗訓練示意圖**：
- docs/thesis/figures/ 沒有對應 SVG
- 你之前的 docx 也沒有這張
- 需要：重新繪製，或從哪裡找出原檔給我，我再幫你轉成 PNG

## 子資料夾說明

### `_SVG_備用/`
這是 `docs/thesis/figures/` 裡所有 SVG 檔的 PNG 版本（用 macOS qlmanage 轉的）。

⚠️ **注意：SVG 檔名是「舊編號」**，跟現在論文的編號**對不上**！對應關係：

| SVG 檔名 | SVG 內顯示的編號 | 對應論文新編號 |
|---|---|---|
| figure_2-1_selfplay_evolution | 圖 2-1 | 圖 2-1 ✓ |
| figure_2-2_stability_solutions | 圖 2-2 | 圖 2-2 ✓ |
| figure_2-3_vision_lora_architecture | Figure 2-3 | 圖 2-3 ✓ |
| figure_2-4_research_positioning | 圖 2-4 | 圖 2-4 ✓ |
| figure_3-1_system_overview | (系統架構圖) | 圖 3-1 ✓ |
| figure_3-2_misleader_taxonomy | 圖 3-2 | **圖 3-4** ⚠️ |
| figure_3-3_red_agent_flow | 圖 3-3 | **圖 3-5** ⚠️ |
| figure_3-4_ucb1_bandit | 圖 3-4 | **圖 3-6** ⚠️ |
| figure_3-5_blue_agent_pipeline | 圖 3-5 | **圖 3-7** ⚠️ |
| figure_3-6_fusion_engine | 圖 3-6 | 不在內文（備用） |

如果要用 SVG 版本，**SVG 內部寫的編號需要先改正**才能用，否則會跟內文編號不一致。

### `_可能重複_可丟棄/`
docx backup 裡的 image6.png，疑似圖 3-1 的另一個版本（或某張舊圖未刪），可丟掉。

## 在 Word 怎麼放圖

1. 把游標放在「圖 X-X　[標題]」這個 caption **上方**（圖會插在 caption 之前）
2. Insert → 圖片 → 從檔案 → 選對應的 PNG
3. 圖會以「行內 (in-line)」嵌入 → 比較不會跑掉

⚠️ **如果用「文繞圖」(浮動)** 會像之前一樣 Word 自動清理時把圖片刪掉。所以：
- 圖片 → 設定為「**與文字排列：上下型/行內**」
- 不要用浮動式

## 檔案大小參考
這些 PNG 加起來約 4 MB，加進 docx 後檔案會約 11 MB（你目前 backup 是 6.85 MB）。
