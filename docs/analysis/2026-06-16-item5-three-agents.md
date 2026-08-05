# Item 5 — 三方拆開獨立展示 (Red / Blue / Generator demos)

**日期**: 2026-06-16 · **branch**: feature/stage1-blue-complex · **定位**: 純評估/展示，**不訓練、不動 R4/R5 權重**

## 為什麼做
回應指導教授核心意見：*論文太講模型內部，三個 agent 應拆開、各自展示「輸入 → 輸出」*。把紅 / 藍 / 生成方各做成一張可放進論文的 input→output 圖，全部用現有權重 **forward**（無訓練、無 API）。

產出：
- 自包含 HTML（論文插圖，圖片 base64 內嵌）：`docs/handoff/2026-06-16-item5-three-agents.html`
- 腳本：`experiments/thesis_demos/{demo_red_severity, demo_blue_localize, demo_green_generator, build_item5_html}.py`
- 結果 JSON：`data/thesis_demos/{red,blue,green}/*.json`

---

## 🔴 紅方 Red — 可控的「誤導強度」(controllable severity)
`RedComboPipeline(use_oracle=False).generate(baseline, df, [(type, severity)])` → plotly render。
一張乾淨圖 + 指定誤導類型 + severity **0.3 / 0.6 / 0.9** → 遞增誤導圖（唯一變因＝強度）。

| 誤導類型 | severity 階梯（與乾淨圖的像素變動 Δ） | 階梯品質 |
|---|---|---|
| baseline_manipulation (bar) | 0.050 → 0.147 → 0.244 | **連續可見階梯**（資料下移、相對差距放大） |
| aspect_ratio_distortion (line) | 視覺逐漸變窄變陡（像素 Δ 飽和於 1.0） | **視覺階梯**（斜率觀感被拉陡） |
| truncated_axis (bar) | 0.245 → 0.251 → 0.258 | 乾淨 vs 截斷對比強，但 severity 內部偏「開/關」 |

- 3/3 demo 都有完整 3 級 ladder、像素單調遞增。
- **誠實標**：`truncated_axis` 的 severity 主要決定截斷點、效果接近 on/off；`baseline`/`aspect` 的強度階梯較連續。

## 🔵 藍方 Blue — 單張圖 → 是否誤導 + 哪種誤導 + 信心
部署 critic `outputs/phase2/stage1_critic_r5.pt`（凍結 Qwen2.5-VL-7B encoder + 9-head ensemble，**agg=min, τ=0.853, type_bias=on**）。
`Phase2Critic.score_one(image)` → P(mis)；28-class head 取 argmax → 最高分誤導類型 + 信心。26 張圖（13 誠實 / 13 誤導，GT 已知，來自紅方 demo + 複雜多序列配對）。

> 註：本表為擴大樣本後的最終數字（26 張），與 HTML 一致。早期版本為 12 張（9/12）。

| 指標 | 結果 |
|---|---|
| 二元判定正確 | **19/26 (0.73)** |
| 誠實圖誤報 FPR | **0/13**（操作點保守，零誤報） |
| 誤導圖召回 recall | 抓到 aspect 1.00、cherry 0.97；漏報「近等高 bar 上的輕微截斷」0.019、單序列 baseline 0.136 |
| 28 類 top-1 命中 | **10/13** |

- 一致的故事：R5 critic 訓練於**複雜多序列版面**、操作點保守 → 對強манипуляция抓得準、誠實圖零誤報，但會漏掉單序列上的輕微攻擊（已記錄之限制，**不挑圖**）。
- **誠實標**：藍方「說明文字」目前是**類別 + 信心模板**（「偵測到 X 類，信心 Y」）；真正的自然語言解釋＝**解釋層 = Future Work**。

## 🟢 生成方 Generator — 資料 + 需求 → ChartConfig → 圖
`ChartConfigGenerator.propose(df, requirement)` → `json_to_config` → render。同資料/需求，由兩個 generator 畫：
- **base**（原始 Qwen2.5-VL-7B，無 critic 訓練，adapter_path=None）
- **critic-trained**（Phase 2 與藍方 critic 共訓的 LoRA `outputs/phase2/fullrun_on_s42/generator_lora`）
- 提示詞只給 JSON schema、**不含誠實規則** → 任何誠實來自 **critic 訓練**而非提示。

誠實度 = 部署藍方 critic 對**每個**候選評分後取平均（selection-free＝衡量 generator 政策，非挑最好）。

| | 候選平均 P(mis)（越低越誠實） |
|---|---|
| base | 0.047 |
| critic-trained | **0.022** |
| Δ | −0.025（約 −53% 相對，8 組聚合） |

- **誠實標（重要）**：**聚合而非逐張**。8 組平均 pmis 下降，但**個別資料有變異**——少數組 base 反而較低（例：new-user 那組 critic 誤把數值欄位當 color_field、畫成彩虹圖例 scatter，pmis 0.063 > base 0.013）。兩個模型在這些商業資料上本來就多半誠實，故效果是「**殘餘誤導度下降**」而非戲劇性翻轉。
- 嚴謹的 critic-ON vs OFF 自進化軌跡見既有報告 `docs/handoff/2026-06-10-phase2-critic-steers-generator.html` 與論文 Phase 2 章。

---

## 共通誠實定位
三 demo 全 forward、不訓練、不動權重；圖皆真實模型輸出。藍方說明文字＝模板（NL 解釋=Future Work）；生成方差異＝聚合方向效果（逐張有變異）；紅方 truncated 強度偏 on/off。
