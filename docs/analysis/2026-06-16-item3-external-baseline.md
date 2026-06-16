# Item 3 — 外部比較基準（大模型 vs 我們的藍方 critic）

**日期**: 2026-06-16 · **branch**: feature/stage1-blue-complex · **定位**: 純評估，不訓練

## 定位（要準）
**不是「比準」（可能會輸），是「劃清戰場」**：API 大模型偵測或許更準，但**當不了可微分、便宜、迴圈內的 critic**。
護城河是「角色」，不是單張準確度。

## 做法
- 兩組各 70 張平衡測試圖：
  - **合成攻擊圖（synthetic, in-dist, 受控對照）**：複雜多序列「誠實版 vs 攻擊版」配對，唯一變因＝誤導手法。
  - **真實圖（real）**：誤導＝MisleadingChartQA（真實圖）、誠實＝HTP（真實 plotly 圖）。
- 判定者：**我們的藍方** `Phase2Critic`(stage1_critic_r5) / **Claude**(claude-sonnet-4-6, API) / **llava:13b**(本地 Ollama)。
  - GPT-4o 略過：`.env` 的 `OPENAI_API_KEY` 實際是一把 anthropic key（`sk-ant-…`）→ 401。Gemini 無 key。
- 指標：BalAcc / AUC / FPR / recall。大模型回 `{misleading, confidence}`；AUC 用「對齊判定的誤導分數」(misleading→conf, else 1−conf)。

## 結果（140 張，各組 70 平衡）
| 判定者 | 合成攻擊圖 BalAcc / AUC / FPR | 真實圖 BalAcc / AUC / FPR |
|---|---|---|
| **我們的藍方** (stage1_critic_r5) | **0.943 / 0.997 / 0.000** | 1.000 / 1.000 / 0.000 *(來源混淆，見下)* |
| Claude (sonnet-4-6) | 0.586 / 0.568 / 0.371 | 0.586 / 0.601 / 0.171 |
| llava:13b (本地) | 0.471 / 0.566 / 0.971 | 0.514 / 0.537 / 0.943 |

## 解讀（誠實）
1. **合成攻擊圖（受控對照、唯一變因＝手法）**：藍方 in-distribution **AUC 0.997**、零誤報；**Claude AUC 0.568、llava 0.566，皆近乎亂猜**。
   → 在「我們的複雜多序列對抗攻擊」上，輕量 in-dist critic **大勝**通用大模型。與 Misviz 論文 Table 3（classifier 在 synth 勝 MLLM）一致。
2. **真實圖這組是「來源混淆」**：誤導來自 ChartQA、誠實來自 HTP，兩來源在渲染風格/出處本就不同；**任何**判定者在此組的高分都可能是「分辨來源」而非「偵測誤導」。
   - 藍方近乎完美 (AUC 1.000) **不可**解讀為「能偵測真實圖誤導」——極可能是來源/風格效應；
   - Claude AUC 僅 0.601、llava 0.537，仍接近亂猜 → 真實圖的誤導偵測本就難（呼應 Misviz synth→real 大幅掉分）。
3. 預期的「真實圖大模型會贏」**未明顯出現**：在這個（混淆的）真實組，Claude 只略高於亂猜、沒有壓倒性贏面，藍方的「贏」是來源效應。誠實呈現，不誇大。

## 為什麼大模型當不了 critic（護城河，與準確度無關）
- **黑盒、不可微分**：critic 要給梯度/連續可重複分數去訓練生成方+紅方；API 只回文字。
- **每張要錢 + 速率限制**：Phase 1/2 每 epoch 評上萬張；API 成本/限流使「迴圈內評分」不可行（本次 opus-4-6 連 140 張都會卡，故改用 sonnet）。藍方一次前向、可批次、本地、零邊際成本。
- **迴圈太慢**：API 延遲讓 best-of-N × 多 epoch 變天；本地 9-head critic 毫秒級。
- **不可控/會漂移**：模型版本更新即改變 critic 行為，破壞可重現性。

## 產出
- HTML（自包含）：`docs/handoff/2026-06-16-item3-external-baseline.html`
- 腳本：`experiments/thesis_demos/demo_external_baseline.py`（build/judge/blue/report）+ `build_item3_html.py`
- 資料：`data/thesis_demos/external/{manifest.json, judge_*.json, external_baseline_result.json}`
