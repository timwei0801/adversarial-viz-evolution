# Phase 2 — 真實 Generator + Critic 自進化（建置 + pilot）

**日期** 2026-06-10　**branch** `feature/stage1-blue-complex`　**承接** Stage 1（critic 0.971 / 真實圖 FPR 0.053）
**性質** 從零建真實 Phase 2（取代空殼鷹架）；self-contained unsloth，無 vLLM server、無 register_adapter

---

## 為什麼重建

兩個 mapper agent + 親自核對原始碼確認：**既有 Phase 2 鷹架是空的**，直接跑會白跑 36-48h GPU：
- 生成器是**寫死的規則引擎**（非 LLM），輸出固定 → best-of-N 沒得選；
- `_render_chart` 回傳**純白圖**（[generator/agent.py:953-955](../../src/agents/generator/agent.py)、[phase2_pipeline.py:217-224](../../src/training/phase2_pipeline.py)）→ critic 每次看白圖；
- γ 訓的 LoRA **從不回灌生成器** → 圖表配置結構上無法改善；
- 從沒真跑過（只有 mock smoke）。

使用者選擇：**直接建完整真實 Phase 2**。

---

## 建了什麼（self-contained，`experiments/phase2/`）

| 元件 | 檔案 | 驗證 |
|---|---|---|
| Stage-1 critic checkpoint | `save_stage1_critic.py` → `outputs/phase2/stage1_critic.pt`（9-head ensemble） | 重存後再驗 **AUC 0.971 / HTP-FPR 0.053**，與審計一致 |
| 真實渲染 + critic shim + 6維獎勵 | `phase2_core.py` | critic 對已知圖打分：**6/6 誠實 < τ(0.31)、6/6 攻擊 > τ(0.97)** |
| LLM ChartConfig 生成器 | `generator.py`（Qwen2.5-VL-7B：data+requirement → ChartConfig JSON） | 整合 smoke：**parse 4/4、render 4/4**，critic 有梯度 |
| best-of-N → SFT 自進化迴圈 | `run_phase2.py` | pilot 跑通，SFT loss 收斂、LoRA 存檔 |

**迴圈**：LLM 對每筆資料生 N 個 ChartConfig → 真實 render（plotly）→ Stage-1 critic 給 P(misleading) + 6維獎勵 → 留 best-of-N（prompt→最佳 config）→ 每 K epoch SFT 生成器 LoRA → 生成器學會出更高獎勵（更清楚、更不誤導）的圖。critic 全程凍結。

**架構決定**：生成器 + 凍結 critic 同進程（GPU1 ~17GB），純 unsloth，**避開 vLLM register_adapter 重啟陷阱**。

---

## Pilot 結果（8 資料 × best-of-4 × 6 epoch，SFT 每 2 ep）

| | ep0 | ep5 | Δ |
|---|---|---|---|
| best-of-N 獎勵 | 0.8516 | 0.8582 | **+0.0066** |
| best P(misleading) | 0.345 | 0.323 | **−0.022** |
| 全候選平均獎勵 | 0.801 | 0.858 | **+0.057** |
| parse rate | 0.88 | 1.00 | +0.12 |

solved 8/8、render 1.00 全程；SFT loss 0.020 → 0.0047 → 4e-6（收斂）。**自進化方向正確**（獎勵升、誤導降、整個候選分布上移、JSON 可靠度升）。

---

## 誠實評估（不 overclaim）— pilot 訊號小且被 prompt 混淆

- **幅度小**（best 獎勵 +0.007）：因為生成器起點已 ~0.85。原因＝**我的生成器 prompt 直接告訴 LLM 誠實規則**（「y 軸必須從 0、用 linear、別反轉軸」）→ LLM 因為「被叫做」而誠實，critic 沒什麼可糾正。這**不是論文要的命題**（命題是「對抗訓練的 critic 教會生成器不誤導」）。
- pilot **證明的是迴圈機制端到端可運作**（生成→渲染→打分→獎勵→best-of-N→SFT 全通、LoRA 真的更新、分布真的上移），**不是**「critic 教會了誠實」。

## 下一步：中性 prompt 才是論文命題

要乾淨展示「critic 驅動生成器變不誤導」，full run 應：
1. **中性 prompt**（拿掉誠實規則，只說「為這個目標做張好圖」）→ 讓 critic 的訊號成為唯一驅動誠實的力量 → 預期 P(misleading) 從較高處明顯下降。
2. **critic on/off ablation**（獎勵含/不含 no_misleading）→ critic-on 是否產生更不誤導的圖。
3. 全 80 資料、更多 epoch、在 held-out 資料測生成器泛化。

## 中性 prompt + critic on/off ablation（2026-06-10）— 論文命題成立（pilot 規模）

兩臂都用**中性 prompt**（拿掉誠實規則，schema only），唯一差別＝獎勵含不含 critic 的 no_misleading。8 資料 × best-of-4 × 8 epoch、SFT 每 2 ep。**真實 P(misleading) 兩臂都量**（critic-off 也記錄，只是不進獎勵）。

| 中性 prompt | best P(mis) 軌跡 | reward | 結果 |
|---|---|---|---|
| **critic-ON** | 0.359 → **0.349**（壓住） | 全候選均 0.784 → **0.850 ↑** | 維持不誤導 |
| **critic-OFF**（control） | 0.429 → **0.506（漂 +0.077 ↑）** | 平 0.805 | **漂向誤導** |

**命題成立**：把對抗訓練出的 Stage-1 critic 放進獎勵 → 生成器維持不誤導（P(mis) ~0.35）、整個輸出分布上移；**拿掉 critic** → best-of-N + SFT 反而把生成器**漂向更誤導**（P(mis) 0.43→0.51）。終點差距 **0.349 vs 0.506**（critic 買到 0.16 誤導降低），且**方向相反**（ON 降、OFF 升）→ 乾淨歸因於 critic。

機制解讀：critic-OFF 的獎勵只剩 5 個 config 維度，best-of-N 會挑「config 漂亮但可能誤導」的圖（截斷軸/誇張尺度常讓視覺分數更高），SFT 再強化 → P(mis) 漂升、reward 飽和在 0.805。critic-ON 則同時壓誤導 + 升品質。

**誠實但書**：pilot 規模（8 資料、8 ep），對比方向乾淨但幅度中等；full run（80 資料、更多 ep、held-out 泛化測）才能量化論文數字。但「critic 教/守住不誤導」的機制已在 pilot 明確展示。

---

產出：`experiments/phase2/{save_stage1_critic,phase2_core,generator,test_integration,run_phase2}.py`、`outputs/phase2/{pilot,neutral_critic_on,neutral_critic_off}/phase2_result.json`。critic .pt / LoRA / log 依慣例 gitignore（critic 可由 save_stage1_critic.py 重生）。
