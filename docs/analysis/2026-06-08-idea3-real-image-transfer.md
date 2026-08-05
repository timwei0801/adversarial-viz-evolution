# idea3 真實圖測試 — renderer-shift 從【合成推算】落地成【真實實測】

**Branch:** `feature/v25-oracle-input-relative-severity` · **Date:** 2026-06-08 · **純評估，不訓練**

## 要回答的問題
「只練 matplotlib 的藍方 (A) vs 有練 Plotly 的藍方 (B)，在**真實世界的圖**上誰更好？」
= 量「合成圖那 renderer-shift，在真實圖上轉移了多少」。

> 心智模型：A/B 是兩個 **v25cls 分類頭**（A 吃 matplotlib-render 特徵訓、B 吃 size-matched matplotlib+plotly mix 訓），不是兩個 vision-LoRA agent。「真實圖比 A vs B」= 同一批 frozen-base 真實特徵，用 mpl-head 跟 mix-head 各自打分。

---

## 🔴 Step 0（前置，已做對）
- idea3 的 A/B head 在 **frozen base VLM 特徵**上訓。06-04 的 Misviz-real cache 是經 **vision-LoRA adapter** 抽的 → 特徵分布不符 → **不可重用**。
- **重抽**：`experiments/idea3/extract_real_features.py --adapter ''`（frozen base，assert 0 LoRA params）重抽 Misviz-real (2013 張, 1417 pos/596 neg) + HTP (500 張, 全負)。
- **額外抓到的 recipe 陷阱（task 沒提，但會壞數字）**：`extract_misviz_real_features.py` 用 **masked-mean + autocast(bf16)**，idea3 訓練用 **plain mean + 無 autocast**。實測兩 recipe 在 batch=1 下 **cosine=1.00000 / rel_L1=0.001**（等價）→ 確認可用 frozen-base 重抽，無第二層分布不符。
- A/B head 權重沒獨立存檔 → 用 `run_ablation.py` 同 recipe + GATE-3 plan/seeds 重建（best-epoch 選在 synth plotly test，與 GATE 3 一致）。

---

## 三層結果（best-Youden 門檻 BalAcc；3 plan-seed × 3 head-seed = 9 runs）

| 層 | 測什麼 | A (mpl-only) | B (+plotly) | **Δ = B − A** | 方向 |
|---|---|---|---|---|---|
| **L1 主測** Misviz-real (混渲染器真實圖) | BalAcc | 0.5072 | 0.5037 | **−0.0035 ± 0.0029** | **0/9** |
| **L1 主測** Misviz-real | AUC (threshold-free) | 0.4351 | 0.4418 | **+0.0067** | 5/9 (擲硬幣) |
| **L2 對照** 合成 Plotly 自測集 | BalAcc | — | — | **+0.0419 ± 0.027** | 9/9 |
| **L2 對照** 合成 Plotly | AUC | 0.7967 | 0.8644 | **+0.0677** | 9/9 |
| **L3 FPR 探針** HTP (真實 Plotly, 全負) | FPR | 0.773 | 0.934 | **+0.160** | B 更糟 |

**轉移率 real/synth ΔBalAcc = −0.08（≈ 0%）。**

### 判讀（對抗驗證過，非 bug）
- **合成圖 renderer-shift 真實存在**：synth ΔAUC +0.068、ΔBalAcc +0.042（9/9 同向）→ head 在合成 plotly 上確實有判別力。
- **真實圖轉移 ≈ 0**：Misviz-real ΔBalAcc −0.0035（落在 ±0.02 噪音帶內，0/9 正），ΔAUC +0.007（5/9 = 擲硬幣）。
- **兩個 head 在真實圖都崩成 over-flagger**：real score pos=0.820 / neg=0.849（兩類都飽和在高分、neg 還略高）→ AUC 0.43–0.44（**低於 chance**）。這不是 bug，是 synth→real 牆下的 over-flag 崩塌——兩個 head 對所有真實圖都喊「誤導」，renderer 這個二階效應沒有空間顯現（floor effect）。
- **L3**：B（練 plotly）在真實 Plotly 正常圖上**誤報更多**（FPR 0.77→0.93），renderer-match 訓練在真實圖上反而略增 over-flag。

---

## 判定：🟡 YELLOW（乾淨的邊界結果）

- **renderer-match 在合成 plotly 有效（+4–7pp）但 ≈ 0% 轉移到真實混合圖**（ΔBalAcc −0.0035，±0.02 噪音帶內，方向不 robust）。
- 這是**首次在真實圖上直接量到 renderer-match 訓練的淨貢獻**：把先前「~20% of synth→real gap」的**合成推算落地成實測 → 實測轉移 ≈ 0**。先前 ~20% 是個沒有實現的上界；真實圖上被三道深牆完全吸收。

## 誠實邊界（預登記，已驗證）
- **絕對分數 ~0.50 級**（甚至 AUC 0.43 < chance）。比專案主 Blue 的 ~0.55 還低——因為 idea3 的 A/B head 只練了**窄的 12 種 combo 攻擊**（非完整 Misviz-synth）→ 在真實圖上更 OOD、更接近/低於 chance。重點是 **B−A，不是絕對分**。
- **三道牆把 +6.9 稀釋到 0**：① 真實圖誤導類型（misrepresentation/3d/dual-axis/inconsistent ticks…）多不在訓練的 12 種內 ② 程序化 Plotly ≠ 真實 Plotly ③ Misviz-real 混渲染器（無 renderer 欄位可篩純 Plotly 子集）攤薄訊號。
- **Floor-effect caveat**：兩 head 都崩到 ~chance，沒有 headroom 讓 renderer-match 顯現。一個「真實圖上本來就能判別」的非崩塌 Blue 是否會顯現 renderer 轉移，本實驗**未測、不宣稱**。
- 措辭限定「量化 renderer-shift 在真實混合圖上的成分（實測 ≈ 0）」，**不得宣稱解決真實圖偵測**。
- Misviz-real 是混渲染器爬蟲圖，量到的是「Plotly 訓練對混合真實圖的淨效果」，非純 renderer-match。

## 產出
- 特徵：`data/idea3/real_misviz_frozen.pt`、`data/idea3/real_htp_frozen.pt`（frozen base, adapter=''）。
- 結果：`data/idea3/real_transfer_result.json`。
- 程式：`experiments/idea3/extract_real_features.py`、`experiments/idea3/eval_real_transfer.py`。

## 與 GATE 3（合成）的關係
| | 合成 plotly（GATE 3） | 真實圖（本測） |
|---|---|---|
| renderer-shift ΔBalAcc | +6.9±4.1pp（3/3 robust） | **−0.4pp（0/9，≈0）** |
| 判定 | 🟢 GO | 🟡 不轉移（乾淨邊界） |

**一句話：renderer-shift 是真的合成現象，但在真實圖上的轉移實測 ≈ 0——推算落地、邊界釘死。**
