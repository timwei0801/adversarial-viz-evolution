# Phase 1 持續優化方向與問題分析

**日期**：2026-05-02
**背景**：v5 Phase 1 完成後（attractor 51.3%、cherry+outlier 21.5%），探討是否繼續 Phase 1 優化的問題分析

---

## v5 結果摘要

| 指標 | v4 | v5 | Target | 結果 |
|------|----|----|--------|------|
| Combo top-1 share | 59.2% | 51.3% | <50% | △ 差 1.3pp |
| cherry+outlier (attack-only) | 10.5% | 21.5% | >25% | △ 差 3.5pp |
| Alt combo in L2 top-3 | 無 | cherry+color+truncated, cherry+truncated | ≥1 | ✓ |

落在「微改善」區間（top-1 0.50-0.55），attractor 鬆動 7.9pp、cherry primary 翻倍。

---

## 已考慮的優化方向

### 方向 1：擴大 SFT 資料規模（v6: 700 / v7: 1000）

**思路**：v4→v5 從 30 條到 360 條改善了 7.9pp，繼續往上擴大應該還能改善。

**遇到的問題**：

1. **邊際效益遞減**
   - 30→360 (12×)：attractor 鬆 7.9pp（每 100 條約 -2.4pp）
   - 360→700 (2×)：預估鬆 2-4pp（每 100 條約 -0.6-1.2pp）
   - 700→1000 (1.4×)：預估鬆 ~2pp（每 100 條約 -0.5pp）
   - → 規模翻倍但效果不到一半

2. **v5 結果裡的反證**
   - SFT 餵 baseline-attack 樣本 15%
   - Red 實戰採用率僅 2.4%
   - → 不是 Red「沒看過」，是「看過但 reward 不偏好」
   - → 餵更多 SFT 預期還是同樣比例

3. **時間成本 vs 收益不成比例**
   - v6/v7 各需 ~1 週 GPU + 1 週分析
   - 預期改善 -2-4pp（無法跨過 50% 門檻）
   - 會排擠 Phase 2 開發時間

### 方向 2：修改 reward landscape

**思路**：v5 baseline 採用率 2.4% vs SFT 15% 直接證明問題在 reward。

**識別出的 reward 設計問題**：

1. **Diversity 是 binary（0 或 1）**
   - 目前公式：`diversity = 1.0 if novel else 0.0`
   - 問題：Red 學會 attractor 後，任何嘗試都已不 novel → diversity = 0
   - 沒有「微微多元一點」的中間獎勵

2. **Learnability 在 Blue confidence = 0.5 點最大**
   - 目前公式：`learnability = 1 - |blue_conf - 0.5| × 2`
   - 問題：Red 完全成功（Blue conf=0）跟完全失敗（Blue conf=1）都拿 0 分
   - Red 只能學「製造 ambiguity」，學不到「追求完全成功」

3. **Severity 跟 combo arity 沒解耦**
   - 目前：3-tuple combo 的 severity 累加 > 2-tuple
   - 問題：Red 偏好 3-tuple → 包括 attractor combo
   - cherry+color (2-tuple, 33% 成功率) 反而被 attractor (3-tuple, 5% 成功率) 壓過

**遇到的問題**：

1. **改 reward 會打破歷史可比性**
   - exp5b/c/d/d2/e + v1-v5 共 9 次跑都用同一套 reward
   - 改 reward 後新實驗無法直接跟歷史 9 次比
   - 失去 attractor robustness 的核心對照組

2. **Reward 改錯有副作用風險**
   - 例如「全成功 bonus」太大 → Red 找 Blue 完全偵測不到的弱攻擊（有效但無趣）
   - 例如「diversity 連續化」太強 → Red 純粹隨機化、不學 effective combo
   - 需要多次小規模實驗才能調對

3. **驗證新 reward 又是 9 次 run 的工作量**
   - 改 reward 後要至少跑 dual-seed 才能說「這個 reward 真的有效」
   - 跨 4 個 intervention 維度也要重新對照
   - 實際上等於重做 Phase 1

---

## 整體性問題：Phase 1 vs Phase 2 的時間競爭

可用時間（5/2 → 7/22 口試，~12 週）：

| 預定工作 | 預計時間 |
|---------|---------|
| Phase 2-α 跑（v4 + v5 critic）| 5/3-5/8（~1 週）|
| Phase 2-γ 完整訓練 | 5/10-5/24（~2 週）|
| 寫論文核心章節（第三-六章）| 5/24-7/15（~7 週）|
| 口試準備 | 7/15-7/22（1 週）|

如果插入 v6（SFT 擴大）或 reward 修正：
- 各需 1-2 週 GPU + 分析
- 會壓縮 Phase 2 或論文寫作時間
- → 排擠論文題目核心驗證（Phase 2）

---

## 已完成的 Phase 1 證據（不論是否繼續優化都已成立）

跨 9 次跑、5 個正交 intervention 維度：

| 維度 | 嘗試 | 結果 |
|------|------|------|
| Reward magnitude | exp5c (0.6→0.45) | 未打破 |
| Linear penalty | exp5d (weight=0.10) | 未打破 |
| Penalty + threshold | exp5d2 | 未打破 |
| Superlinear penalty | exp5e (power=2) | 未打破 |
| Action vocabulary | v4 (data-layer) | 部分鬆動但作為裝飾 |
| **SFT scale + purity** | **v5 (12×)** | **鬆動 7.9pp，邊際遞減** |

→ 這 6 個維度的 negative/partial result 已構成完整的 attractor robustness 論證。

---

## 開放的研究問題（未來工作或論文 future work 章節）

1. **Reward landscape 究竟有多大 share 在 dominant attractor？**
   - 透過 reward 修正可以推到多 robust 才打破？
   - 需要 explicit reward shaping 實驗（DAPO/GRPO）

2. **Action space 完全擴充（不只 data-layer）能否打破？**
   - v4 加 data-layer 鬆動但被吸納為裝飾
   - 加 chart_type_mismatch、dual_axis 等更複雜 action 會如何？
   - 需要 freeform manipulator 進一步擴充

3. **更大模型（14B、32B）能否突破 7B 的 modal collapse 傾向？**
   - 文獻有跡象顯示 model size 可延緩 collapse
   - 但需要更多 GPU 資源驗證

---

## 結論：紀錄而非執行

本文件記錄優化的可能方向與遇到的問題，作為**論文 future work 章節**素材。

實際 Phase 1 優化是否繼續執行的決定由使用者根據時間/資源權衡。

**已 push 到 GitHub 的紀錄**：
- v5 訓練數據完整保存於 `experiments/results/exp6sysopt_v5_vl7b_adversarial_seed42_20260502_111558.json`
- v5 LoRA checkpoints 在 server 端（gitignored）
- 可作為 Phase 2-α/γ 的 Critic 來源
