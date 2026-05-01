# Phase 2 執行策略

**建立日期**：2026-05-01
**對應論文章節**：§3.7 (Phase 2 設計)、§5.X (Phase 2 結果)、§6.X (討論)
**狀態**：策略已定，等 v5 完成後執行

---

## 背景

Phase 1 跑了 8 次完整實驗（exp5b/c/d/d2/e + exp6sysopt v1-v4），確認 attractor robustness 是
SFT-based 對抗共演化的結構性現象。v5 是 Phase 1 的最後一次嘗試（anti-attractor SFT injection 360 條）。

不論 v5 結果如何，**論文題目「對抗式自進化視覺化系統」要求 Phase 2 必須有實證資料**。

---

## 核心策略：α + γ 雙跑漸進式

### 為什麼不只走 α 或直接 γ

| 考量 | α only | α + γ | γ only |
|------|--------|-------|--------|
| 時間成本 | 3-5 天 | ~3 週 | ~3 週 |
| 失敗風險 | 低 | 低-中 | 中-高 |
| H4 驗證強度 | 部分 | 完整 | 完整 |
| 論文題目「自進化」名實相符 | 弱 | 強 | 強 |
| 失敗時論文損失 | 小 | 小（α 兜底） | 大（無對照） |

→ **α + γ 雙跑** 風險最低、學術價值最高。

### 12 週時程的 buffer

口試 7/22，今天 5/1，扣寫作期間實驗可用 ~4 週（5/1-5/24）：
- α 開發+跑：5/4-5/8（5 天）
- γ 開發+跑：5/10-5/24（2 週）
- 寫論文：5/24-7/15（7 週）
- 口試準備：7/15-7/22（1 週）

→ 時程充裕，γ 風險可控。

---

## α 與 γ 的定義

### Phase 2-α：Critic-guided refinement（無訓練）

**機制**：
```
for dataset in test_set:
    chart_v0 = Generator.generate_initial(dataset)
    for iteration in range(max_iter):
        critique = Blue.evaluate(chart, image, data)  # Phase 1 trained Blue
        if critique.is_good: break
        chart = Generator.refine(chart, critique)     # 規則式 refine
    score = RewardCalculator.compute_6dim(chart)
```

**目的**：證明 Phase 1 訓練的 Blue 作為 Critic **有實際引導效用**。

**對比**：
- 有 Critic：上述流程
- 無 Critic：直接 `Generator.generate_initial()`，無 refinement

**輸出**：50-100 個資料集兩組分數對比。

### Phase 2-γ：Generator RL training（完整自進化）

**機制**：
```
for epoch in range(N):
    for dataset in batch:
        chart = Generator.generate(dataset)              # LoRA-augmented forward
        reward = RewardCalculator.compute_6dim(chart)    # 6 dim, Blue + 5 rules
    Generator_LoRA.finetune(episodes, rewards)           # SFT or PPO
```

**目的**：證明 Generator 可以**透過 Critic 反饋持續進化**。

**對比**：
- 訓練前 Generator vs 訓練後 Generator → 同樣 50-100 dataset 比品質
- 跨 epoch 學習曲線

**輸出**：訓練收斂曲線 + 最終 Generator 改善幅度。

---

## α/γ 共用元件設計

α 是 γ 的子集 — 設計時 90% 元件共用：

| 元件 | α 使用 | γ 使用 | 共用？ |
|------|--------|--------|--------|
| Generator-Critic 連接 | ✓ | ✓ | ✅ |
| Blue checkpoint 載入 | ✓ | ✓ | ✅ |
| 6 維度 RewardCalculator | ✓ | ✓ | ✅ |
| 測試資料集 | ✓ | ✓ | ✅ |
| 圖表渲染 + 評分 | ✓ | ✓ | ✅ |
| Episode collector | 簡化版 | 完整版 | 部分共用 |
| LoRA training loop | ✗ | ✓ | γ 獨有 |
| Multi-iteration refinement | ✓ | 可選 | α 獨有 |

→ α 跑通後，γ 只需加 LoRA training loop 部分。

---

## v4 Blue vs v5 Blue：Critic Coverage Gap

### 已知限制（Phase 2 一定會遇到）

不論用 v4 或 v5 的 Blue，都會有 **Critic Coverage Gap**：
- Blue 對 attractor combo 偵測準（佔 Phase 1 訓練的 60%+ 樣本）
- Blue 對 cherry/outlier 偵測中等（v5 注入後改善）
- Blue 對 13 種「Red 從沒攻擊過」的類型幾乎不會偵測
- → Generator 學完只會避免 **Blue 看得見** 的攻擊

### 對論文的意義

**這是 finding 不是 bug**：

> **Finding (新)**：Critic-guided generation 的能力上限受限於 Critic 本身的 Coverage。
> Phase 1 的 attractor robustness 透過 Phase 2 表現為「Generator 的 blind spot inheritance」。
> 這是對抗式自進化系統設計時必須考慮的結構性議題。

---

## 執行順序

```
階段 1 (5/1-5/3) — v5 跑著、Phase 2 開發
  ├─ Mac: agent team 寫 α + γ code
  ├─ Mac: 寫測試資料集
  ├─ Mac: smoke test
  └─ Push to server

階段 2 (5/3-5/4) — v5 完成、Phase 2-α 用 v4 Blue 跑通
  └─ Server: 用 v4 Blue 跑 α 50-100 dataset

階段 3 (5/4-5/5) — α 用 v5 Blue 重跑
  └─ Server: 用 v5 Blue 跑 α (主結果)

階段 4 (5/6-5/8) — α 結果分析

階段 5 (5/10-5/20) — γ 訓練
  ├─ Server: γ 用 v5 Blue 訓練 30 epoch
  └─ Mac: 結果分析

階段 6 (5/24+) — 開始寫論文核心章節
```

---

## 對論文章節的影響

### §1.2.2 假設修正
- H4 拆成兩個子假設：
  - H4a (α)：Critic-guided generation 在 6 維度品質評分上顯著優於 baseline
  - H4b (γ)：Generator LoRA 訓練後的視覺化品質持續提升

### §3.7 Phase 2 設計
- 補完 α/γ 兩個機制的詳細說明
- 寫明 Critic Coverage Gap 的設計考量

### §5.X Phase 2 結果
- α 結果：兩組對比 + 6 維度分項
- γ 結果：訓練曲線 + 最終對比 + 跨 Critic 對比 (v4 vs v5)

### §6.X 討論
- Critic Coverage Gap 與 Phase 1 attractor 的因果連結
- 系統性建議：訓練 Critic 時要主動覆蓋 blind spot
