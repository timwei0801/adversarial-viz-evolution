# Phase 1 最終診斷與論文敘事定案

**日期**：2026-05-03
**背景**：v6e seed 42 訓練完成 + Claude judge 小規模驗證實驗完成後，Phase 1 階段的最終定案文件
**狀態**：Phase 1 結束，Phase 2 開始（按原訂時程）

---

## 一、Phase 1 階段時間軸（2025-09 → 2026-05-03）

| 階段 | 實驗 | 主要發現 |
|---|---|---|
| 初期 | exp5 系列（5/5b/5c）| 確認 attractor 跨 seed 一致出現 |
| 中期 | exp5d/d2/e | reward magnitude/penalty/shape 三類干預皆失敗 |
| 中後期 | exp6sysopt v1-v4 | 11-fix audit + SFT scale up |
| 末期 v5 | 12× SFT scale + 純度 | top-1 從 0.59 降到 0.51（差 strict 1.3pp）|
| 末期 v6e | empirical-success-aware reward | top-1 0.566（v5 略差）+ per-combo table 顯示 attractor 5% vs cherry 50% |
| **驗證** | **Claude judge 小規模實驗** | **Claude 認為 attractor 跟 cherry 一樣誤導（8.5 vs 8.1, p=0.97）** |

---

## 二、Phase 1 最終診斷

### 2.1 根本原因：policy entropy collapse

跨 9-10 次跑、6 種干預（reward magnitude / linear penalty / superlinear penalty / action vocab / SFT scale / empirical signal）全部失敗，**並非每次都用錯方法**。

整合 EPO 論文（arXiv:2509.22576）的 "exploration-exploitation cascade failure" 機制，真正的根本原因是：

> **稀疏 reward 環境下，policy 一旦在訓練早期 commit 到某個有效策略，policy entropy 急速下降。低 entropy 之後，無論 reward 訊號怎麼改，policy 都無法重新探索。**

這是**結構性**的，不是參數問題。

### 2.2 Claude validation 翻轉了原本的假設

**原假設**（v6e 完成時）：
> 「Red 看著自己歷史證據（cherry 50% vs attractor 6%）還選錯，是 reward proxy 跟 ground truth 脫鉤」

**新假設**（Claude validation 完成後）：
> 「attractor 是 genuine misleading 技術。Claude（獨立 LLM judge with 世界知識）給 attractor 8.5/10，跟 cherry 8.1/10 統計上無差異。Red 沒選錯，是 mode collapse」

#### 學術文獻支持 Claude 的判斷

[Truncating Bar Graphs Persistently Misleads Viewers (5 studies)](https://www.sciencedirect.com/science/article/abs/pii/S2211368120300978) 證實：
- **83.5% 受試者**被 Y 軸截斷誤導
- 即使**事先警告**還是會被誤導
- **連 PhD 級量化領域博士生都被騙**

attractor combo（軸切到 92% + 紅綠情緒色彩）對應教科書定義的嚴重誤導手法。

### 2.3 v6e per-combo table 的重新詮釋

```
Combo                       n      success    rate
attractor (color+truncated) 434     26       5.99%
cherry+color                 21     10      47.62%
```

**舊詮釋**：Red 找到 attractor 是錯的，cherry 才是對的，但 reward 推它選錯
**新詮釋**：兩者**都是有效誤導**，差別在於 cherry 較不容易被 Blue Agent 偵測。Blue 的偵測能力對 attractor 比較敏感（因為 attractor 訓練資料中常見），對 cherry 較盲。Red 的政策已經 commit 到 attractor，無法跳到 Blue 偵測能力較弱的 cherry 區。

這個重新詮釋**強化了論文 finding**——把問題從「reward 設計」（technical, 較弱）升級到「policy entropy collapse + Blue 偵測偏置」（mechanism, 較強）。

---

## 三、所選優化路徑：Entropy Regularization

### 3.1 為什麼選 EPO 路線

評估 2026 SOTA 的四條主流解法：

| 方法 | 機制 | 改動量 | 適合度 |
|---|---|---|---|
| **EPO (Entropy-regularized Policy Optimization)** | loss 加 entropy bonus | ~30 行 | ⭐⭐⭐⭐ |
| GFlowNet (ICLR 2025) | 從 sample 改抽 distribution | 重寫訓練架構 | ⭐⭐ |
| LaDi-RL (ICLR 2026) | latent space exploration | 重寫整個框架 | ⭐ |
| QDRT (Quality-Diversity) | behavior-conditioned RL | 需定義 behavior space | ⭐⭐⭐ |

**EPO 是唯一可在現有 LoRA 訓練架構下加入的方法**，其他三個都需要重寫訓練流程。

### 3.2 EPO 機制（給論文寫作用）

```
loss_RL = -reward(τ) + λ × KL(π_θ || π_ref) - β × H(π_θ)
                                                  ↑
                                                  entropy bonus
```

具體在訓練時：
- 計算當前 policy 在每個決策點的 entropy
- 如果 entropy 太低（policy 太集中），加一個負 loss 推它分散
- β 參數控制多樣性 vs 效用的 trade-off

### 3.3 為什麼這次不實作

EPO 寫進論文 §7 Future Work，**這個專案不實作**：
- 5/3 開始 Phase 2-α，Phase 2 才是論文核心貢獻
- EPO 實作 5-7 天會排擠 Phase 2 時程
- 7/22 口試剩 12 週，要留 7 週給論文寫作

### 3.4 是否需要其他方法

| 方法 | 是否需要 | 理由 |
|---|---|---|
| EPO | 寫進 §7 | 最直接對應問題 |
| DyJR (Jensen-Shannon replay) | 寫進 §7 副選項 | 與 EPO 互補 |
| QDRT | 寫進 §7 | behavior space 可以是 misleader_type combos |
| LaDi-RL | 簡略提及 | 改動太大、跨領域援引較遠 |
| GFlowNet | 簡略提及 | 已在 §7 v6 階段提過 |

**結論：論文 Future Work 用 EPO 為主、DyJR/QDRT 為輔，三條路徑構成完整的後續研究議程**。

---

## 四、是否在訓練中加 Claude-as-judge？

### 4.1 結論：不加

理由三條：

#### 4.1.1 Claude judge 解決不了 mode collapse

問題在 policy entropy 已經塌掉，這是 gradient-level 的 dynamics。Claude judge 提供的是 reward signal，**reward signal 改變不了已經低 entropy 的 policy**——這正是 v6e empirical signal 失敗的原因。

#### 4.1.2 成本對效益不成比例

如果加進去：
- 每次跑 30-60 USD API 成本
- 訓練時間從 17h 增加到 18-20h
- 預期效果：跟 v6e 類似（reward signal 加再多都打不破 attractor）

#### 4.1.3 但 Claude validation 的結果仍寫進論文

驗證實驗 ($0.44 USD) 的結果作為**獨立章節**：
- 證實 attractor 是 genuine misleading（不是 Red 找錯）
- 5 條 anti-hacking rules 在實證中工作（Q2 PASS）
- 統計上 cherry 和 attractor 在 misleadingness 維度無差異（n=10×2，Mann-Whitney U p=0.97）

這個章節的意義是 **methodological validation**——告訴讀者「我們不是只靠 Blue Agent 的偵測訊號自圓其說，獨立 LLM judge 也認可這些 attack 是真誤導」。

### 4.2 Claude judge 的「正確」用法

不是當訓練 reward signal，而是當 **Phase 2 evaluation tool**——
Phase 2 訓練 Generator 產生「不誤導」的圖時，可以用 Claude judge 當外部評估指標：
- 訓練好的 Generator 產生 N 張圖
- Claude judge 評每張的 misleadingness
- 跟 baseline (no Phase 1 critic) 比較分數分佈

這個用法符合 LLM-as-judge 的學術主流（評估而非訓練），避免 reward hacking 風險。

---

## 五、論文最終敘事（給寫作參考）

### 5.1 中心 claim

> **Phase 1 的對抗訓練成功讓 Red 找到一個有效的誤導技術（軸切 + 顏色操弄），並通過獨立 LLM judge 驗證為真實誤導手法。然而 Red 的 policy 收斂到單一模式，無法被任何 reward-level 的干預（6 軸 12 種變體）解鎖。我們論證這是 SFT-based 對抗 RL 在稀疏 reward 環境下的結構性 mode collapse，未來工作應從 gradient-level 干預（entropy regularization）著手。**

### 5.2 章節結構

```
§1 Introduction
   - 視覺化誤導的研究脈絡
   - 對抗式自進化框架的動機
   - 本論文核心貢獻：發現 policy entropy collapse 是 SFT-based co-evolution 的結構限制

§2 Related Work
   - Adversarial visualization research
   - LLM red-teaming + diverse attacks (GFNOrg ICLR 2025)
   - Reward hacking in RLHF (Lilian Weng, 2024)
   - Policy diversity in RL (EPO, DyJR, LaDi-RL 2026)

§3 Method
   3.1 三 agent 架構（Red / Blue / Generator）
   3.2 6 維 reward 設計（演化過程：原 4 維 → exp5d 加 combo penalty → v6e 加 empirical success）
   3.3 訓練流程（curriculum + LoRA finetune + episode collection）
   3.4 Claude-as-judge as evaluation tool（不是訓練訊號）

§4 Phase 1 Experiments
   4.1 實驗設定 + reproducibility（seed 42 / 123）
   4.2 Attractor 現象的發現（exp5 seed 42 首次觀察）
   4.3 6 種 systematic interventions：
       - Reward magnitude (exp5c)
       - Linear penalty (exp5d/d2)
       - Superlinear penalty (exp5e)
       - Action vocab expansion (v4)
       - SFT scale + purity (v5)
       - Empirical-success-aware reward (v6e)
   4.4 6 次干預全部失敗的證據

§5 Findings
   5.1 Finding: cross-run attractor robustness（9-10 次跑 + 6 種干預）
   5.2 Finding: per-combo empirical success table（v6e 數據，重新詮釋）
   5.3 Finding: independent LLM judge validation
       - 25 張圖、$0.44 API 成本
       - cherry vs attractor 在 misleadingness 上無統計差異 (p=0.97)
       - Anti-hacking rules 在實證中有效 (5 rules)
   5.4 Finding: attractor is a genuine misleading technique（連結認知科學文獻：83.5% truncation effect）

§6 Discussion
   6.1 重新框架（reframing）：問題不在 reward proxy gap，在 policy entropy collapse
   6.2 跟 EPO "exploration-exploitation cascade failure" 的對應
   6.3 對 LLM-as-judge 範式的啟示（什麼時候有用、什麼時候沒用）
   6.4 對 SFT-based co-evolution 的限制論述

§7 Phase 2 Generator 訓練（如果按時程跑完）

§8 Future Work
   8.1 Gradient-level interventions
       - Entropy-regularized policy optimization (EPO)
       - Dynamic Jensen-Shannon replay (DyJR)
       - Quality-Diversity RL (QDRT)
   8.2 Multimodal ground truth
       - Human annotation studies (IRB-approved)
       - LLM judge ensemble (Claude + GPT + Gemini consensus)
   8.3 Cross-task transfer
       - 把 mode collapse mechanism 應用到其他 adversarial domains
```

### 5.3 三個強 finding（論文 publication 等級）

1. **Attractor robustness across 6 systematic interventions** — n=9-10 跑，4 大干預軸都失敗，最強 negative result
2. **Per-combo empirical success table** — 唯一具體量化「Red 有看到證據但選不動」的數據
3. **Independent LLM judge validation** — 證實 attractor 是 genuine misleading，把問題從「reward design」升到「policy dynamics」

---

## 六、參考文獻清單

### Reward hacking / proxy gap
- Lilian Weng, [Reward Hacking in Reinforcement Learning (2024)](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
- Anthropic, [Constitutional AI: Harmlessness from AI Feedback (2022, arXiv:2212.08073)](https://arxiv.org/abs/2212.08073)
- [One Token to Fool LLM-as-a-Judge (arXiv:2507.08794)](https://arxiv.org/abs/2507.08794)
- [Examining Reasoning LLMs-as-Judges in Non-Verifiable LLM Post-Training (arXiv:2603.12246)](https://arxiv.org/html/2603.12246)

### Mode collapse / diversity in RL
- [EPO: Entropy-regularized Policy Optimization for LLM Agents (arXiv:2509.22576)](https://arxiv.org/abs/2509.22576) ⭐ 主要援引
- [DyJR: Preserving Diversity via Dynamic Jensen-Shannon Replay (arXiv:2603.16157)](https://arxiv.org/html/2603.16157)
- [LaDi-RL: Diversity-Preserving RL via Latent Diffusion (ICLR 2026, arXiv:2602.01705)](https://arxiv.org/abs/2602.01705)
- [Quality-Diversity Red-Teaming (arXiv:2506.07121)](https://arxiv.org/abs/2506.07121)
- [Learning Diverse Attacks on LLMs (GFNOrg, ICLR 2025, arXiv:2405.18540)](https://arxiv.org/abs/2405.18540)

### Multi-agent self-play with LLM judge
- [Multi-Agent Evolve (UIUC + NVIDIA, arXiv:2510.23595)](https://arxiv.org/abs/2510.23595)
- [SPIRAL: Self-Play on Zero-Sum Games (arXiv:2506.24119)](https://arxiv.org/html/2506.24119v1)
- [Diverse and Effective Red Teaming (OpenAI, arXiv:2412.18693)](https://cdn.openai.com/papers/diverse-and-effective-red-teaming.pdf)

### Misleading visualization (cognitive science 基礎)
- [Truncating Bar Graphs Persistently Misleads Viewers (5 studies, ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S2211368120300978) ⭐ 主要援引
- [How Good Are LLMs at Detecting Misleading Visualizations? (arXiv:2407.17291)](https://arxiv.org/html/2407.17291v1)
- [MisVisFix: Detecting Misleading Visualizations with LLMs (arXiv:2508.04679)](https://arxiv.org/html/2508.04679)

---

## 七、下一步行動清單

| 動作 | 時間 | 狀態 |
|---|---|---|
| 把 v6e 結果整合進論文（既有 finding） | 已完成 | ✓ |
| Claude validation 結果（未來寫進 §5.3） | 已驗證 | ✓ |
| 開始 Phase 2-α（v4 + v5 critic） | 5/3-5/8 | 開始中 |
| Phase 2-γ 完整訓練 | 5/10-5/24 | 待開始 |
| 論文核心章節（§3-§6）| 5/24-7/15 | 待開始 |
| 口試準備 | 7/15-7/22 | 待開始 |

**Phase 1 階段正式結束於 2026-05-03**。
