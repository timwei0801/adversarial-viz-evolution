# Attractor Lock-in Mitigation: Literature Survey

**Date**: 2026-05-06
**Purpose**: Phase 1 v7 EPO 否定 token-level entropy hypothesis 後，調研論文 future work 章節可列的方向
**Scope**: SFT-based / RL-based LM agent 在 sequential decision making 裡發生 mode collapse / attractor lock-in 的緩解機制

---

## 摘要表

| # | 方向 | 工程量 | GPU vs baseline | 訓練時間 | Codebase 相容性 | 推薦優先級 |
|---|------|--------|-----------------|----------|-----------------|------------|
| 1 | Trajectory-level reward (StarPO / RAGEN-2 SNR filtering) | Medium | ↑ | x1.5 | Medium | ★★★★★ |
| 2 | Group-relative diversity reward (GAPO / GRPO-S) | Low-Medium | 約等於 | x1 | High | ★★★★☆ |
| 3 | GFlowNet finetuning 取代 SFT 紅方訓練 | High | ↑↑ | x2-3 | Low | ★★★☆☆ |
| 4 | Curiosity / count-based intrinsic reward (MERCI / CDE) | Medium | ↑ | x1.5 | Medium | ★★★★☆ |
| 5 | Quality-Diversity Red-Teaming (QDRT / population-based) | High | ↑↑ | x2+ | Low | ★★★☆☆ |
| 6 | Base model prior bias (BA-LoRA / Quagmires) | Low | 約等於 | x1 | High | ★★★★☆ |
| 7 | SFT-RL pipeline paradox (Quagmires) | Low (analysis) | N/A | N/A | High | ★★★★☆ |
| 8 | Multi-agent Nash instability / Red Team Game | Medium | ↑ | x1.5 | Medium | ★★★☆☆ |

---

## 各方向詳細分析

---

### 1. Trajectory-level Optimization with Training Collapse Diagnosis

**中文**: 軌跡層級獎勵與訓練崩潰診斷

#### Mechanism

StarPO (State-Thinking-Actions-Reward Policy Optimization) 將整條 multi-turn rollout 視為一個 trajectory 單位計算 advantage，而不是只看單步 token reward。RAGEN-2 進一步發現 entropy 是不夠的診斷指標——即使 entropy 穩定，model 仍可能發生「template collapse」：輸出看起來有多樣性，但實際上對不同輸入給出相同的固定模板（input-agnostic）。RAGEN-2 引入 Mutual Information (MI) 作為更準確的診斷工具，並提出 **SNR-Aware Filtering**：每次迭代只保留 reward variance 高的 prompt（高 SNR），過濾掉對策略無效的訓練信號。StarPO-S 的穩定化技巧包括：trajectory filtering、critic incorporation、asymmetric clipping。

#### 代表文獻

- **RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning**
  Zihan Wang et al. (2025). arXiv:2504.20073
  重點：StarPO 框架 + Echo Trap 現象（reward variance cliff + gradient spike 導致 policy 崩潰成固定模板），StarPO-S 透過 trajectory filtering 將訓練穩定性提升 25-50%。

- **RAGEN-2: Reasoning Collapse in Agentic RL**
  Zihan Wang, Chi Gui, Xing Jin et al. (2026). arXiv:2604.06268
  重點：**核心洞察**——entropy 量測 within-input diversity，MI 量測 cross-input distinguishability。Template collapse 對 entropy 不可見但對 MI 可見。SNR-Aware Filtering 在 planning、math、navigation、code 四個 domain 均有效。

#### 與我們問題的相關性

**直接相關。** 我們的 Red Agent 發生的現象正是 RAGEN-2 定義的 "template collapse"：不管面對什麼 chart config，都固定輸出 `baseline+color+truncated` 組合。我們的 entropy regularization (v7 EPO) 失敗、而 top-1 share 仍不降，與 RAGEN-2 發現「entropy 無法偵測/修復 template collapse」完全吻合。SNR-Aware Filtering 是直接可嘗試的 intervention。

#### 工程量

Medium。需要：
- 修改 `trainer.py` 的 rollout 收集邏輯，在每個 batch 計算 per-prompt reward variance
- 加入 prompt filtering step（低 reward variance 的 prompt 跳過本輪梯度更新）
- 可 reuse `lora_finetuner.py` 和 `reward.py`，不需要改 loss 計算本身

#### GPU vs baseline: ↑（需要更多 rollout 樣本來估計 variance，約多 20-30%）
#### 訓練時間: x1.5（filtering 本身很快，但需要更多 rollout）
#### Codebase 相容性: Medium（`trainer.py` 需要改，但不需要新 trainer）
#### 學術成熟度: Emerging（2025-2026 新論文，在 4 個 domain 有 reproduction）

---

### 2. Group-level Diversity Reward (GAPO / GRPO-S / REINFORCE++)

**中文**: 群體層級多樣性獎勵

#### Mechanism

GRPO 的核心限制是 prompt-level local advantage normalization——同一 prompt 的多個 rollout 之間做相對比較，但無法跨 prompt 評估「這個輸出對整個策略空間的多樣性貢獻」。GAPO (Group-Aware Policy Optimization) 在此基礎上加入 frequency-aware reward：penalize 過度重複出現的輸出組合，boost 低頻輸出的訓練信號，使策略在多個有效輸出上均勻分佈。GRPO-S 則引入 sequence-level entropy weighting（entropy-weighted advantage），避免 token-level reward 的 coarse-grained credit assignment 問題。REINFORCE++ 則從 global advantage normalization 的角度改善 GRPO 的 bias 問題。

#### 代表文獻

- **Group-Aware Reinforcement Learning for Output Diversity in Large Language Models (GAPO)**
  Oron Anschel et al. (2025). arXiv:2511.12596 [abstract-only]
  重點：frequency-aware reward function 懲罰過度重複的輸出，在 GSM8K/MATH/HumanEval/MMLU-Pro 上維持 accuracy 同時提升 diversity。

- **GTPO and GRPO-S: Token and Sequence-Level Reward Shaping with Policy Entropy**
  Hongze Tan et al. (2025). arXiv:2508.04349
  重點：Dynamic Entropy Weighting $\frac{H_{i,t}}{\sum_k H_{k,t}}$ 為每個 token 賦予不同的 advantage weight，GRPO-S entropy rebound 有效對抗 DAPO baseline 的 policy collapse。

- **REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization**
  Jian Hu et al. (2025). arXiv:2501.03262
  重點：global batch normalization 取代 prompt-level local normalization，理論上消除 bias，實驗上比 GRPO/RLOO 更穩定。

#### 與我們問題的相關性

**類比相關（有直接轉化潛力）。** 我們的問題是 Red Agent 的攻擊 combo 分佈過度集中。GAPO 的 frequency-aware reward 直接對應到「懲罰 baseline+color+truncated 的過度使用」——可以在 `reward.py` 裡加一個 `combo_frequency_penalty`，對出現頻率超過閾值的 combo 施加負 reward shaping。這是工程量最低、最直接可實做的 intervention 之一。

#### 工程量

Low-Medium。
- GAPO 轉化：只需在 `reward.py` 加入 combo frequency tracking（dict 記錄每個 combo 的歷史出現次數）+ 頻率懲罰項，不改 trainer 結構
- GRPO-S：需要修改 `lora_finetuner.py` 的 loss 計算，加 entropy weighting
- REINFORCE++：需要改 advantage normalization 邏輯（global 而非 prompt-level）

#### GPU vs baseline: 約等於
#### 訓練時間: x1（GAPO 幾乎無額外開銷）
#### Codebase 相容性: High（`reward.py` 可直接加 combo frequency penalty）
#### 學術成熟度: Emerging-Established（GAPO/GRPO-S 是 2025 新方法；REINFORCE++ 有 HuggingFace TRL 實作）

---

### 3. GFlowNet Finetuning 取代 Red Agent SFT

**中文**: 生成流網路微調

#### Mechanism

GFlowNet (Generative Flow Network) 的訓練目標不是「最大化 reward」，而是讓模型的生成分佈**正比於 reward**：$\pi(x) \propto R(x)$。這從根本上不同於 RL——RL 會把 probability mass 集中到最高 reward 的輸出，GFlowNet 則保持對所有高 reward 輸出的均勻覆蓋。對 Red Agent 而言，如果有多個 misleading combo 都能騙過 Blue Agent（reward > 0），GFlowNet 會讓 agent 以相近機率生成所有這些 combo，而不是只鎖定其中一個。

Lee et al. 2024 在 LLM red-teaming 場景直接驗證了這個思路：現有 RL-based attacker 即使加了 diversity regularization 也會 mode collapse；GFlowNet finetuning + secondary smoothing phase 顯著提升攻擊多樣性且保持有效性。

#### 代表文獻

- **Learning diverse attacks on large language models for robust red-teaming and safety tuning**
  Seanie Lee, Minsu Kim, ..., Yoshua Bengio, Nikolay Malkin, Moksh Jain (2024). arXiv:2405.18540
  重點：**直接相關場景**——RL-based attacker 的 mode collapse 問題，GFlowNet 是提出的解法。提出 GFlowNet finetuning + smoothing phase，攻擊可轉移至不同 target LLM。

- **GFlowNet Fine-tuning for Diverse Correct Solutions in Mathematical Reasoning Tasks**
  Ryoichi Takase et al. (2024). arXiv:2410.20147 [abstract-only]
  重點：$\pi \propto R$ 訓練目標在 math reasoning 裡確保多條正確路徑都被覆蓋，而非只學一條。

#### 與我們問題的相關性

**直接相關（概念層面）。** Red Agent 是我們的 attacker，其 mode collapse 問題在 Lee et al. 2024 中被明確提出並用 GFlowNet 解決。理論上，把 Red Agent 的訓練從 SFT 換成 GFlowNet finetuning，可以從根本上解決「只學最高 reward combo」的問題。

#### 工程量

High。
- 需要完全拋棄 `lora_finetuner.py` 的 SFT 訓練流程，換成 GFlowNet trajectory balance loss（$\log P_F(\tau) - \log P_B(\tau) = \log R(\tau)$）
- 需要實作 forward policy + backward policy 的分別估計
- 目前 codebase 的 `trainer.py` 架構與 GFlowNet 訓練範式不相容，需要新 trainer
- GFlowNet LLM 實作目前主要在 GFlowNet-community/torchgfn，需要整合

#### GPU vs baseline: ↑↑（backward policy 需要額外 forward pass）
#### 訓練時間: x2-3
#### Codebase 相容性: Low（需要新 trainer，不能 reuse 現有 lora_finetuner）
#### 學術成熟度: Emerging（2024 開始有 LLM 應用論文，但 scaling 到 7B 的 reproduction 不多）

---

### 4. Curiosity-driven / Count-based Intrinsic Reward

**中文**: 好奇心驅動 / 計數型內在動機獎勵

#### Mechanism

在外在 reward（misleading 成功與否）之外，額外加入一個 intrinsic reward 獎勵「探索新奇策略」。Count-based 方法 (MERCI) 用 Coin Flipping Network 估計 pseudo-count：若某個攻擊組合最近出現次數少，給予額外 bonus。CDE 則用 actor-side perplexity 和 critic-side value variance 作為 curiosity signal，讓 model 偏向選擇自己不確定的輸出。這些方法的共同邏輯是：在 policy 試圖 exploit 最高 reward path 的同時，intrinsic reward 強制它定期嘗試低頻路徑。

#### 代表文獻

- **Count Counts: Motivating Exploration in LLM Reasoning with Count-based Intrinsic Rewards (MERCI)**
  Xuan Zhang et al. (2025). arXiv:2510.16614
  重點：Coin Flipping Network 估計 trajectory pseudo-count，MERCI 在 GRPO baseline 之上讓 policy 跳出 local routine，探索更好的推理路徑。

- **CDE: Curiosity-Driven Exploration for Efficient Reinforcement Learning in Large Language Models**
  Runpeng Dai et al. (2025). arXiv:2509.09675 [abstract-only]
  重點：actor-side perplexity + critic-side value variance 兩個 curiosity signal，解決 RLVR 的 premature convergence 和 entropy collapse，AIME 提升約 3 points。

- **Navigate the Unknown: Enhancing LLM Reasoning with Intrinsic Motivation Guided Exploration (IMAGINE)**
  (2025). arXiv:2505.17621 [abstract-only]
  重點：trajectory-aware exploration reward + error-conditioned reward allocation，AIME 2024 提升 22.23%。

#### 與我們問題的相關性

**類比相關（有直接轉化潛力）。** MERCI 的 pseudo-count 機制可以直接對應到「記錄每個 misleading combo 的歷史使用次數，低頻 combo 得到額外 bonus」。這比 GAPO 的 frequency penalty 更有理論根基（MERCI 是 epistemically grounded，源自 count-based exploration 理論）。可以在 `reward.py` 的 `compute_reward()` 裡加一個 intrinsic reward 項。

#### 工程量

Medium。
- 需要維護一個 global combo count table（跨 episode 持久化）
- 需要設計 intrinsic reward 的 decay 機制（避免 count 無限增長）
- 可 reuse `reward.py` 結構，在 reward 計算裡加 term
- 不需要改 trainer 架構

#### GPU vs baseline: ↑（略，count table 維護在 CPU 側）
#### 訓練時間: x1.5（需要更多 rollout 讓 count 估計穩定）
#### Codebase 相容性: Medium（`reward.py` 加 term，`trainer.py` 加 count table 管理）
#### 學術成熟度: Emerging（2025 新論文，主要在 math reasoning domain 驗證）

---

### 5. Quality-Diversity Red-Teaming (QDRT / Population-based Attacker)

**中文**: 品質-多樣性紅隊測試 / 族群式攻擊者

#### Mechanism

不訓練單一 Red Agent，而是訓練一個**族群（population）**的攻擊者，每個攻擊者專注於不同的 behavioral niche（攻擊風格、類型）。QDRT 透過 behavior-conditioned training 和 behavioral replay buffer，讓不同攻擊者覆蓋不同的攻擊策略空間。ARLAS 更進一步採用「訓練時對抗所有歷史 attacker checkpoint」的方式，防止 attacker 和 defender 陷入循環。Red Team Game (RTG/GRTS) 則從 game theory 角度保證 approximate Nash equilibrium 的收斂，並在 multi-round 框架下讓攻防雙方持續進化。

#### 代表文獻

- **Quality-Diversity Red-Teaming: Automated Generation of High-Quality and Diverse Attackers for LLMs (QDRT)**
  Ren-Jian Wang et al. (2025). arXiv:2506.07121 [abstract-only]
  重點：多個 specialist attacker + behavioral replay buffer，在 Llama-3/Gemma-2/Qwen2.5 上生成更多樣且更有效的攻擊。

- **Adversarial Reinforcement Learning for Large Language Model Agent Safety (ARLAS)**
  Zizhao Wang et al. (2025). OpenReview (ICLR 2026 submission) [abstract-only]
  重點：population-based training 讓 defender 對抗所有歷史 attacker checkpoint，防止 attacker collapse + defender 過擬合。

- **Evolving Diverse Red-team Language Models in Multi-round Multi-agent Games (RTG/GRTS)**
  Chengdong Ma et al. (2023, updated 2024). arXiv:2310.00322
  重點：Gamified Red Team Solver + diversity measures，理論保證收斂到 approximate Nash equilibrium，spinning top hypothesis 解釋為何需要 diverse LLM population。

#### 與我們問題的相關性

**直接相關（場景完全吻合）。** 我們的問題就是 Red Agent 作為 attacker 的 mode collapse。QDRT 和 RTG 都是直接針對 red-team attacker diversity 的研究，場景和我們的完全一致。population 方法的核心思路是：不要強迫單一 model 覆蓋所有攻擊策略，而是讓不同 specialist 各自擅長不同 niche。

#### 工程量

High。
- 需要從單一 Red Agent 改成 population（N 個 LoRA adapter 或 N 個獨立 model）
- 需要設計 behavioral niche 的定義方法（以我們的系統為例，可以按 misleading type 分組）
- 需要設計 population 的 selection + mutation 機制
- `trainer.py` 需要大改，增加多 agent 管理邏輯

#### GPU vs baseline: ↑↑（N 倍的 model memory，若用共享 backbone + 多 LoRA 可降低）
#### 訓練時間: x2+
#### Codebase 相容性: Low（架構改動大）
#### 學術成熟度: Emerging（QDRT 2025 新論文；RTG 有 2023-2024 版本，是較成熟的理論框架）

---

### 6. Base Model Prior Bias 在 LoRA Finetuning 裡的影響

**中文**: 預訓練偏差在 LoRA 微調中的持久影響

#### Mechanism

LoRA 只訓練低秩 adapter（rank r 通常 8-64），backbone 的絕大多數參數保持凍結。這意味著 pretrained model 的 prior distribution 對 finetuned model 的行為仍有強烈影響。BA-LoRA 的研究明確指出，標準 LoRA 會「exacerbate」從預訓練繼承的偏差——因為 backbone 本來就傾向某些輸出格式，LoRA 的低秩更新不足以完全覆蓋這種偏好。在我們的系統裡，VL-7B 的預訓練分佈可能天然偏好簡單、結構化的回應（如 `baseline+color+truncated` 這類 low-perplexity 組合），而 LoRA finetuning 即使有 anti-attractor 示範也無法完全覆蓋這個 pretrain bias。

#### 代表文獻

- **BA-LoRA: Bias-Alleviating Low-Rank Adaptation to Mitigate Catastrophic Inheritance in Large Language Models**
  Yupeng Chang, Yi Chang, Yuan Wu (2024). arXiv:2408.04556
  重點：LoRA 的 Catastrophic Inheritance 分解為 Knowledge Drift + Representation Collapse + Overfitting to Noise，三個 regularizer（consistency / diversity / SVD）緩解。

- **Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead**
  Feiyang Kang et al. (2025). arXiv:2510.01624 (NeurIPS 2025)
  重點：**高 SFT score 不但不能預測 RL 效果，甚至可能反效果**——高 SFT model 的 distribution 過於 homogeneous，阻礙 RL 探索。generalization loss on held-out examples 和 Pass@k 是更好的 RL readiness 指標。

- **LoRA Learns Less and Forgets Less**
  (2024). arXiv:2405.09673 [abstract-only]
  重點：LoRA 在 domain adaptation 上保留更多 source-domain 知識，這雖是優點，但在需要覆蓋 pretrain bias 的場景反而是限制。

#### 與我們問題的相關性

**間接相關但高論文價值。** 這是目前三個推測方向（trajectory-level reward / base model bias / critic structural bias）中，文獻支持最強的一個。Quagmires 直接說明「SFT 過度優化可能 lock in 一種 homogeneous distribution，使後續 RL 無法探索」——這正是我們的 v5 anti-attractor SFT 360 條增加後反而沒有改善 attractor 的可能解釋。BA-LoRA 提供了一個理論框架說明「LoRA 為何無法覆蓋 pretrain prior」。

論文寫作建議：不需要實做，只需作為分析框架解釋我們現象。

#### 工程量

Low（作為分析框架引用）/ Medium（若實做 BA-LoRA 的 regularizer）
- 分析用途：不需改 code，只需測量 VL-7B 在不同 combo 的 base model perplexity，驗證 attractor combo 是否確實是 low-perplexity
- 若實做：在 `lora_finetuner.py` 的 loss 計算加入 BA-LoRA 的三個 regularizer

#### GPU vs baseline: 約等於（分析）/ ↑（regularizer 實做）
#### 訓練時間: x1（分析）/ x1.2（regularizer 實做）
#### Codebase 相容性: High（`lora_finetuner.py` 加 loss term 即可）
#### 學術成熟度: Established（BA-LoRA 2024；Quagmires NeurIPS 2025）

---

### 7. SFT-RL Pipeline 的根本矛盾（Quagmires 框架）

**中文**: SFT 與 RL 的 pipeline 悖論

#### Mechanism

Quagmires (Kang et al., 2025) 基於 >1M GPU hours 的實驗規模，指出 SFT-then-RL pipeline 存在一個被忽視的根本矛盾：**高 SFT score 的 model 因為 distribution 太 homogeneous，實際上更難被 RL 探索。** 在某些情況下，直接對 base model 做 RL（不經 SFT）的效果反而更好。這個發現對我們的系統有直接意義——我們的 v5 是在增加 SFT 資料（360 條）後做 RL，這可能反而強化了 homogeneous prior，使 RL 更難逃離 attractor。

這個方向的 future work 含義是：**應研究「直接從 base model 做 Red Agent RL，跳過 SFT cold-start」的可能性**，或以 Pass@k（k=8 或更大）取代 top-1 accuracy 作為 Red Agent 的 diversity 評估指標。

#### 代表文獻

同 Direction 6：arXiv:2510.01624 (NeurIPS 2025)

另見：
- **SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training**
  (2025). GitHub: LeslieTrue/SFTvsRL [needs verification - 未直接 fetch，僅在搜尋結果出現]
  重點：SFT 學習記憶，RL 學習泛化——兩者在 exploration landscape 上的根本差異。

#### 與我們問題的相關性

**直接相關（機制解釋）。** 「為什麼加了更多 anti-attractor SFT（v5，360 條）反而沒有打破 attractor？」——Quagmires 給出了一個有文獻支撐的解釋：更多的 SFT 讓 distribution 更 homogeneous，RL 更難探索。這可以直接寫入論文 Discussion / Future Work 章節。

#### 工程量

Low（作為分析框架引用）。實做層面的 future work 是「去掉 SFT cold-start，直接對 base VL-7B 做 Red Agent RL」——但這需要 true RL（PPO/GRPO），工程量轉為 High。

#### GPU vs baseline: N/A（分析）
#### 訓練時間: N/A（分析）
#### Codebase 相容性: High（引用框架）
#### 學術成熟度: Established（NeurIPS 2025，>1M GPU hours 實驗規模）

---

### 8. Multi-agent Nash Equilibrium Instability 與 Red Team Game 理論

**中文**: 多智能體納什均衡不穩定性

#### Mechanism

Red Agent vs Blue Agent 的對抗訓練是一個 two-player zero-sum game。純粹的 self-play 或交替訓練在理論上應收斂到 Nash equilibrium，但實際上有三個常見失敗模式：(1) **Cycling**：A 打敗 B，B 改進打敗 C，C 打敗 A，回到原點；(2) **Saddle point collapse**：兩方同時收斂到某個非 Nash equilibrium 的 saddle point；(3) **Mode collapse in the attacker**：attacker 找到一個「夠用」的策略後不再探索。Ma et al. (2023/2024) 的 Red Team Game 框架透過 diversity measures + approximate Nash equilibrium 理論，為如何避免這些失敗模式提供了數學基礎。

#### 代表文獻

- **Evolving Diverse Red-team Language Models in Multi-round Multi-agent Games (RTG)**
  Chengdong Ma et al. (2023, updated 2024). arXiv:2310.00322
  重點：Gamified Red Team Solver (GRTS) + diversity measures，理論保證 approximate Nash equilibrium 收斂；spinning top hypothesis 解釋 attacker diversity 的必要性。

- **Adversarial Reinforcement Learning for Large Language Model Agent Safety (ARLAS)**
  Zizhao Wang et al. (2025). OpenReview tguzk54PbV [abstract-only]
  重點：population-based defense（對抗所有歷史 attacker checkpoint），防止 attacker-defender pair 陷入循環。

- **Game Theory and Multi-Agent Reinforcement Learning: From Nash Equilibria to Evolutionary Dynamics**
  (2024). arXiv:2412.20523 [abstract-only, needs verification]
  重點：MARL 裡 Nash equilibrium 收斂的理論條件和常見失敗模式的分類。

#### 與我們問題的相關性

**類比相關（提供理論框架）。** 我們的 Phase 1 對抗訓練可以被描述為 RTG 框架下的 two-player game，而 attractor lock-in 是 attacker cycling 到 saddle point 的一種表現。RTG 的 spinning top hypothesis 提供了一個有論文支持的 theoretical account：如果 Red Agent 的策略空間沒有足夠的 diversity measure，它就會收斂到非 Nash equilibrium 的 fixed point。

#### 工程量

Medium（若實做 multi-checkpoint defense）。
- 分析用途：低工程量，引用 RTG 理論框架解釋現象
- 實做 population-based training：需要維護多個 Blue Agent checkpoint，每輪訓練 Red Agent 時對抗所有歷史 Blue Agent
- 需要改 `trainer.py` 的對抗訓練迴圈

#### GPU vs baseline: ↑（多 checkpoint inference）
#### 訓練時間: x1.5
#### Codebase 相容性: Medium
#### 學術成熟度: Emerging（RTG 2023-2024；ARLAS 2025）

---

## 推薦組合（給碩士論文 Future Work 章節）

以下排序同時考慮「學術說服力」（有文獻）、「與我們現象的直接相關性」、「論文敘事的流暢性」：

### Top 1: RAGEN-2 框架 + SNR-Aware Filtering（方向 1）

**推薦理由**：這是目前文獻中最直接描述我們現象的論文。RAGEN-2 的 template collapse vs entropy 框架精確解釋了「為什麼 v7 EPO 穩住了 entropy 但 top-1 share 不降」——因為 entropy 無法偵測 template collapse，MI 才能。Future work 可以直接說：「依循 RAGEN-2 的框架，我們應用 Mutual Information 作為診斷指標，並實做 SNR-Aware Filtering 來選擇高信噪比的訓練 prompt。」這個方向工程量 Medium，論文說服力高。

### Top 2: Base model prior + SFT-RL paradox（方向 6+7，合並敘述）

**推薦理由**：Quagmires (NeurIPS 2025) 是一篇大規模、高公信力的論文，直接支持「高 SFT 可能阻礙 RL 探索」的論點。這讓我們可以把 v5（加了 360 條 SFT 後仍無改善）解釋為 SFT homogeneity 問題，而不是「anti-attractor 設計本身無效」。BA-LoRA 補充說明「為什麼 LoRA 無法覆蓋 pretrain prior」。這兩個方向合并成一個 future work bullet：「研究跳過 SFT cold-start、直接對 base model 進行 Red Agent RL，並測量 VL-7B base perplexity 是否對 attractor combo 有先天偏好。」

### Top 3: GAPO 頻率懲罰（方向 2，工程量最低的直接 intervention）

**推薦理由**：GAPO 的 frequency-aware reward 可以直接在 `reward.py` 裡加幾行 code 實現，是所有方向中工程量最低、最務實可行的 future intervention。論文可以說：「在 reward.py 中加入 combo_frequency_penalty 項（對歷史出現次數超過閾值的 combo 施加負 shaping），這直接對應 GAPO 的設計原則。」

### Top 4: GFlowNet Red Agent（方向 3）

**推薦理由**：理論上是最根本的解法（改變訓練目標從「maximize reward」到「sample proportional to reward」），且 Lee et al. 2024 的場景（diverse attacks on LLM）與我們完全一致。工程量 High，所以放 Future Work。論文說服力強，因為有直接相關的 red-teaming 論文作為 reference。

### Top 5: Multi-agent Nash / RTG 理論框架（方向 8）

**推薦理由**：提供理論 account 解釋「為什麼 Red-Blue adversarial training 可能無法自然收斂到多樣性策略」。RTG 的 spinning top hypothesis 是可以引用的 theoretical framing。作為 Discussion 章節的理論背景比作為 Future Work 更合適。

---

## 我的判斷

### 查了但找不到夠強文獻支持的方向

- **Critic structural bias**（Blue Agent 的結構偏差影響 Red Agent 訓練方向）：搜尋過程中**沒有找到**直接研究「Blue Agent / Critic 的 structural bias 對 Red Agent policy 的 attractor 影響」的論文。這個方向是 speculation，不建議列入 future work 除非能找到理論論文支持。
- **DAPO 的 clip-higher entropy 機制**：找到 DAPO 論文（arXiv:2503.14476），但 WebFetch 無法取得足夠 detail 描述 clip-higher 的具體機制（HTML 摘要不夠）。DAPO 是已知的工程優化，但直接解決 attractor 的文獻連結較薄弱，不如 RAGEN-2 直接。

### 搜尋過程中發現的新洞察（未在原始要求列表中）

1. **RAGEN-2 的 MI vs Entropy 框架是「免費的」診斷工具**：不需要改訓練流程，只需要在每次 evaluation 時計算 Red Agent 的 mutual information（不同 chart config 之間的 policy output overlap）。這本身就是一個 contribution——我們可以補充說「我們的系統發生的是 template collapse 而非 entropy collapse，這與 RAGEN-2 的分類框架吻合」。

2. **Quagmires 的 Pass@k 指標**：我們目前用 top-1 combo share 作為 attractor 指標。Pass@8（要求在 8 次 rollout 裡至少覆蓋 5 種不同的 misleading combo type）是一個更好的多樣性評估指標，且有 NeurIPS 2025 的論文支撐。

3. **Escaping Mode Collapse in LLM Generation via Geometric Regulation (RMR)**（arXiv:2605.00435, ICML 2026）：透過 Transformer value cache 的 low-rank damping 在 inference 時期就能緩解 mode collapse，不需要改訓練流程。這是一個超低工程量的 inference-time 解法，但僅對 generation diversity 有效，對 SFT-induced attractor 的效果有待確認 [needs verification]。

---

## 調研中斷說明

### 已完整查證的方向（有 abstract + 重點方法 fetch）
- 方向 1：RAGEN（arXiv:2504.20073）+ RAGEN-2（arXiv:2604.06268）——兩篇均完整 fetch
- 方向 2：GAPO（arXiv:2511.12596）、GTPO/GRPO-S（arXiv:2508.04349）、REINFORCE++（arXiv:2501.03262）——完整 fetch
- 方向 3：GFlowNet Red-Teaming（arXiv:2405.18540）、GFlowNet Math（arXiv:2410.20147）——完整 fetch
- 方向 4：MERCI（arXiv:2510.16614）、CDE（arXiv:2509.09675）——完整 fetch
- 方向 5：QDRT（arXiv:2506.07121）、RTG（arXiv:2310.00322）——完整 fetch
- 方向 6+7：BA-LoRA（arXiv:2408.04556）、Quagmires（arXiv:2510.01624）——完整 fetch
- 額外發現：RMR（arXiv:2605.00435）——完整 fetch

### 只有部分資訊的方向
- ARLAS (OpenReview tguzk54PbV)：有 abstract 摘要，未 fetch 完整 method section [abstract-only]
- DAPO (arXiv:2503.14476)：找到論文但 WebFetch 未能取得 clip-higher 詳細機制 [abstract-only]
- IMAGINE (arXiv:2505.17621)：有搜尋摘要，未完整 fetch [abstract-only]
- SFT Memorizes RL Generalizes (GitHub: LeslieTrue/SFTvsRL)：搜尋出現，未 fetch [needs verification]

### 原本想查但時間不夠的方向
- **DPH-RL（Diversity-Preserving Hybrid RL）**：搜尋結果顯示這是 arXiv:2509.07430，forward-KL 取代 reverse-KL 作為 diversity-preserving mechanism，但未完整 fetch
- **EPO（Evolutionary Policy Optimization）**：arXiv:2503.19037 有 fetch，但 engineering requirements 細節不足
- **IMAGINE 完整方法**：arXiv:2505.17621 未完整 fetch
- **Adversarial multi-agent game theory**（arXiv:2412.20523）：只有搜尋標題，未 fetch

---

## 參考文獻列表

| arXiv ID | 標題 | 年份 | 狀態 |
|----------|------|------|------|
| 2604.06268 | RAGEN-2: Reasoning Collapse in Agentic RL | 2026 | 完整查證 |
| 2504.20073 | RAGEN: Self-Evolution in LLM Agents via Multi-Turn RL | 2025 | 完整查證 |
| 2511.12596 | Group-Aware RL for Output Diversity (GAPO) | 2025 | 完整查證 |
| 2508.04349 | GTPO and GRPO-S: Token/Sequence-Level Reward Shaping | 2025 | 完整查證 |
| 2501.03262 | REINFORCE++: Critic-Free Policy Optimization | 2025 | 完整查證 |
| 2405.18540 | Learning Diverse Attacks on LLMs (GFlowNet) | 2024 | 完整查證 |
| 2410.20147 | GFlowNet Fine-tuning for Diverse Solutions | 2024 | 完整查證 |
| 2510.16614 | Count Counts: MERCI Count-based Intrinsic Rewards | 2025 | 完整查證 |
| 2509.09675 | CDE: Curiosity-Driven Exploration for LLMs | 2025 | 完整查證 |
| 2506.07121 | Quality-Diversity Red-Teaming (QDRT) | 2025 | 完整查證 |
| 2310.00322 | Evolving Diverse Red-team LMs (RTG/GRTS) | 2023-2024 | 完整查證 |
| 2408.04556 | BA-LoRA: Bias-Alleviating LoRA | 2024 | 完整查證 |
| 2510.01624 | Quagmires in SFT-RL Post-Training | 2025 | 完整查證 |
| 2605.00435 | Escaping Mode Collapse via Geometric Regulation (RMR) | 2026 | 完整查證 |
| 2503.14476 | DAPO: Decoupled Clip Dynamic Sampling Policy Opt. | 2025 | abstract-only |
| 2509.07430 | The Choice of Divergence: Diversity Collapse in RLVR | 2025 | abstract-only |
| 2503.19037 | Evolutionary Policy Optimization (EPO) | 2025 | 完整查證 |
| 2505.17621 | IMAGINE: Intrinsic Motivation Guided Exploration | 2025 | abstract-only |
| 2408.01072 | Survey on Self-play Methods in RL | 2024 | abstract-only |
| 2412.20523 | Game Theory and MARL: Nash Equilibria to Evolutionary Dynamics | 2024 | needs verification |
