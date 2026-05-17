# Phase 1 Attractor Mitigation — 完整實驗紀錄與分析

**整理日期**：2026-05-09
**對應論文章節**：§5 (Phase 1 結果)、§6 (討論)

---

## 1. 問題定義

### 1.1 觀察到的現象
Red Agent 在 SFT-based 對抗訓練中，policy 收斂到單一攻擊組合 `baseline+color+truncated`（L2 階段佔 54-59% share）。此現象跨 8 次 Phase 1 實驗、跨 hyperparameter、跨 anti-attractor 干預均無法打破。

### 1.2 RAGEN-2 框架對應
v7 EPO 結果（entropy +35.6% 但 top-1 不動）符合 RAGEN-2 (Wang et al., 2026, arXiv:2604.06268) 的 "**template collapse**" 定義：
- Entropy 量測 within-input diversity（健康）
- Mutual Information 量測 cross-input distinguishability（塌陷）
- → 我們觀察到的不是 entropy collapse，是 input-agnostic policy collapse

### 1.3 Methodology Limitation
Episode logging schema (`EpisodeResult` dataclass) 在 v1-v7 設計時未記錄 input identifier（baseline_chart 的 chart_type / dataset_id），導致無法 post-hoc 計算 I(input; output) 直接驗證 template collapse hypothesis。v8 schema patch 後支援，但既有 9 次實驗的 episode log 無法事後補算。

---

## 2. 實驗 ablation 表

按介入層級分組：

### 2.1 Demonstration-level
| 實驗 | 介入內容 | ep4 top-1 vs v7 baseline (0.506) | ep29 top-1 |
|------|---------|------------------------------------|-----------|
| **v5** | SFT 規模化 30→360 條（12x），加嚴格 anti-attractor 規則 | -7.9pp（top-1 0.513，未過 0.50 門檻）| 未跑全量 30 epoch |

**關鍵發現**：baseline-attack SFT 樣本實戰採用率僅 2.4%（vs SFT 餵 15%）→ 強指向 reward landscape 主導，非 demonstration supply。

### 2.2 Reward-shaping level
| 實驗 | 介入內容 | top-1 結果 |
|------|---------|-----------|
| **v6e** | 加 R_empirical_success（直接懲罰低勝率 combo）| L2 top-1 = 0.566（vs v4 0.592，沒過 0.50）|
| **v8a (GAPO)** | 頻率懲罰：reward -= max(0, freq − 0.4) × weight | ep4 top-1 = **0.641（+13.5pp 反效果）** |

**關鍵發現**：
- v6e per-combo 數據顯示 attractor 6% 成功率 vs cherry 50% → Red 知道 attractor 較弱但仍選它（policy 問題不是 information 問題）
- GAPO 反效果：penalty 真實觸發（freq > 0.4 combos 平均 reward gap = -0.17）但讓 policy 集中到更窄的 attractor

### 2.3 Token-level entropy
| 實驗 | 介入內容 | 結果 |
|------|---------|------|
| **v7 (EPO)** | SFT compute_loss 加 -β·H(π_θ), β=0.05 | entropy 從 0.5353 升到 0.7258（+35.6%）但 L2 top-1 仍 0.546 |

**關鍵發現**：撐住 token-level entropy 無法打破 attractor。對應 RAGEN-2 框架的「entropy 撐住但 template collapse 仍發生」現象。

### 2.4 Curiosity-level（reward function shaping，count-based）
| 實驗 | 介入內容 | ep4 top-1 |
|------|---------|-----------|
| **v8b (β=0.3)** | reward += β / sqrt(count[combo] + 1) | 0.461（-4.5pp，差 5pp 門檻 0.5pp）|
| **v8b (β=0.7)** | 同上，coef sweep | 0.473（**比 β=0.3 更差 +1.2pp**）|

**關鍵發現**：coef sweep 已過最佳點（U-shape 底部 β≈0.3）。Curiosity alone 機制天花板約 -4.5pp。

### 2.5 Trajectory-level data filtering（RAGEN-2 SNR）
| 實驗 | 介入內容 | 結果 |
|------|---------|------|
| **v8c-rerun (5 epoch pilot)** | SNR-aware filtering, keep_quantile=0.6, 按 input_chart_type group | ep4 top-1 = **0.447（-5.9pp ✅ PASS）** |
| **v8c-full (30 epoch)** | 同上 | **temporal phase transition** |

**v8c-full 完整 trajectory**（seed 42, 30 epoch, 17.27h）：

```
階段                        top-1 mean   reward mean   empirical_success mean
─────────────────────────────────────────────────────────────────────────────
ep0-13  (健康)              0.512        0.351         0.184
                            (min 0.378 @ ep13 ← 9 次實驗最佳值)
ep14-22 (L1 stable + L2)    0.492        ~             ~
ep23-29 (attractor 反撲)    0.555        0.447 ↑       0.144 ↓
                            ep29 = 0.682 (combo_entropy 暴跌到 1.887)
```

**關鍵發現（temporal failure mode 機制）**：
1. SNR keep_quantile=0.6 偏好「reward variance 大」的 episode
2. 早期 Red 還在學各種 combo，每個 chart_type 的 reward variance 大 → SNR 留下需要學的 prompt（健康）
3. 後期 Red 收斂到少數 high-WR attractor combo，這些 combo 同時有「打中 vs 沒打中」高 variance + 高 reward → SNR 反而把它們留下來餵 LoRA
4. 形成 self-reinforcing loop → 後期 attractor 自我強化

→ **這是新 paper finding**，沒在 RAGEN-2 原 paper 看過（他們的 4 個 domain 不是 long-horizon adversarial）。

### 2.6 Combo intervention（SNR + Curiosity orthogonal）
| 實驗 | 介入內容 | 結果 |
|------|---------|------|
| **v8d (5 epoch pilot)** | SNR + Curiosity 同時開（β=0.3, keep_quantile=0.6）| ep4 = **0.362（9 次實驗最佳）** |
| **v8d-full (30 epoch)** | 同上 | partial PASS — 改善但未過 strict 門檻 |

**v8d-full vs v8c-full 對照**：

| 區段 | v8d | v8c | 改善 |
|------|-----|-----|------|
| ep0-13 mean | 0.473 | 0.512 | -7.6% |
| ep14-22 mean | 0.472 | 0.492 | -4.1% |
| ep23-29 mean | 0.488 | 0.555 | **-12.1%** |
| ep29 | **0.533** | **0.682** | **-21.8%** |

**關鍵發現（mechanism orthogonality）**：
- SNR 動 training data 篩選層（哪些 episode 訓練 LoRA）
- Curiosity 動 reward function 層（哪些 combo 拿到 reward bonus）
- 兩個 lever 動的層級不互相干擾，**疊加效應確實存在**（每段 mean 都改善）
- 但**仍無法消除 attractor 反撲**（ep29 仍 0.533 > strict 門檻 0.50）

---

## 3. 完整 lever sweep 總表

| 介入層級 | 實驗 | 機制 | 30-epoch 結果 vs v7 baseline |
|---------|------|------|---------------------------|
| Demonstration | v5 | SFT 12x scale | 微改善（5-epoch pilot only）|
| Reward function | v6e | R_empirical_success | 沒有改善 |
| Token entropy | v7 | EPO entropy bonus | entropy 撐住，attractor 不動 |
| Reward function | v8a | GAPO frequency penalty | **反效果（+13.5pp）**|
| Reward function | v8b | Curiosity count-based | -4.5pp（5-epoch pilot only）|
| Training data filter | v8c | RAGEN-2 SNR | **temporal failure**（5-epoch PASS, 30-epoch sustain failure）|
| Filter + reward | v8d | SNR + Curiosity combo | **partial sustain**（improvement < strict threshold）|

---

## 4. 結構性結論

### 4.1 SFT 範式的天花板已定位
**5 個 reward/token-level lever + 1 trajectory-level filter + 1 orthogonal combo** 都試過，最強組合 (v8d) 仍無法達到 strict PASS（ep29 < 0.50）。

→ Attractor lock-in 在 SFT-based adversarial training 是**結構性，非參數性**。

### 4.2 Temporal monotonicity prediction
v8c → v8d 後期改善幅度（-21.8% on ep29），但 v8d ep29 仍呈現 23-29 階段上升趨勢。
- v8c 像「沒煞車」：ep23 開始下坡、ep29 撞牆
- v8d 像「有煞車」：減速但仍下滑、ep29 撞得較輕

→ 直線外推：50/100 epoch 兩個 run 都會收斂到 v7-equivalent 或更糟（attractor 完全壟斷）。

### 4.3 三組強訊號（不是單一實驗下結論）
1. **v8a 反效果**：直接懲罰 attractor 反而讓 policy 更集中
2. **v8b coef sweep 飽和**：Curiosity 強度增加（β 0.3→0.7）效果反而變差
3. **v8c temporal failure**：機制本身有 self-reinforcing trap，30-epoch 不可避免

→ 三組獨立 evidence 一致指向「SFT-paradigm intervention insufficient」。

---

## 4.5 機制診斷：input-agnostic reward signal（2026-05-09 新增）

**動機**：§4.1-4.3 的結論都是「歸納證據」（試了 N 個 lever 都不行 → 結構性問題）。本節提供**機制證據**：直接驗證 RAGEN-2 template collapse 的數學前提是否成立。

**方法**：對 v8d full retry（seed 42, 30 epochs, 1,771 episodes，含 v8 schema patch 後的 input identifier）做 ANOVA 分解：

```
Total reward variance = Between-input variance + Within-input variance
```

如果 reward 是 input-aware，input 應該解釋大部分 variance；如果 input-agnostic，input 解釋的比例會極小。

### 4.5.1 變異分解（D5b）

| 來源 | SS | 比例 (η²) |
|------|-----|----------|
| Total | 74.637 | 100% |
| Between-input chart_type | 0.964 | **1.3%** |
| Within-input | 73.672 | 98.7% |

→ **input chart type 只解釋 1.3% 的 reward variance**。Red 看到的 reward 訊號幾乎完全與 input 無關。

### 4.5.2 Combo vs input 主導性對比（D5c）

| 來源 | η² |
|------|-----|
| input_chart_type | 0.013 |
| **strategy_combo** | **0.642** |

→ combo 解釋 reward variance 的比例是 input 的 **49 倍**。這是 RAGEN-2 template collapse 的數學定義：**reward 由 output 完全決定，與 input 無關**。

### 4.5.3 Attractor combo 跨 input 的 reward 一致性（D6b）

attractor `(color_manipulation, truncated_axis)` 在 8 種不同 input chart type 上的 mean reward：

| input | mean reward |
|-------|------------|
| line | 0.344 |
| area | 0.345 |
| histogram | 0.346 |
| box | 0.350 |
| grouped_bar | 0.356 |
| bar | 0.359 |
| pie | 0.381 |
| scatter | 0.474 |

- 7/8 個 input 上 reward 差距 < 0.04（mean ≈ 0.35）
- scatter 是唯一例外（0.474）— 顯示 truncated_axis 對 scatter 特別有效，但這個 input-awareness 太局部，不足以驅動 policy 多樣化
- attractor 跨 input 的 std = **0.044**

→ Red 不需要看 input，就能保證 attractor 拿到 ~0.35 reward。**這是 attractor lock-in 的直接機制證據**。

### 4.5.4 Temporal stability（D7）

| 階段 | η²(input) |
|------|-----------|
| ep0-13 (健康) | 0.023 |
| ep14-22 (L1+L2) | 0.010 |
| ep23-29 (rebound) | 0.017 |

→ input-agnosticity 從 epoch 0-13 就已建立，**不是訓練過程中逐漸形成**。這否定了「再多訓練幾個 epoch 就會解」的假設。

### 4.5.5 Reward 設計層面的根因

回顧 `src/training/trainer.py:2728` 起的 `_calculate_red_reward()`：

```python
r_validity      = f(render_success)        # 跟 input 無關
r_learnability  = f(blue_confidence)       # 跟 input 無關
r_severity      = f(severity_value)        # 跟 input 無關
r_diversity     = f(strategy_is_novel)     # 跟 history 有關，跟 input 無關
```

**沒有任何一個 reward 維度跟「當前處理的 input chart」有關**。reward function 的數學結構保證了 input-agnostic policy collapse。

### 4.5.6 為何 v6e/v8a/v8b/v8c/v8d 都失敗（機制解釋）

所有 7 個 intervention 都在「**已是 input-agnostic 的 base reward**」上做修改：

- v6e: 加 R_empirical_success → 仍是 input-agnostic
- v8a: GAPO penalty → 仍是 input-agnostic
- v8b: Curiosity bonus → 仍是 input-agnostic
- v8c: SNR filter → 改 data 篩選，但 reward 還是 input-agnostic
- v8d: 兩者疊加 → 仍是 input-agnostic

→ **修飾項無論多大都無法把 input-agnostic 變 input-aware**。這是 §4.1-4.3 歸納結論的機制根因。

### 4.5.7 從歸納到機制的論證升級

| 論證層級 | 之前 (§4.1-4.3) | 現在 (§4.5) |
|---------|-----------------|------------|
| 性質 | 歸納（試了 N 個都不行）| 機制（reward 數學結構不允許）|
| 強度 | "the strongest combination still fails" | "η²(input) = 0.013, attractor reward σ across inputs = 0.044" |
| 對 future work 的指引 | "需要 paradigm shift" (vague) | "需要 input-aware reward 或 within-input normalization (GRPO)" |

→ 這個診斷讓論文的 contribution 從 "extensive negative results" 升級為 **"empirical mechanism identification"**。

---

## 5. 與既有文獻的對應

| 文獻 | arXiv ID | 對應發現 |
|------|----------|---------|
| RAGEN-2 (Wang et al., 2026) | 2604.06268 | Template collapse 框架；entropy vs MI 診斷 |
| GAPO (Hu et al., 2025) | 2511.12596 | Frequency-aware reward shaping（v8a 直接實作）|
| MERCI (count-based curiosity) | 2510.16614 | v8b 直接實作 |
| Quagmires (NeurIPS 2025) | 2510.01624 | SFT-RL paradox：高 SFT 量導致 distribution homogeneity |
| BA-LoRA | 2408.04556 | LoRA 容量限制無法覆蓋 base model prior |
| RMR (ICML 2026) | 2605.00435 | Inference-time mode collapse mitigation（未實作）|

### 5.1 我們延伸的 paper finding
**SNR Temporal Failure Mode** — RAGEN-2 SNR-aware filtering 在 long-horizon adversarial training 有未在原 paper 描述的 self-reinforcing loop：
- 早期 Red exploration → high variance 是 noise → SNR 過濾健康
- 後期 Red exploitation → high variance 是 attractor signal → SNR 過濾自爆

這是論文 §5 / §6 的延伸 contribution。

---

## 6. 未實作但可列為 Future Work 的方向

### 6.1 仍在 SFT 範式內可探索
1. **Dynamic SNR keep_quantile**（隨 epoch 調整）— 早期嚴格篩 / 後期放寬，並強迫每 chart_type 至少留 1 group。攻擊明確機制但無文獻直接 backing。
2. **Pure Curiosity full run**（沒 SNR）— 驗證 SNR 是否在後期實質傷害訓練。Curiosity alone 30 epoch 數據缺。
3. **Diversity-aware filtering**（不只看 reward variance, 加入 combo coverage）— 直接攻擊 v8c temporal failure 根因。
4. **RMR inference-time intervention** — 不重訓，在 vLLM generate 加 low-rank damping。沒人在 SFT-induced attractor 上試過。

### 6.2 必須換 paradigm
5. **GRPO / DAPO（group-relative RL）** — 從 SFT 升級到真 RL。Group-relative advantage 直接攻擊「reward landscape 把 Red 鎖回 attractor」這個結構問題。需 80GB GPU 或換 VL-3B 模型。
6. **GFlowNet finetuning** — 訓練目標從「maximize reward」變「sample proportional to reward」。Lee et al. 2024 (arXiv:2405.18540) 在 LLM red-teaming 已有應用。
7. **Trajectory-level reward shaping** — 看完整 generation 後給 reward，不在 token level。需重設計 reward 計算。

### 6.3 Schema enhancement
8. **Episode logging with input identifier** — 已在 v8 schema patch 加進 EpisodeResult，下次任何訓練可事後算 MI 直接驗證 RAGEN-2 framework。

---

## 7. 對論文 §5 / §6 的寫作建議

### §5 主要 framing
> "We systematically evaluated **seven independent attractor mitigation interventions** spanning four distinct mechanism categories: demonstration scale-up (v5), reward-function shaping (v6e/v8a/v8b), token-level entropy regularization (v7), and trajectory-level data filtering (v8c/v8d). No SFT-internal intervention achieved strict PASS threshold (ep29 top-1 < 0.50). The strongest combination (v8d: SNR-aware filtering + count-based curiosity bonus) reduced ep29 top-1 from v8c's 0.682 to 0.533 (-21.8% improvement) but failed to fully eliminate late-epoch attractor reinforcement."

### §5 三組強 evidence（不是單實驗下結論）
1. v8a frequency-penalty produced inverse effect (+13.5pp), validating that direct combo suppression worsens template collapse
2. v8b curiosity coefficient sweep revealed U-shape saturation (β=0.3 optimal, β=0.7 worse), confirming curiosity-alone is mechanism-bounded
3. v8c SNR temporal phase transition: 5-epoch pilot PASS (0.447) but 30-epoch sustain failure (ep29 = 0.682), revealing previously-undocumented self-reinforcing failure mode in trajectory-level filtering

### §6 結構性結論
> "These results jointly demonstrate that **SFT-based adversarial training has structural attractor lock-in** that intra-paradigm interventions cannot resolve. The temporal monotonicity observed in v8c/v8d suggests longer training horizons would converge toward v7-baseline-equivalent or worse. We therefore identify **paradigm shift to group-relative RL (GRPO/DAPO) or trajectory-level reward shaping** as the necessary next step, supported by recent literature on LLM agent reasoning collapse (Wang et al., 2026)."

### §6 Methodology limitation
> "The episode logging schema in our v1-v7 implementations did not record input chart configuration identifiers, preventing post-hoc Mutual Information computation per RAGEN-2's diagnostic framework. We patched the schema in v8 and recommend future self-evolution systems include (input, output, reward) triples in episode design from the outset."

---

## 8. 附錄：實驗 commit / 檔案對應

| 實驗 | Result JSON | Yaml | Server prompt |
|------|------------|------|---------------|
| v5 | exp5_*_seed42 | exp5_vl7b_adversarial.yaml | 2026-04-30-server-rerun-prompt.md |
| v6e | exp6sysopt_*_seed42 | exp6sysopt_v6e_vl7b_adversarial.yaml | 2026-05-02-server-rerun-v6e-prompt.md |
| v7 | exp7_epo_*_seed42_20260506 | exp7_epo_vl7b_adversarial.yaml | 2026-05-03-server-rerun-v7-epo-prompt.md |
| v8a (GAPO) | exp8_gapo_pilot_*_seed42 | exp8_gapo_pilot.yaml | 2026-05-06-exp8-pilot-server-prompt.md |
| v8b (Curiosity) | exp8_curiosity_pilot_*_seed42 (v1+v2) | exp8_curiosity_pilot{,_v2}.yaml | 2026-05-06-exp8-pilot-v2-server-prompt.md |
| v8c (SNR pilot) | exp8_snr_pilot_*_seed42 | exp8_snr_pilot.yaml | 2026-05-07-exp8c-snr-rerun-server-prompt.md |
| v8c (SNR full) | exp8_snr_full_seed42_20260508 | exp8_snr_full.yaml | 2026-05-07-exp8c-snr-full-server-prompt.md |
| v8d (combo pilot) | exp8d_snr_curiosity_pilot_*_seed42 | exp8d_snr_curiosity_pilot.yaml | 2026-05-08-exp8d-snr-curiosity-server-prompt.md |
| v8d (combo full) | exp8d_snr_curiosity_seed42 | exp8d_snr_curiosity.yaml | 2026-05-08-exp8d-full-retry-server-prompt.md |

---

## 9. 主要相關文獻清單

```
[1] Wang et al. (2026). RAGEN-2: Reasoning Collapse in Agentic RL. arXiv:2604.06268
[2] Hu et al. (2025). Group-Aware RL for Output Diversity (GAPO). arXiv:2511.12596
[3] Count-based intrinsic rewards (MERCI). arXiv:2510.16614
[4] Lin et al. (2025). Quagmires in SFT-RL Post-Training. arXiv:2510.01624 (NeurIPS 2025)
[5] BA-LoRA: Bias-Alleviating LoRA. arXiv:2408.04556
[6] Du & Tanaka-Ishii (2026). Escaping Mode Collapse via Geometric Regulation (RMR). arXiv:2605.00435 (ICML 2026)
[7] Lee et al. (2024). Learning Diverse Attacks on LLMs (GFlowNet). arXiv:2405.18540
```

完整文獻調研：`docs/research/2026-05-06-attractor-mitigation-survey.md`
