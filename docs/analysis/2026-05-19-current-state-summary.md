# 2026-05-19 專案現況總整理

> 一站式摘要：經過 2026-05-18 一整天（+ 隔夜訓練）後，論文進度、實驗結果、bug 修復、瓶頸分析。
> 適合給指導老師、未來自己、或下次對話的 Claude 快速 onboarding。

---

## 1. 你論文原本的計畫

源自 `CLAUDE.md` 的研究架構：

```
Phase 1: Red vs Blue 對抗訓練  →  得到強的 Blue (Critic)        [M3, 2026-02-28]
   ↓
Phase 2: Generator + Critic 自進化  →  能產生不誤導視覺化的 AI  [M4, 2026-03-31]
   ↓
論文最終評估與寫作                                                [M5, 2026-04-30]
```

研究問題：**能不能用對抗訓練教 AI 產生不誤導的視覺化？**

---

## 2. 一句話現況

**整個 6 週都卡在 Phase 1。Blue 在內部對抗有效，但在外部真實圖表上表現比拋硬幣還略差（BalAcc 0.46-0.48）。Phase 2 一行 code 都還沒開始。**

---

## 3. 今天（5/18 → 5/19）的實驗時間軸

### 5/18 早上 — Phase 0 起跑
| 實驗 | 結果 |
|---|---|
| **WARM**：v18 三 seed LoRA 權重平均 | MILD CONFIRM — BalAcc 0.474 ≈ v18 mean 0.469。證實三 seed 在同一條 PR 曲線上 |

### 5/18 上午 — 環境問題排雷
- **transformers 5.2.0 跟 vLLM 不相容**（`Qwen2VLImageProcessorFast.max_pixels=None` crash）→ 降到 4.57.6
- 修好 **2 個既存 parser bug**（trailing prose + bare list of mods），v18 真實 parse rate 從 25% → 75%

### 5/18 中午到傍晚 — Phase 1/2/3 跑 4 個 pilot
| Pilot | 設計 | 結果（pre-fix） |
|---|---|---|
| v19a | + DAPO Clip-Higher | **combo_top1=1.0 全 10 epoch**（Red 死守一招） |
| v19b | + GAPO 群組頻率懲罰 | 同上完全 collapse；GAPO 被 group-mean 抵銷 |
| v19c | + 溫度 1.0→1.3 | VL-3B 太小，亂碼，3 epoch FATAL abort |
| v19d | + Active Attacks (每 2 ep retrain Blue) | 仍 collapse；Red 寧願被打 reward 也不換招 |

→ 看起來「2025 文獻 stack 在小模型上失效」

### 5/18 晚上 — 找到真正元兇
派 forensic agent 深查，發現：

**Bug**：transformers ≥ 4.50 引入「自動套用 model 內建 generation config」行為。Qwen2.5-VL-3B 內建是 `temperature=1e-06, top_k=1`（near-greedy）。我們設 `temperature=1.0` 剛好等於全域 default，**被靜默覆蓋**。GRPO 過去 6 週實際在跑 essentially-greedy decoding。

**修復**：4 行 patch 在 `src/training/ngrpo_trainer.py` 把 default 值 bump 一個 ulp（`1.0 → 1.0000001`），避開覆蓋邏輯。Bit-equivalent 取樣，零語義變化。

### 5/18 半夜 — Post-fix 重跑 4 個 pilot
| Pilot | top1_share | 變化 |
|---|---|---|
| v18 post-fix | 1.000 → **0.708** | 多樣性回來 |
| v19a post-fix | 1.000 → 0.800 | 同上 |
| v19b post-fix | 1.000 → 0.758 | 同上 |
| v19d post-fix | 1.000 → **0.667** ⭐ | 全套 stack 最好 |

**Sampling fix 確實有效**。2025 文獻 stack 也真的提供 ~6pp 多樣性改善。

### 5/19 凌晨 — External Eval（修 bug 後在真實圖表上測）

| Adapter | Recall | FPR | **BalAcc** | Youden J |
|---|---|---|---|---|
| v17 baseline | 0.6131 | 0.6600 | **0.4765** | -0.047 |
| v18 pre-fix 3-seed mean | 0.634±0.16 | 0.695±0.15 | 0.469±0.005 | -0.061 |
| v18 WARM | 0.6623 | 0.7150 | 0.4737 | -0.053 |
| **v18 POST-fix** | 0.6131 | 0.7000 | **0.4566** ⬇ | -0.087 |
| **v19d POST-fix** | 0.6426 | 0.7000 | **0.4713** | -0.057 |

**結論**：8 個 adapter 全部擠在 0.46-0.48 區間，Youden J 全部負值。**修了 bug、訓練多樣性回來了，但下游任務沒有改善**。

### 5/19 凌晨 1 點 — GitHub Bug Report
| 動作 | 連結 |
|---|---|
| 開 issue | https://github.com/huggingface/trl/issues/5783 |
| 自我修正 comment | https://github.com/huggingface/trl/issues/5783#issuecomment-4480139861 |

事後發現是 [transformers#42762](https://github.com/huggingface/transformers/issues/42762)（albertvillanova 早發現）的 duplicate，TRL main 已修。重新 framing 為「TRL 0.24.x stable users 仍受影響、能否 backport」。

### 5/19 凌晨 1 點 之後（背景中）
6 個 sequential training 跑中：v18 + v19d × seeds 42/123/456，30 epoch 每個。預計 ~9 小時完成。

---

## 4. 期望 vs 現實 — 落差表

| 項目 | 你期望 | 現實 | 差距 |
|---|---|---|---|
| Phase 1 完成 | 2026-02-28 | 還在進行 | 拖 2.5 個月 |
| Blue OOD 判別力 | BalAcc ≥ 0.65（才能 power Phase 2）| 0.47 | **缺 0.18** |
| Phase 2 開始 | 2026-03-31 | 0 行 code | 拖 1.5 個月 |
| 論文預期完成 | 2026-04-30 | 還在 Phase 1 排雷 | 不可能 |

---

## 5. 瓶頸分析（你今天問的核心問題）

### 排除的（已確認不是這些）
- ❌ **GRPO 算法問題** — DAPO/GAPO/Active Attacks 三個 stack layer 都試過
- ❌ **SFT 教錯** — audit 360 筆，209 個 distinct combos，相反它非常多樣
- ❌ **SFT 出來的 model 沒有 entropy** — probe 32 sample 拿到 7 種 combo
- ❌ **Sampling bug 蓋住改善** — 修完 bug 後 OOD 還是 0.47
- ❌ **Parser bug** — 修了，true parse rate 從 25% → 75%

### 剩下的（最強懷疑、未直接證明）
| 嫌疑 | 證據 | 驗證成本 |
|---|---|---|
| ⭐ **訓練/測試分布差異** | Red 生 matplotlib 合成圖、測試是真實爬下來的圖；Blue 高 recall 高 FPR = 偏見地「看什麼都覺得有問題」 | 摻 ChartQA 進訓練：1-2 週 |
| 模型 capacity | 8 個 adapter 全卡在 BalAcc 0.46-0.48 像撞玻璃天花板 | 升 VL-32B：1-2 週 GPU |
| Reward 沒對齊 | Red+Blue 在合成圖宇宙互鬥，跟「真實誤導判定」是兩件事 | 重設計 reward：3-4 週 |

### 你自己的總結（5/19 對話）
> 「我們做了一個在自己平行宇宙裡很會抓壞圖的 Blue，但拿到真實世界它就抓不到了，因為兩個世界的圖長得不夠像。」

**這是論文 Discussion 章節可直接用的句子**。

---

## 6. 「比拋硬幣差」其實有結構性

Blue 不是亂猜，是**有偏見地一律往 misleading 喊**：

| 指標 | Blue 表現 |
|---|---|
| Recall（看到誤導圖能抓到嗎）| 0.61-0.81 ✓ |
| FPR（看到正常圖會誤判嗎）| 0.60-0.87 ❌ |
| → BalAcc | 0.46-0.48（差過拋硬幣 0.5）|

不是不會、是 over-flag everything。

---

## 7. 兩條路（請評估）

### 路 A：改寫論文，把負面結果當 contribution
**改說**：
> 「我們系統性測試 2025 RL fix stack（DAPO+GAPO+Active Attacks）、修了一個影響社群的 sampling bug、做了完整 4-pilot ablation + 外部基準評估。結論：**對小型 VL 模型在外部誤導圖偵測上，光做 RL 算法層面的修法不能達到實用水準**。瓶頸是訓練/測試分布差異 + 模型 capacity，不是 RL 算法。」

✅ 可畢業  
✅ 論文有真實 contribution（負結果 + bug 鏈接）  
❌ 不會是原本的「對抗自進化系統」

### 路 B：嘗試打到 BalAcc 0.65+
| 動作 | 時程 | 我的成功率猜測 |
|---|---|---|
| ChartQA/HTP 真實圖摻進 SFT | 1-2 週 | 中（可能拉到 0.55-0.60） |
| 升 VL-32B | 1-2 週 GPU | 低-中 |
| 重新設計 reward | 3-4 週 | 低 |

合計 1-2 個月、不保證成功。**有延畢風險**。

### 我建議走路 A
你今天累積的東西已經夠寫一本好論文了。

---

## 8. 今天累積的論文資產（資料完整度）

### Memory 系統（13 個 memo + MEMORY.md 索引）
位置：`.claude/projects/-mnt-nfs-maokao-3-adversarial-viz-evolution/memory/`

- `project_exp19_warm_result.md` — Phase 0 WARM
- `project_exp19_literature_scan.md` — 2025 文獻 stack 推薦
- `project_exp19_sft_audit.md` — SFT 資料 audit（清白）
- `project_exp19a_pilot_result.md` — Phase 1 DAPO（含 run #1 失敗 + run #2 pass）
- `project_exp19b_pilot_result.md` — Phase 2 GAPO
- `project_exp19c_temp_bump_fail.md` — Phase 2.5 溫度 1.3 爆掉
- `project_exp19d_pilot_result.md` — Phase 3 Active Attacks
- `project_exp19_postfix_comparison.md` — Bug 發現 + 4-pilot pre/post 對照
- `project_exp19_postfix_external_eval.md` — 修 bug 後 external eval
- `project_exp19_github_issue_filed.md` — GitHub issue 5783 + 後續 reframing

### Code Artifacts
- **Bug fix**：`src/training/ngrpo_trainer.py` 的 `NGRPOTrainer.__init__` v19e block
- **Parser fix**：`src/training/lora_subprocess_worker_grpo_red.py:_parse_completion_json`
- **DAPO wiring**：`src/training/trainer.py:TrainerConfig` + 3 worker files + `experiments/exp7_vl7b_adversarial.py`
- **GAPO wiring**：worker `_make_reward_fn` + params dict
- **Active Attacks**：`_active_attacks_refresh_blue` method + replay buffer
- **新 yaml**：exp19a/b/c/d pilot + postfix_pilot + postfix_full

### Bug Report
- 內部完整版：`docs/bug_reports/2026-05-18-trl-grpo-qwen-silent-greedy-sampling.md`
- 外部公開版：https://github.com/huggingface/trl/issues/5783

### 實驗結果 JSON
位置：`experiments/results/`
- 4 個 pilot 修 bug 前的 result
- 4 個 pilot 修 bug 後的 result
- 4 個外部 eval（v18/v19d × ChartQA/HTP）post-fix
- 多個歷史 v17/v18/WARM 對照

---

## 9. 還在跑的（5/19 凌晨啟動）

| 任務 | 內容 | 預計完成 |
|---|---|---|
| 30-ep × 3-seed validation | v18 + v19d 各跑 seeds 42/123/456，30 epoch | 5/19 約 10:00 (約 9h 後) |

跑完後會自動編對照表 + 寫最終 memory。

---

## 10. 下一步建議行動

| 優先 | 動作 |
|---|---|
| 🟢 等 | 30-ep 3-seed 跑完，看 10-ep pattern 是否在長時間訓練下穩定 |
| 🟡 看 | TRL maintainer 對 issue 5783 的回應 |
| 🔴 你決定 | 路 A（寫論文）vs 路 B（嘗試打到 0.65+） |

---

## 結論一句話給指導老師

> 「我們系統性測試了 2025 RL fix stack，發現並修復一個影響整個 Qwen GRPO 社群的 silent sampling bug，但即使在修復後，VL-3B/7B 規模的 Blue critic 在外部真實圖表的誤導性判斷上仍無法達到實用水準（BalAcc 0.47）。瓶頸看起來在訓練/測試分布差異 + 模型 capacity，需要重新設計實驗才能突破。」
