# 圖 2-2 對抗訓練穩定性問題的解決方案分類 — GPT/AI 生圖 Prompt

> 用途：取代 `figures/fig2-2.png`，風格比照圖 2-1（扁平化、白底、卡片式）。
> 內容對應論文 2.2.5 節「對抗訓練的穩定性與平衡問題」，標出本研究採用的方案。
> ⚠️ 生完逐字檢查中文/專有名詞。

---

## 中文版 Prompt

```
請畫一張學術論文用的「對抗訓練穩定性解決方案分類圖」，扁平化設計（flat design）、白底、繁體中文＋英文專有名詞，橫向約 16:9，適合放進碩士論文。

最上方一個深色圓角橫條當總標題列：「對抗訓練的穩定性挑戰：一方過強 → 另一方失去學習訊號 → 訓練停滯/崩潰」。
其下並排 5 張等寬的解法卡片，每張有彩色標題列 + 淺色內容區 + 底部小標籤標出「代表方法」：

卡片1（藍）可學習性獎勵 Learnability Reward：獎勵落在防禦方能力邊界（偵測率 40–60%）的攻擊；代表：AZR、R-Zero
卡片2（橘）優先虛擬自我對弈 PFSP：從歷史對手庫按優先權重抽樣對手，避免過擬合單一對手；代表：AlphaStar League、Offline FSP
卡片3（綠）品質-多樣性搜索 Quality-Diversity：以 MAP-Elites 在「攻擊類型×複雜度」空間同時最佳化有效性與多樣性，避免策略崩潰；代表：Rainbow Teaming、RainbowPlus
卡片4（紫）弱攻擊方啟動 DERT：多目標獎勵相乘 + Few-shot 相似度錨點，讓弱 Red 初期仍有學習訊號；代表：OpenAI (Beutel et al.)
卡片5（青）後見經驗回放 HER：把「失敗於目標 A 的軌跡」重標記為「目標 B 的成功示範」，解決無成功案例問題；代表：AgentHER

在卡片1、卡片3 與一張獨立小標籤上，標示「✓ 本研究採用」：本研究採用「角色條件化優勢估計 SPIRAL RAE（per-role 基線穩定梯度）」+「可學習性獎勵」+「多樣性獎勵」。把這個「本研究採用」用紅色醒目標籤放在圖的右下角或卡片角標。

配色：卡片依序藍/橘/綠/紫/青，標題列彩色、內容區淺色。線條簡潔、圓角、留白適度。圖中不要畫整體標題文字（由論文 caption 提供）。
```

---

## English-Output Prompt — 全英文圖（英文版 README／英文論文用）

> 此版本要求圖內**所有文字一律英文**，不含任何中文字。

```
Create a clean flat-design "Taxonomy of adversarial-training stability solutions" diagram for an academic thesis, white background, ~16:9 landscape. ALL TEXT INSIDE THE FIGURE MUST BE IN ENGLISH ONLY — no Chinese characters anywhere.

Top: a dark rounded title bar: "Adversarial training stability challenge: one side too strong -> the other loses learning signal -> stagnation/collapse".
Below: 5 equal-width solution cards, each with a colored header + light body + a bottom tag for "representative methods":

Card1 (blue) Learnability Reward: reward attacks at the defender's capability frontier (40-60% detection); reps: AZR, R-Zero
Card2 (orange) Prioritized Fictitious Self-Play (PFSP): sample opponents from a historical pool by priority; reps: AlphaStar League, Offline FSP
Card3 (green) Quality-Diversity search: MAP-Elites jointly optimizes effectiveness + diversity over attack-type x complexity, preventing strategy collapse; reps: Rainbow Teaming, RainbowPlus
Card4 (purple) Weak-attacker bootstrapping (DERT): multiplicative multi-objective reward + few-shot anchor; reps: OpenAI (Beutel et al.)
Card5 (teal) Hindsight Experience Replay (HER): relabel a trajectory that failed goal A as a success demo for goal B; reps: AgentHER

Mark Card1 and Card3 (and a separate small red tag bottom-right) with "✓ Adopted in this work": this research adopts SPIRAL RAE (per-role baseline for gradient stability) + Learnability Reward + Diversity Reward.

Colors: blue/orange/green/purple/teal. Clean lines, rounded corners. No overall title text inside (caption provided by thesis).
```

---

## 檢查重點
- 5 類解法名稱與代表方法是否打對；本研究採用標籤（SPIRAL RAE + 可學習性 + 多樣性）是否醒目。
