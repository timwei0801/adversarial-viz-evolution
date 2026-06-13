# 論文「過時機制 vs 最新架構」查證報告

**日期：** 2026-06-12
**觸發：** 使用者發現「五級課程學習」在最新架構可能已不用，要求全面查證
**查證範圍：** 論文宣稱的 7 大機制 vs 最新 code/config（exp26-30 redcombo + v25cls）

---

## 核心發現

論文目前描述的是**設計階段/早期**架構，但真正做出突破（model-only 0.70、fused 0.82）的是**最新**架構。兩者多數機制**互斥**，不是並存。第三章 Red/Blue 架構**大半在描述已不用的東西**。

---

## 逐項查證結果

| 機制 | 論文位置 | code 實際 | 判定 |
|---|---|---|---|
| **UCB1 多臂老虎機** | 3.3.3 | exp26-30 用 `strategy_mode=freeform`+`red_action_space=combo`，Red 改生 `{"attacks":[...]}` 由 GRPO 訓練，繞過 UCB1。code 在但未用 | 🔴 已棄用 |
| **Freeform 49 欄位自由操縱** | 3.3.5 | combo mode 走固定 RedComboPipeline（12 manipulator），繞過 freeform parser。code 在但未用 | 🔴 已棄用 |
| **規則式選擇 + 協同矩陣 + 衝突對 + 組合機率隨課程遞增** | 3.3.2/3.3.4 | GRPO 直接學「何時選哪些 misleader_type」，無協同矩陣邏輯。code 在但未用 | 🔴 已棄用 |
| **五級課程學習 Level 1-5** | 3.2.4整節+摘要+1.3/1.4 | exp26-30 **仍用** `use_curriculum=true`、`fixed_mix_l1/l2/l3=0.30/0.50/0.20`、`num_levels=5`。trainer 每 epoch 追蹤 curriculum_level | 🟡 仍在用（但簡化為 fixed_mix） |
| **多模態融合引擎（視覺0.35/配置0.35/資料0.30）+ 5衝突策略 + LLM Reasoner** | 3.4.5/3.4.6 | exp26-30 用 `blue_critique_backend=classifier_head`，classifier head 直接取代 generative 融合。generative 那套 code 在但未用 | 🔴 generative 已棄用 |
| **EMA 自適應閾值** | 1.3.2 | 找不到「偵測閾值的 EMA 自適應」實現；classifier head 用固定閾值 0.4。（trainer 有 SPIRAL RAE per-role EMA baseline，但那是 GRPO reward baseline，非偵測閾值） | 🔴 已棄用/未實現 |
| **Phase 1 → Phase 2 串聯** | 全篇+3.2.4 | exp26-30 `phase2_epochs=0`。Phase 2 有獨立跑（run_phase2.py，3-seed arms race），但**與 Phase 1 redcombo 流程分離**，非串聯 | 🟡 沒串聯（兩個獨立實驗） |

---

## 【code 有、論文還沒寫】的新東西

1. **Red Combo Action Space（結構化決策）**：Red 生 `{"attacks":[{misleader_type, severity}]}` → RedComboPipeline 執行 → 保證標籤正確。需補第 3.3 節，說明 Freeform→Combo 演進。
2. **Classifier Head 偵測介面**：已在 1.4.3、3.4.7 補上，但 3.4.5/3.4.6 仍在講已棄用的 generative 融合。
3. **Dual-GRPO + 紅藍獎勵分離**：red_grpo_group_size、blue_grpo_group_size。
4. **Oracle Vulnerability Gate**：`red_vuln_oracle_enabled=true`，依輸入相對嚴重度選攻擊。論文未提。

---

## 兩個方向選項（需與指導教授討論後拍板）

### 選項 A：論文 = 完整系統設計（保留所有設計過的機制）
- UCB1、Freeform、協同矩陣、多模態融合都**保留**（它們是設計並實作過的系統能力）。
- 但明確區分「**系統設計的能力**」vs「**最終對抗實驗採用的配置**」：說明最新實驗中 Red 改用 combo-GRPO、Blue 改用 classifier head。
- 優點：設計工作量都算數，論文厚實。缺點：要清楚劃分，否則口委問「到底用了沒」。

### 選項 B：論文 = 只寫最終真正用的架構
- UCB1、Freeform、協同矩陣、generative 融合**大幅刪減或移到「設計演進」一節**。
- 主線只講 combo-GRPO + classifier head + curriculum（仍用）。
- 優點：乾淨、一致、無矛盾。缺點：很多已寫內容要砍，論文變薄。

### 折衷（最常見的碩論寫法）
- 第三章保留設計（選項 A 的描述），但**每個已棄用機制加一句**「最終對抗訓練實驗中，此模組由 X 取代（見第四章）」。
- 第四章（實驗設計）明確交代「最終採用的配置」：Red=combo-GRPO、Blue=classifier head、curriculum=fixed_mix。
- 這樣設計算數、又不矛盾。

---

## 影響範圍（需連動修改的論文位置）

若走「移除/降級舊機制」，要動：
- 摘要（curriculum、freeform 若提及）
- 1.3.2 技術目標（EMA 自適應閾值、UCB1、curriculum）
- 1.4.3 技術貢獻第 2 點（UCB1 bandit）
- 3.3.2/3.3.3/3.3.4/3.3.5（Red 的規則式/UCB1/組合/Freeform 整段）
- 3.4.5/3.4.6（Blue generative 融合）
- 圖 3-5（Red 流程含 UCB1/Freeform）、圖 3-6（UCB1 示意）可能要重畫
- Phase 2 串聯敘述（全篇）
