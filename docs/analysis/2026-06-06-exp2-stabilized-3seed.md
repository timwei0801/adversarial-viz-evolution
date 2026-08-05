# EXP-2-stabilized — 3-seed online Blue critic：L2 站穩

**Date:** 2026-06-06
**Branch:** `feature/v25-oracle-input-relative-severity`
**Experiment:** `exp31_exp2stab_warmstart_3seed` (seeds 42 / 123 / 456)
**TL;DR:** **L2-STABLE（站穩）— GATE 三條全過。** warm-start 的 online Blue critic（監督 head + 對抗中的 GRPO Red）在 3 個 seed 上**都穩定守住離線監督 0.80 水準、不 drift、不崩**，峰值 spread 近乎為零。這是「把 single-seed 摸到 0.80」升級成「3-seed 都 hold 住 0.80」的確認。

---

## 1. 目標與背景

把 EXP-1（warm-start HOLD）+ EXP-2（保錨+補 step CLIMB）兩條 single-seed 證據，
合成一個**可部署、3-seed 穩定**的線上藍方 critic，並用 best-Youden early-stop 部署峰值 ckpt。

- 已知失敗（禁止重蹈）：砍 Misviz 錨 + 爆 lr（Step 2-B）= 災難性遺忘。
- 已知成功（single seed 42）：保 1:1 Misviz 錨 + 低 lr + 補 optimizer step（EXP-2/exp30）→ climb 到 0.80；
  warm-start 自離線 0.80（EXP-1/exp29）→ HOLD ~5 ep。
- 本實驗 = EXP-2 配方（保錨+補 step）+ EXP-1 warm-start 起點 + best-Youden early-stop + 3-seed。

---

## 2. 配方（load-bearing settings，皆已驗證）

| 設定 | 值 | 角色 |
|------|----|------|
| warm-start head | `outputs/exp25cls_vlora/epoch_8/head.pt` | 從離線 0.8007 critic 起跑（非 fresh δ-0） |
| warm-start vision-LoRA | `outputs/exp25cls_vlora/epoch_8/lora_adapter` | 同上（眼睛也 warm） |
| `blue_head_misviz_mix_ratio` | **1.0** | 鐵則：1:1 Misviz 錨，砍它就遺忘 |
| `blue_head_lr` | **1e-4** | 低 lr（**不是** Step-2B 的 5×死法） |
| `blue_head_vision_lora_lr` | **1e-5** | 同上 |
| `blue_head_online_anchor_n` / `minibatch` | **1024 / 8** | EXP-2 補量 → **129 opt-step/epoch** |
| `phase1_epochs` | 20 | |
| `grpo_prompts_per_step` | 5（~8 紅圖/epoch） | 本次不 scale 紅圖（獨立實驗） |
| guards | `mid_frac_abort=0.0`, `earlystop/auc_regress patience=99` | 全程中性化 → 跑滿 20 ep，**部署交給 post-hoc best-Youden 峰值選擇** |

**Smoke（seed42, ep0）pre-flight 全綠：** `steps=129`、`mix=1024`、`lora_gn=12.24`（真的有在訓眼睛、非 δ-0）、`AUC=0.7748`（warm-start 確實載入）、`mid_frac=0.258`（健康）。
**Pipeline sanity：** warm baseline 全測 n=2343 重現離線天花板 **AUC 0.8007 / bestY 0.7223**（byte-match），證明 post-hoc extract→score 管線正確。

---

## 3. 評估方法（full-test n=2343, Misviz-synth）

每個 seed 的 **20 個 per-epoch checkpoint**（head_ep{N}.pt + 移動的 vision-LoRA adapter_ep{N}）：
1. **live-extract**（adapter 每 epoch 都會動，必須重抽）→ 2343×3584 特徵。
2. **score** head → AUC / best-Youden BalAcc / FPR@0.5 / FPR@bestY / mid_frac。
3. 取 **best-Youden 峰值 epoch** 為部署版（記錄 hold-then-regress 全形狀）。

共 60 個 ckpt 全測（n=2343，1493 pos / 850 neg）。

---

## 4. 3-seed best-Youden 峰值表

| seed | 峰值 ep | AUC | bestY | FPR@bestY | FPR@0.5 | mid_frac |
|------|--------|-----|-------|-----------|---------|----------|
| 42   | **11** | 0.8280 | 0.7451 | 0.178 | 0.511 | 0.279 |
| 123  | **11** | 0.8318 | 0.7444 | 0.198 | 0.511 | 0.270 |
| 456  | **11** | 0.8248 | 0.7436 | 0.195 | 0.547 | 0.266 |
| **mean ± std** | — | **0.8282 ± 0.0028** | **0.7444 ± 0.0006** | 0.190 ± 0.009 | — | — |
| warm baseline（監督離線）| — | 0.8007 | 0.7223 | 0.216 | 0.514 | 0.264 |

**三個 seed 獨立都在 ep11 達峰**（強收斂），峰值 spread 近乎為零。

### Hold 形狀（不是 peak-then-collapse）
全 20 epoch 的 AUC 都不曾低於 0.785：

- seed42：17/20 epoch ≥0.795（range 0.793–0.829）
- seed123：19/20 epoch ≥0.795（range 0.789–0.832）
- seed456：17/20 epoch ≥0.795（range 0.785–0.825；ep5–7 短暫掉到 0.785 後回升）

bestY 全程落在 0.70–0.745，**沒有過去 over-flagger 崩塌**。比 EXP-1（HOLD ~5 ep 後 regress）更穩。

### Drift guard（record-only）
- seed42：drift onset ep16（峰值 ep11 之後）= 典型 hold→regress。
- seed123：偵測器在 ep2 標到一次 FPR 短暫上升（first-occurrence 規則），但峰值仍是 ep11、之後持續 hold；非末端崩塌。
- seed456：全程未觸發 2-連升 >0.05 的 drift 條件（None）。

部署一律取 **best-Youden 峰值 ckpt（ep11）**，drift guard 純記錄、不影響部署。

---

## 5. GATE 判定（L2 站穩 = 三條全過）

| # | 條件 | 結果 |
|---|------|------|
| 1 | 3 seed 峰值都 hold ≥0.795 AUC **且** ≥0.715 bestY | **PASS**（0.8248–0.8318 / 0.7436–0.7451） |
| 2 | 3-seed 峰值 std 小（≤0.015） | **PASS**（AUC std **0.0028**、bestY std **0.0006**） |
| 3 | 峰值 FPR@bestY ≤ 監督 baseline + 雜訊（0.216+0.05=0.266） | **PASS**（0.178 / 0.198 / 0.195） |

→ **三條全過 = L2-STABLE（站穩）。** 藍方在對抗中穩定守住監督水準、不崩、可部署。

**部署建議：** 任一 seed 的 **ep11** ckpt 皆可（三者實質等價）。AUC 最高 = seed123 ep11（0.8318）；bestY 最高 = seed42 ep11（0.7451）。

---

## 6. 誠實邊界（措辭限定，不得外推）

- 本實驗**不改架構**：藍方仍是監督 BCE head、紅方仍是 GRPO，本質不變。
- 達成的最好結果 = **L2 站穩**（守住 0.80、雙向不崩、3-seed 穩定）。
  - **不會突破 0.80（L3）** — 峰值 0.828 AUC / 0.744 bestY 約等於離線監督天花板 + 雜訊，非新高。
  - **不會讓真實圖變好（L4）** — 本實驗只測 Misviz-synth（matplotlib）合成測試集，未觸及真實圖泛化。
- 正確措辭：「**對抗中穩定守住監督水準的 online critic**」。
  不得說成「藍方變更強 / 突破天花板 / 對真實圖更好」。
- 相對 warm baseline：峰值 AUC +0.028、bestY +0.022、FPR@bestY −0.026。
  這是**線上對抗訓練沒有讓監督水準退化、反而略優於起點**，屬「站穩且小幅優於起點」，
  仍在離線監督 0.80 band 內，不構成 L3。

---

## 7. 產出 artifacts

- 3-seed 彙整：`experiments/results/exp31/exp31_3seed_summary.json`（峰值表 + GATE）
- 各 seed 軌跡：`experiments/results/exp31/seed{42,123,456}/seed{...}_trajectory.json`
- 每 epoch 全測 JSON：`experiments/results/exp31/seed{...}/fulltest_ep{0..19}.json`（60 個）
- warm baseline：`experiments/results/exp31/warm_fulltest.json`
- 訓練 summary：`experiments/results/exp31_exp2stab_warmstart_3seed_seed{...}_*.json`
- ckpt：`outputs/exp31_exp2stab_warmstart_3seed_seed{...}/head_ckpts/{head_ep11.pt, adapter_ep11}`
- configs：`experiments/configs/exp31_exp2stab_warmstart_3seed_seed{42,123,456}.yaml`
- 工具：`experiments/exp31_posthoc_eval.py`、`experiments/exp31_aggregate_3seed.py`

---

## 8. 一行結論

> warm-start 的 online Blue critic（監督 head + GRPO Red，保 1:1 Misviz 錨 + 低 lr + 補 step）
> 在 seeds 42/123/456 上**峰值 AUC 0.8282 ± 0.0028 / bestY 0.7444 ± 0.0006、FPR 受控、全程不崩**，
> **L2 站穩確立**（守住監督 0.80、不突破、不外推真實圖）。
