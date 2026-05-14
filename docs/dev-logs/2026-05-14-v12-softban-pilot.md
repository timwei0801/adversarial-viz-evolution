# 後端開發日誌: v12 Attractor Soft-Ban Diagnostic Pilot

## 基本資訊
- 開發人員: Backend Engineer
- 開發日期: 2026-05-14
- 關聯分支: feature/backend
- 基底: feature/vl7b-adversarial HEAD (cd271ce — exp11 30-epoch full data commit)
- 觸發原因: 11 版實驗均收斂到同一個 size-2 attractor (color_manipulation + truncated_axis, top-1 share 0.43-0.50)。v12 是 diagnostic 實驗：soft-ban truncated_axis，觀察 Red 是否重新選擇 combo 還是整體 reward 崩盤。

---

## 改動摘要

### 改動 1: TrainerConfig — 3 個新欄位

**檔案**: `src/training/trainer.py`

**位置**: `TrainerConfig` dataclass (line 263–277，在 `seed` 欄位之後)

```python
v12_attractor_softban_enabled: bool = False
v12_attractor_softban_types: List[str] = field(default_factory=list)
v12_attractor_softban_multiplier: float = 0.05
```

**設計說明**:
- `enabled=False` 為 default → backward compatible，所有先前 exp 不受影響
- `types=[]` 的防呆：即使 `enabled=True`，空 list 也不 ban 任何東西
- `multiplier=0.05`：保留一個微小 gradient，避免 hard 0.0 切斷學習信號

---

### 改動 2: `_run_phase1_epoch()` — Softban 邏輯插入點

**檔案**: `src/training/trainer.py`

**關鍵位置**: line 1597 (`red_reward = red_reward_details["total"]`) 之後，
line 1617 (`freeform_reward_sums["total"] += ...`) 之前

```python
red_reward = red_reward_details["total"]

# v12 pilot: soft-ban truncated_axis (attractor diagnostic).
_v12_softbanned = False
if (
    self.config.v12_attractor_softban_enabled
    and self.config.v12_attractor_softban_types
):
    banned_types = set(self.config.v12_attractor_softban_types)
    combo_types_set = set(combo_key_for_reward)
    if combo_types_set & banned_types:
        multiplier = self.config.v12_attractor_softban_multiplier
        red_reward_details["total"] *= multiplier
        red_reward = red_reward_details["total"]
        _v12_softbanned = True
red_reward_details["_v12_softbanned"] = 1.0 if _v12_softbanned else 0.0
```

**正確性保證**:
- `combo_key_for_reward` 已在 line 1574–1577 算好（`tuple(sorted(t.value for t in misleading_chart.strategy_combo))`），此處直接使用
- 插入點在 `freeform_reward_sums` 累計**之前**，確保 epoch-avg 反映屏蔽後數值
- `_v12_softbanned` 存入 `red_reward_details` 供後續 epoch-level softban_rate metric 使用

---

### 改動 3: Epoch-level `red_softban_rate` Metric

**檔案**: `src/training/trainer.py`

三處修改：

**(3a)** `freeform_reward_sums` 初始化 (line 1322–1328) — 新增 `"softbanned": 0.0`

**(3b)** 每 episode 後累計 (line 1637–1639):
```python
freeform_reward_sums["softbanned"] += red_reward_details.get("_v12_softbanned", 0.0)
```

**(3c)** Epoch-level 計算 (line 1948–1951，在 `reward_weights` 之後):
```python
metrics["red_softban_rate"] = freeform_reward_sums.get("softbanned", 0.0) / n
```

**結果 dict & append** (line 984, 1044–1046):
```python
"red_softban_rate": [],   # v12 pilot
# ...
results["red_softban_rate"].append(epoch_results.get("red_softban_rate", 0.0))
```

**wandb log** (line 1142–1145，在 combo_entropy / type_entropy 之後):
```python
wandb_metrics["phase1/red_softban_rate"] = epoch_results.get("red_softban_rate", 0.0)
```

---

### 改動 4: `create_trainer_config()` — 讀取 3 個新欄位

**檔案**: `experiments/exp7_vl7b_adversarial.py`

**位置**: `create_trainer_config()` 中 `TrainerConfig(...)` 呼叫的最後（line 361–376，在 `red_input_aware_fixed_baselines` 之後）

```python
# v12 pilot: attractor soft-ban diagnostic
v12_attractor_softban_enabled=bool(
    reward.get("v12_attractor_softban_enabled", False)
),
v12_attractor_softban_types=list(
    reward.get("v12_attractor_softban_types", []) or []
),
v12_attractor_softban_multiplier=float(
    reward.get("v12_attractor_softban_multiplier", 0.05)
),
```

YAML 的 `reward:` section 對應到這裡（與 v6e empirical_success / v9a input_aware 同位置）。

---

### 改動 5: 新 Config 檔

**檔案**: `experiments/configs/exp12_softban_pilot.yaml` (新增)

- Base: `exp11_taxonomy_fix_full.yaml`
- `experiment.name: exp12_softban_pilot`
- `training.phase1_epochs: 10` (pilot)
- `reproducibility.seeds: [42]` (single seed for pilot)
- 新增到 `reward:` section:
  ```yaml
  v12_attractor_softban_enabled: true
  v12_attractor_softban_types: ["truncated_axis"]
  v12_attractor_softban_multiplier: 0.05
  ```
- 所有 v11 設定完整保留: taxonomy fix 已在 novelty_classifier.py, raw mod dump 已在 EpisodeResult, curriculum gate 0.05, input-aware reward 設定, fixed baselines

---

## 測試結果

### 新測試: `tests/test_v12_softban.py`

11 個測試案例 (8 base + 3 parametrize variants)，**全部通過**:

| 測試 | 說明 | 結果 |
|------|------|------|
| `test_softban_disabled_no_effect` | enabled=False → reward 不變 | PASS |
| `test_softban_enabled_with_truncated_axis` | combo 含 truncated_axis → × 0.05 | PASS |
| `test_softban_enabled_without_truncated_axis` | combo 不含 banned → 不變 | PASS |
| `test_softban_multiplier_value` | multiplier=0.5 驗算 (0.4 → 0.2) | PASS |
| `test_softban_multiple_banned_types[combo0-True]` | 含 truncated_axis → ban | PASS |
| `test_softban_multiple_banned_types[combo1-True]` | 含 color_manipulation → ban | PASS |
| `test_softban_multiple_banned_types[combo2-False]` | 兩者都不含 → 不 ban | PASS |
| `test_softban_multiple_banned_types[combo3-True]` | 兩者都含 → ban | PASS |
| `test_softban_empty_types_list` | enabled=True, types=[] → 不 ban | PASS |
| `test_softban_rate_metric` | 10 ep, 4 ban → rate=0.4 | PASS |
| `test_v12_config_load` | yaml → TrainerConfig 三個欄位正確 | PASS |

### 全套件結果

| 指標 | Before (feature/vl7b-adversarial HEAD) | After (v12 commit) |
|------|----------------------------------------|--------------------|
| passed | 1391 | 1402 |
| failed | 40 | 40 |
| errors | 6 | 6 |
| 淨增 | — | +11 (全部新測試) |

**pre-existing failure 確認**: `test_create_trainer_config_updated_epochs` 在 stash 驗證前後都 fail（exp1_baseline.yaml 有 100 epochs 但測試期待 200），與 v12 改動無關。

### Config 載入驗證

```
$ python -c "from experiments.exp7_vl7b_adversarial import create_trainer_config; ..."
create_trainer_config() OK
  v12_attractor_softban_enabled    = True
  v12_attractor_softban_types      = ['truncated_axis']
  v12_attractor_softban_multiplier = 0.05
  phase1_epochs                    = 10
```

---

## 預期三種結果的判讀標準

### 假說 A (~70% prior): attractor 是 reward-landscape 內生
- **定義**: Red 的策略並非因 LoRA 鎖死，而是在現有 reward 函數下 truncated_axis 是 Pareto-dominant combo
- **預期訊號**:
  - ep5-9 `combo_top1_share` ≤ 0.45
  - top-1 combo identity **改變**（不再是含 truncated_axis 的 combo）
  - `red_reward_avg` 輕微下降但穩定在 0.15+（Red 找到替代 combo）
  - `red_softban_rate` ≈ 0.3-0.5（truncated_axis 原本的佔比）
- **後續決策**: 停止 Phase 1 優化；論文框架確立為「reward landscape 內生吸引子」；直接撰寫論文

### 假說 B (~20% prior): attractor 是 Pareto-optimal
- **定義**: truncated_axis 是唯一能給予足夠 learnability + severity 的 combo；移除後其他 combo 無法填補
- **預期訊號**:
  - `red_reward_avg` < 0.10（整體 reward 崩盤）
  - `red_win_rate` 下降 > 30pp from v11 baseline（Red 不再有效騙過 Blue）
  - `combo_top1_share` 可能離散化（各 combo 都很低 reward → 隨機選擇）
- **後續決策**: 確認 attractor 是 load-bearing；pivot 到 Phase 2 或換更大 dataset；論文框架為「Pareto-optimal deceptive strategy」

### 假說 C (~10% prior): attractor 是 LoRA 鎖死
- **定義**: 是 LoRA fine-tuning 把 policy 鎖進 truncated_axis，而非 reward 函數指向它
- **預期訊號**:
  - `combo_top1_share` < 0.30（真正多樣化）
  - `combo_entropy` > v11 baseline + 1.5 bits
  - `red_reward_avg` 維持正常或上升
- **後續決策**: 用 30-epoch 重跑確認；探索 LoRA 正規化方案（dropout 增加、weight decay、EPO revisit）

### 判讀注意事項
1. 10 epoch pilot 太短確認 LoRA fine-tuning 效應（首次 Red LoRA 在 ep3 才觸發）；若 ep5-9 不清楚，需延伸到 30 epoch
2. `red_softban_rate` 應在 pilot 中介於 0.25-0.55（假設 truncated_axis 出現在 30-55% freeform ep）；若 < 0.10 代表 Red 已提前學習規避（不太可能在 10 ep 內）
3. ep0-2 資料雜訊高（cold-start SFT 剛載入），主要看 ep5-9 趨勢

---

## 已知 Caveat

1. **Pilot 只有 seed 42**: 10 epoch 的隨機性高；需要 seed 123 確認才能 generalize
2. **Softban 不影響 Blue**: Blue 還是能看到 truncated_axis ep 的 chart（只是 Red 的 reward 被乘以 0.05）；Blue 的 detection confidence 不受影響
3. **`red_softban_rate` 計算範圍**: 只在 freeform ep (n>0) 才算；negative sample ep 不計入
4. **v11 的 30-ep 資料無法直接對比**: combo_top1_share 在 v11 因 taxonomy fix 已修正，但 v12 pilot 只跑 10 ep；需比較 v12 ep1-10 vs v11 ep1-10（若有記錄）

---

## Git 資訊

- 分支: `feature/backend`
- Commit: `1cd70eb` — feat: v12 — attractor soft-ban diagnostic (truncated_axis × 0.05)
- 未 push、未 merge 到 feature/vl7b-adversarial 或 main

---

## 產出檔案清單

| 檔案 | 類型 | 說明 |
|------|------|------|
| `src/training/trainer.py` | 修改 | TrainerConfig 新欄位 + softban 邏輯 + epoch metric |
| `experiments/exp7_vl7b_adversarial.py` | 修改 | create_trainer_config() 讀取 3 新欄位 |
| `experiments/configs/exp12_softban_pilot.yaml` | 新增 | Pilot config (10 ep, seed 42) |
| `tests/test_v12_softban.py` | 新增 | 11 個測試案例 |
| `docs/dev-logs/2026-05-14-v12-softban-pilot.md` | 新增 | 本開發日誌 |

---

**產出時間**: 2026-05-14
**開發人員**: Backend Engineer
**狀態**: 開發完成，等待主 Agent 指令（server 跑 pilot 或進 QA 審查）
