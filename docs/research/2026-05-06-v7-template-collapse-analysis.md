# v7 EPO Template Collapse 分析（RAGEN-2 MI 診斷）

**日期**：2026-05-06
**作者**：研究分析師（Claude Opus 4.7）
**狀態**：⚠️ **資料不可得，計算未執行** — 需 server 端補資料 + schema 修補後重跑
**論文章節**：§5.x（v7 EPO 結果延伸分析）

---

## 1. 任務目標

驗證 RAGEN-2（arXiv:2604.06268）提出的 **template collapse hypothesis**：

> Policy entropy 量測 within-input diversity，但無法偵測 input-agnostic
> fixed-template 行為。應改用 **mutual information** I(X; Y) 作為診斷指標，
> 其中 X = input、Y = output。

v7 EPO 實驗結果：policy entropy 撐住 +35.6%（0.5353→0.7258），但 attractor
combo 仍佔 54.6%（v6e 56.6%，幾乎不變）。Hypothesis：v7 不是 entropy collapse、
而是 template collapse — 政策對任何 input 都輸出同一組 attractor combo。

---

## 2. 資料可用性核查（2026-05-06 執行）

### 2.1 預期資料路徑

| 預期檔案 | 狀態 |
|---------|-----|
| `experiments/results/exp7_epo_vl7b_adversarial_seed42_20260506_122901.json` | ❌ **不存在** |
| `logs/exp7_epo_vl7b_adversarial_seed42/episodes/` | ❌ **目錄不存在** |
| `logs/exp7_epo_vl7b_adversarial_seed42/epochs/` | ❌ **目錄不存在** |
| `logs/exp7_epo_vl7b_adversarial_seed42/charts/` | ❌ **目錄不存在** |

`find . -name "*exp7*"` 只找到三個檔案，全是訓練程式 / 設定，沒有任何 result：

```
./experiments/exp7_vl7b_adversarial.py
./experiments/configs/exp7_baseline_vl7b_adversarial.yaml
./experiments/configs/exp7_learning_mechanism.yaml
./experiments/configs/exp7_epo_vl7b_adversarial.yaml
```

→ **v7 result JSON 與 episode log 都還在 server，未同步回 mac。**

### 2.2 v6e 對照資料

| 預期檔案 | 狀態 |
|---------|-----|
| `experiments/results/exp6sysopt_v6e_vl7b_adversarial_seed42_20260503_130326.json` | ✅ 存在 |
| `logs/exp6sysopt_v6e_vl7b_adversarial_seed42/` | ❌ **不存在** |

→ v6e result JSON 在，但只有 epoch-level summary（30 個 integer epoch），無 per-episode raw。

### 2.3 v6（exp6sysopt 原版）episode log

僅有此版的 episode log 完整存在於 mac：

```
logs/exp6sysopt_vl7b_adversarial_seed42/episodes/episodes_epoch_{0000..0045}.json
logs/exp6sysopt_vl7b_adversarial_seed42/epochs/epoch_{0000..0045}.json
logs/exp6sysopt_vl7b_adversarial_seed42/charts/  (~3300 PNG)
```

對應 result：`experiments/results/exp6sysopt_vl7b_adversarial_seed42_20260430_020940.json`

---

## 3. 致命 Blocker：episode schema 缺 input identifier

即便 v7 episode log 同步回來，**現行 schema 也算不出 I(input; output)**。

### 3.1 現行 episode schema（v6 取樣，14 fields）

```json
{
  "epoch": 20,
  "timestamp": "...",
  "episode_id": 0,
  "misleader_type": "cherry_picking",          // output (top-1)
  "severity": 0.6,
  "detected": false,
  "confidence": 0.7,
  "red_reward": 0.5,
  "blue_reward": -0.5,
  "critic_score": null,
  "issues_found": ["missing_axis_labels"],
  "detection_mode": "comprehensive",
  "strategy_combo": ["cherry_picking", "color_manipulation", "truncated_axis"],
  "is_combo": true
}
```

**沒有任何 input 欄位**：
- 沒有 `baseline_chart.chart_type`（line / bar / pie / scatter / ...）
- 沒有 `sample_data` 的 hash 或 dataset slice id
- 沒有 `x_field` / `y_field` / 數值範圍
- `episode_id` 只是 epoch 內 0–99 的順序編號，不是 input identifier

### 3.2 為什麼這個欄位缺失

從 `src/training/trainer.py:1081-1234` 確認：

```python
for episode in range(self.config.phase1_episodes_per_epoch):
    sample_data = dataset.sample(min(100, len(dataset)))   # ← 隨機抽
    ...
    baseline_chart = self._create_baseline_chart(sample_data)   # ← input
    misleading_chart = self.red_agent.generate_misleading_chart(
        data=sample_data,
        original_chart=baseline_chart,
        ...
    )
    ...
    episode_result = EpisodeResult(
        episode_id=episode,
        misleader_type=...,        # ← 只有 output 進 log
        strategy_combo=...,
        ...
    )
```

`baseline_chart.chart_type` 在 `_create_baseline_chart()`（trainer.py:2748-2846）內部
從 `["bar", "grouped_bar", "box", "line", "area", "scatter", "pie", "histogram"]`
中 `random.choice` 決定，但**從未寫入 EpisodeResult**。

### 3.3 chart filename 是否可回推？

`logs/.../charts/` 命名格式：`epoch{N:04d}_ep{M:04d}_{misleader_type}_detected.png`

→ 只記錄 **output** misleader_type，**沒有 input chart_type**。

→ 即使讀 PNG metadata 或 image hash，也無法穩定回推到當時 baseline chart_type。

---

## 4. 沒有 input 還能做的替代分析（已評估，不建議）

### 替代方案 A：把 `severity` 當 input proxy

> X = severity bucket (subtle/moderate/obvious)，Y = strategy_combo

問題：severity 由 `curriculum.get_target_severity()` 從 epoch 決定，**不是 instance-level
input feature**，整個 epoch 內所有 episode 共享同一個 target_severity。MI 將完全等於
H(Y | epoch) 的另一種寫法，無 RAGEN-2 框架預測能力。

### 替代方案 B：把 `issues_found` 當 input proxy

> X = issues_found（Blue Agent 發現的 issue list），Y = strategy_combo

問題：`issues_found` 是 **post-hoc** 的 detection output，不是 Red Agent 在 generate
時看見的 input。會造成因果反向（Y → X 而非 X → Y），不能驗證 hypothesis。

### 替代方案 C：epoch index 當 input proxy

> X = epoch idx，Y = strategy_combo

問題：這正是 attractor analysis 已做過的事（看 combo 分佈如何隨 epoch 漂移），
不是 RAGEN-2 想要的 instance-level I(input; output)。MI 只會反映「policy 在訓練過程
有沒有變」，不能區分 entropy collapse vs template collapse。

→ **三個替代方案都無法回答 hypothesis，不執行。**

---

## 5. 行動計畫（Server 端 + 程式碼修補）

### 5.1 程式碼修補（必做，可在 mac 上 commit）

修改 `src/training/trainer.py:EpisodeResult` dataclass + log 寫入點，
新增以下 input fields：

```python
@dataclass
class EpisodeResult:
    episode_id: int
    # ... 現有欄位 ...
    # === 新增 input identifiers (RAGEN-2 MI 診斷用) ===
    input_chart_type: Optional[str] = None      # baseline_chart.chart_type
    input_x_field: Optional[str] = None
    input_y_field: Optional[str] = None
    input_data_hash: Optional[str] = None       # md5(sample_data.to_csv())[:8]
    input_data_n_rows: Optional[int] = None
    input_data_n_numeric_cols: Optional[int] = None
```

修改 trainer.py 兩個 EpisodeResult 建構處（line ~1147、~1369）寫入這些欄位。

### 5.2 Server 端動作

1. 把 v7 result JSON + episode log rsync 回 mac：
   ```
   experiments/results/exp7_epo_vl7b_adversarial_seed42_20260506_122901.json
   logs/exp7_epo_vl7b_adversarial_seed42/{epochs,episodes,charts}/
   ```

2. 確認 v6e 的 episode log 是否還在 server（用於對照）；若還在，一併 rsync。

3. 套用 5.1 程式碼修補後，**v8 / 後續 run 才會有 input field**。
   v7 / v6e 已跑完的 run 沒辦法事後補。

### 5.3 v7 / v6e 沒 input field 的折衷：用 chart filename 部分回推

`charts/epoch{N}_ep{M}_*.png` 給的是 episode_id 對應 (epoch, ep) 的 list。
若 server 端 v7 訓練程式有改過 _create_baseline_chart 把 chart_type 寫進 chart 檔名
（可確認），就能用 filename 解析回推 input chart_type。

→ **需先確認 server 端 v7 的 chart 檔名格式，再決定是否折衷可行。**

---

## 6. RAGEN-2 框架預測（待驗證）

未來 v8 跑完後，預期觀察：

| 指標 | 健康多樣性 | Entropy collapse | **Template collapse（v7 hypothesis）** |
|------|-----------|------------------|--------------------------------------|
| H(Y) — output marginal entropy | 高 | **低** | 高 |
| I(X; Y) — input-output MI | 高 | 低 | **低** |
| H(Y) - I(X; Y) — input-agnostic 殘差 | 低 | 低 | **高** |

Decision rule：
- 若 v7 H(Y) ≈ v6e H(Y) 但 v7 normalized MI = I/H(Y) **顯著低於** v6e，
  → 直接驗證 RAGEN-2 hypothesis、v7 entropy 撐住但 input-agnostic、
  attractor 是 template collapse 而非 entropy collapse。
- 若 v7 normalized MI 與 v6e 接近，→ entropy 撐住確實有效、attractor 高佔比
  另有原因（reward shaping？dataset 本身偏窄？）。

---

## 7. Paper-ready 文字（**草稿，待數據驗證後啟用**）

> *Holding the policy entropy high alone does not preclude a degenerate
> input-agnostic policy. Following the RAGEN-2 diagnostic framework
> (citation), we estimate the mutual information I(X; Y) between the
> baseline chart configuration X (chart type, fields, data signature)
> and the Red Agent's output strategy combo Y. **[results pending]**:
> we observe v7 H(Y) = ___ vs v6e H(Y) = ___ (entropy preserved /
> increased), while v7 I(X; Y) / H(Y) = ___ vs v6e ___ (normalized MI
> dropped / unchanged). This shows that v7's high entropy is achieved
> primarily by within-input randomization rather than input-conditional
> diversification — i.e. the policy outputs the same attractor combo
> across heterogeneous chart inputs. We thus characterize v7's
> attractor persistence as **template collapse** rather than entropy
> collapse, consistent with RAGEN-2's prediction that entropy bonuses
> alone are insufficient to dislodge fixed-template behavior.*

→ **目前空白，不可寫入論文。**

---

## 8. Limitations / 已知不確定性

1. **資料尚未獲得**：本次分析未能執行任何 MI 計算。報告為 schema gap 揭露 +
   行動計畫，非結果報告。
2. **Schema 限制是長期問題**：即便補上 input field，X 的 cardinality 設計
   （chart_type 8 類 vs (chart_type, x_field) 數十類）會顯著影響 MI 數值；
   建議跑兩個版本並比較 normalized MI 對 cardinality 的穩健性。
3. **Episode 數量足夠性**：v7 跑 ~30 epochs × ~100 episodes = ~3000 episodes，
   若 X 是 8 類 chart_type、Y 是 combo（top-K 約 20-50 類），joint p(x,y) bin
   足夠（平均 cell ≥ 7-15 樣本）。若 X 細到 (chart_type, x_field, y_field)
   的笛卡爾積（可能 100+ 類），MI 估計會 overshoot（plug-in MLE 的 finite-sample
   bias），需用 Miller-Madow 或 NSB estimator 修正。
4. **v6e 對照可能無法獲得**：若 server 端 v6e episode log 已被覆蓋 / 清理，
   v7 hypothesis 將只能單點報告，無 baseline 比較。
5. **template collapse 的判讀仍有 confound**：低 normalized MI 也可能來自
   reward function 對 input 不敏感（reward 只看 output 的 misleading effect、
   不看 input fit），這時 attractor 是 reward shaping artifact 而非政策自身的
   collapse。建議在 §討論 提這層 confound。

---

## 9. 摘要（給 supervisor）

- **任務無法完成**：v7 result JSON + episode log 不在 mac，需 server rsync。
- **更深層 blocker**：即便資料同步，現行 episode schema 缺 input identifier
  （chart_type / data_hash 從未寫入），**所有現有 v6/v6e/v7 run 都無法事後算 MI**。
- **行動**：(1) 修 trainer.py EpisodeResult 加 input 欄位；
  (2) Server 端 rsync v7 資料；(3) v8 起才能完整驗證 RAGEN-2 hypothesis。
- **論文影響**：v7 §5 暫時不能放 MI 結果；hypothesis 改為 future-work 條目，
  或等 v8 重跑後補。
