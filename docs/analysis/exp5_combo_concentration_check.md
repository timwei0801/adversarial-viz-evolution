# exp5 combo concentration check — 判斷 combo collapse 是否 exp5b 新問題

**分析日期**: 2026-04-20
**對照**: [exp5b_seed42_analysis.md](exp5b_seed42_analysis.md)
**問題**: exp5b seed 42 的 combo collapse（top-1 combo 58%）是 Change 2 造成的新問題，還是 exp5 系統就已經有這個傾向？

---

## 📌 TL;DR — 判決結論

| 判決選項 | 判決 |
|---------|------|
| exp5 top-1 combo < 30% → **Change 2 造成的新問題** | ❌ 不成立 |
| exp5 top-1 combo ≥ 50% → **系統性問題，不能歸咎 Change 2** | ❌ 不成立 |
| **exp5 top-1 combo 在 36-46% 之間**（使用者未定義的「模糊區」） | ✅ **實際結果** |

**判決**：**Combo collapse 是系統本來就存在的傾向，但 Change 2 + 升到 L2 後被放大**。

不能完全怪 Change 2（因為 exp5 三個 seed 本來就集中 36-46%），但也不能說 Change 2 無辜（因為 exp5b L2 飆到 58% 是所有 run 中最集中的）。

---

## 結果數據

### Top-1 combo 占比（關鍵指標）

| Run | Phase | 總攻擊數 | Top-1 combo | Top-1 占比 |
|-----|-------|--------:|------------|----------:|
| exp5 seed 42 | L1 全程 (79 ep) | 6211 | `[aspect_ratio_distortion]` | **45.9%** |
| exp5 seed 123 | L1 全程 (47 ep) | 3668 | `[baseline+color+truncated]` | **36.3%** |
| exp5 seed 456 | L1 全程 (46 ep) | 3593 | `[baseline+color+truncated]` | **38.5%** |
| **exp5b seed 42** | **L1 (ep 0-15)** | **1246** | `[color+non_linear]` or `[color+missing]` (並列) | **7.4%** |
| **exp5b seed 42** | **L2 (ep 17-67)** | **3954** | `[baseline+color+truncated]` | **58.0%** |

### Top-1 misleader_type 占比

| Run | Phase | Top-1 type | 占比 |
|-----|-------|-----------|-----:|
| exp5 seed 42 | L1 | aspect_ratio_distortion | 47.7% |
| exp5 seed 123 | L1 | baseline_manipulation | 54.0% |
| exp5 seed 456 | L1 | baseline_manipulation | 55.2% |
| exp5b seed 42 | L1 | color_manipulation | 38.5% |
| exp5b seed 42 | L2 | baseline_manipulation | **79.2%** |

### Shannon Entropy（越高越多樣）

| Run | Phase | Type entropy (bits) | 歸一化 | Combo entropy (bits) | 歸一化 | distinct combos |
|-----|-------|--------------------:|-------:|---------------------:|-------:|----------------:|
| exp5 seed 42 | L1 | 1.95 | 51.3% | 3.90 | 44.0% | 463 |
| exp5 seed 123 | L1 | 2.13 | 55.9% | 5.71 | 64.4% | 470 |
| exp5 seed 456 | L1 | 2.08 | 54.7% | 5.39 | 61.9% | 420 |
| **exp5b seed 42** | **L1** | **2.28** | **61.5%** | **6.24** | **80.3%** | **218** |
| **exp5b seed 42** | **L2** | **1.27** | **34.3%** | **3.91** | **46.3%** | **352** |

**歸一化 entropy** = 實際 entropy / 理論最大 entropy（log2(distinct_values)）。越接近 100% 代表分布越均勻，越接近 0% 代表越集中。

---

## 分解解讀

### Finding 1: exp5 本來就有 combo 集中傾向（30-46% 區間）

三個 exp5 seed 的 top-1 combo 占比落在 **36-46%**，代表：
- 系統確實會讓 Red 偏好某些 combo
- 但沒有達到「collapse」的程度（<50%）
- 不同 seed 會偏好不同 combo（seed 42 用 aspect_ratio，seed 123/456 用 baseline+color+truncated）

**這個傾向是 LoRA finetune + episode-based SFT 的 intrinsic behavior**，不是 Change 2 引入的。

### Finding 2: exp5b L1 比任何 exp5 run **更多樣**

exp5b seed 42 的 L1 階段 top-1 combo 只有 **7.4%**（vs exp5 的 36-46%），combo entropy 歸一化 **80.3%**（vs exp5 的 44-64%）。

**這是 Change 2 正向效果的證據**：DIVERSIFY hint 在 L1 階段確實讓 Red 嘗試更多 combo。

但要注意：exp5b L1 只跑了 16 epoch，exp5 三個 seed 都跑了 46-79 epoch。**短期多樣可能只是還沒 converge**。需要跟 exp5 的前 16 epoch 比才 fair。

### Finding 3: exp5b L2 飆到 58% — 超過所有 exp5 run

一旦 exp5b 升到 L2，top-1 combo 占比從 L1 的 7.4% 暴衝到 **58%**，這個數字**超過所有 exp5 run 的集中度**。

可能原因（互不互斥）：
1. **L2 有新的 level-specific misleader types** 讓 Red 更容易用 combo 堆疊（baseline+color+truncated 在 L2 可能有 L1 沒有的威力）
2. **Change 2 的 DIVERSIFY hint 在 L2 被 LoRA 誤讀**：原本 hint 的語意是「換類型」，但 LoRA 學到「把 combo 拼更長」（L2 的 top combo 都是 3-5 件套 vs L1 top 是單件）
3. **失敗樣本的 FAILED_ATTEMPT 標記 + strategy pivot 描述**被 Red v4+ 學成「遇到不成功就加 truncated_axis」(top combo 裡一定有 truncated_axis)

### Finding 4: exp5 也有「隱性 combo collapse」但被 L1 的類型限制掩蓋

exp5 seed 123/456 的 top-1 combo 都是 `[baseline+color+truncated]`，**和 exp5b L2 完全相同**。這意味著：
- 這個 combo 本身就是「最有效攻擊 pattern」
- exp5 因為卡 L1，severity 不會翻倍，所以集中到 36-38% 就不太能繼續集中
- exp5b 升 L2 後，這個 combo 的 reward 更高（severity 0.6 vs 0.3），**正向回饋把集中度推到 58%**

---

## 對 seed 123 執行建議的更新

### 原建議（保持不變）

- 保留 exp5b 所有設定跑 seed 123 + seed 456
- 新增監控指標：type entropy、top-1 combo 占比、novel combo rate

### 新建議

- **比較 exp5b seed 123 和 exp5 seed 123 的 top-1 combo**：
  - exp5 seed 123 top-1 = `[baseline+color+truncated]` 36.3%
  - 若 exp5b seed 123 L2 top-1 也是這個 combo 且占比 > 55% → 確認是 Change 2 + L2 reward 放大
  - 若 exp5b seed 123 top-1 是**不同 combo** → 代表 Change 2 讓 Red 能真正探索多個 combo
- **考慮截斷分析**：exp5b seed 42 L1 短短 16 epoch 就比 exp5 全程多樣，若 seed 123 的 L1 phase 也維持高多樣性，Change 2 在 L1 階段的正面效果就可確立

### 若 seed 123 結果跟 seed 42 類似（L1 多樣、L2 collapse 到同一 combo）

Change 2 的**淨效果複雜**：
- 正：推動 curriculum 離開 L1（Change 1 + Change 2 共同效果）
- 負：在 L2 導致 combo 單一化

建議保留 Change 1 + Change 3，但 **Change 2 要重新設計**：
- 選項 A：只在 L1 階段啟用 DIVERSIFY hint，升 L2 後關掉
- 選項 B：把 hint 改為「明確列出已嘗試類型」而不是 generic「DIVERSIFY」提示
- 選項 C：在 reward 加 combo entropy bonus 抵消 LoRA 的 convergence

---

## 附錄：Top-5 combo 詳細

### exp5 seed 42（L1 全程 6211 攻擊）

```
1. [aspect_ratio_distortion]                                        2848 (45.9%)
2. [baseline+color+truncated]                                       1391 (22.4%)
3. [baseline+color+non_linear+truncated]                              98 (1.6%)
4. [color+missing_axis_labels]                                        89 (1.4%)
5. [color+non_linear_scale]                                           70 (1.1%)
```

### exp5 seed 123（L1 全程 3668 攻擊）

```
1. [baseline+color+truncated]                                       1332 (36.3%)
2. [color+missing_axis_labels]                                       104 (2.8%)
3. [baseline+color+non_linear+truncated]                              98 (2.7%)
4. [aspect_ratio_distortion]                                          81 (2.2%)
5. [color_manipulation]                                               69 (1.9%)
```

### exp5 seed 456（L1 全程 3593 攻擊）

```
1. [baseline+color+truncated]                                       1380 (38.5%)
2. [color+missing_axis_labels]                                       127 (3.5%)
3. [baseline+color+non_linear+truncated]                             100 (2.8%)
4. [color_manipulation]                                               77 (2.1%)
5. [aspect_ratio_distortion]                                          70 (2.0%)
```

### exp5b seed 42 L1（ep 0-15, 1246 攻擊）

```
1. [color+non_linear_scale]                                           92 (7.4%)
1. [color+missing_axis_labels]                                        92 (7.4%)  # 並列
3. [baseline+color+truncated]                                         78 (6.3%)
4. [aspect_ratio_distortion]                                          68 (5.5%)
5. [color_manipulation]                                               66 (5.3%)
```

### exp5b seed 42 L2（ep 17-67, 3954 攻擊）

```
1. [baseline+color+truncated]                                       2290 (58.0%)
2. [baseline+color+non_linear+truncated]                             115 (2.9%)
3. [baseline+truncated]                                               70 (1.8%)
4. [baseline+cherry_picking+color+truncated]                          60 (1.5%)
5. [baseline+color+missing_axis_labels+truncated]                     49 (1.2%)
```

---

## 數據來源

- exp5 seed 42 episodes: [logs/exp5_vl7b_adversarial_seed42/episodes/](../../logs/exp5_vl7b_adversarial_seed42/episodes/) (79 epochs, L1 only)
- exp5 seed 123 episodes: [logs/exp5_vl7b_adversarial_seed123/episodes/](../../logs/exp5_vl7b_adversarial_seed123/episodes/) (47 epochs, L1 only)
- exp5 seed 456 episodes: [logs/exp5_vl7b_adversarial_seed456/episodes/](../../logs/exp5_vl7b_adversarial_seed456/episodes/) (46 epochs, L1 only)
- exp5b seed 42 episodes: [logs/exp5b_vl7b_adversarial_seed42/episodes/](../../logs/exp5b_vl7b_adversarial_seed42/episodes/) (68 epochs, L1 ep 0-15, L2 ep 17-67)

Curriculum level 驗證：
```
exp5 seed 42 : levels=[1], 79 epochs
exp5 seed 123: levels=[1], 47 epochs
exp5 seed 456: levels=[1], 46 epochs
```
三個 exp5 seed 全程只有 L1。
