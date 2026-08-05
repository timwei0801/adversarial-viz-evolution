# 後端開發日誌: EPO Entropy-regularized Policy Optimization

## 基本資訊
- **開發人員**: Backend Engineer
- **開發日期**: 2026-05-03
- **關聯分支**: feature/vl7b-adversarial
- **關聯需求**: Phase 1 final diagnosis — policy entropy collapse (docs/analysis/2026-05-03-phase1-final-diagnosis-and-paper-narrative.md)
- **參考論文**: arXiv:2509.22576 "EPO: Entropy-regularized Policy Optimization for LLM Agents"

---

## 整體目標

Phase 1 實驗（exp5 到 exp6sysopt v6e，共 9-10 次跑、6 種干預）診斷出 Red Agent attractor lock-in 的根本原因是 **policy entropy collapse**。任何 reward-level 干預（包括 magnitude tuning、combo penalty、empirical success signal）都無法打破已低 entropy 的 policy。

EPO 在 SFT 訓練的 loss 上加入 entropy bonus：

```
loss = SFT_loss - beta * H(pi_theta)
```

這是唯一可在現有 LoRA 訓練架構下、不重寫訓練流程的 gradient-level 干預。

本次實作目標：
1. 將 EPO entropy bonus 加入 Red LoRA finetune subprocess
2. Cold-start SFT 強制 coef=0（不套 EPO）
3. 新增 exp7 yaml 配置（EPO 治療組 + baseline 對照組）
4. 新增 15 個單元測試（規格要求 9 個 + 額外邊界覆蓋）
5. 撰寫完整開發日誌

---

## 實作架構

### 修改的檔案

```
src/training/trainer.py
  - TrainerConfig: 加入 epo_entropy_coef, epo_apply_to, epo_min_entropy_threshold
  - _trigger_red_lora_finetune 後的 wandb log: 加入 entropy_mean, epo_warning

src/training/lora_finetuner.py
  - LoRAConfig: 加入同上 3 個 EPO 欄位
  - _finetune_in_subprocess: params dict 加入 EPO 3 keys
  - finetune() vLLM 成功路徑: 讀取 entropy_mean, epo_entropy_coef, epo_warning
  - coldstart_finetune: 強制 epo_entropy_coef=0（context manager 保護）

src/training/lora_subprocess_worker.py
  - 新增 compute_token_entropy() — fp32 cast + valid_mask + weighted mean
  - 新增 build_epo_trainer_class() — 動態建立 EPOSFTTrainer
  - 新增 EPOSFTTrainer(SFTTrainer): override compute_loss
  - main() 條件分支: coef > 0 → EPOSFTTrainer，否則 → 標準 SFTTrainer
  - 訓練結束後計算 entropy_mean，檢查 early-stop warning，寫進 result JSON
```

### 新增的檔案

```
experiments/configs/exp7_epo_vl7b_adversarial.yaml   — EPO 治療組 (coef=0.05)
experiments/configs/exp7_baseline_vl7b_adversarial.yaml — 對照組 (coef=0.0)
experiments/exp7_vl7b_adversarial.py                 — exp7 launcher
tests/training/test_epo_entropy.py                   — 9 個單元測試
docs/dev_log/2026-05-03-epo-implementation.md        — 本文件
```

---

## 設計決策

### 1. Coef 選擇 (0.05)

Scale 計算：
- 典型 SFT loss: 1.5 ~ 3.0 nats
- 均勻分布 entropy over 152k vocab: log(152064) ≈ 11.93 nats
- coef=0.01 → EPO term ≈ 0.12（太弱，< 5% of SFT loss）
- coef=0.05 → EPO term ≈ 0.60（適當，5-40% of SFT loss）
- coef=0.10 → EPO term ≈ 1.2（可能過強，exceed SFT loss at low-loss epochs）

選擇 0.05 作為保守起點，後續視 entropy_mean 監控結果調整。

### 2. Cold-start 強制 coef=0

Cold-start SFT 的目標是讓 Red Agent 學習 anti-attractor 示範（cherry_picking、outlier_hiding）。在 cold-start 階段加 entropy bonus 會削弱對示範資料的 imitation 效果，與目標衝突。實作上在 `coldstart_finetune()` 中臨時將 `config.epo_entropy_coef = 0`，用 try/finally 確保還原。

### 3. Override 策略：Subclass SFTTrainer

用 `super().compute_loss(..., return_outputs=True)` 取得 `(sft_loss, outputs)`，再從 `outputs.logits` 算 entropy。簽章用 `**kwargs` 兼容不同 TRL 版本。原 SFTTrainer 完全不被修改。

### 4. Entropy 計算細節

- **Token-mean aggregation**: `(H_tok * valid_mask).sum() / valid_count.clamp(min=1)`
- **valid_mask**: `labels != -100`（忽略 padding）
- **Next-token shift**: `logits[:, :-1, :]` vs `labels[:, 1:]`
- **Entropy term 不 detach**: 要影響 gradient
- **只有 logging scalar 才 detach**: `entropy_batch.detach().item()`
- **fp32 cast**: `logits.float()` 在 log_softmax 前，避免 bf16 NaN

### 5. Backwards compat

`epo_entropy_coef = 0` 時，整段 EPO 邏輯 short-circuit：直接 instantiate 普通 SFTTrainer，EPOSFTTrainer 完全不被使用。`entropy_mean` 回傳 `None`（JSON null），不是 0.0。所有既有 yaml（v1-v6e）不需要修改。

### 6. SFT-to-PPO Adaptation (Novel Contribution)

> **SFT-to-PPO Adaptation (Novel Contribution)**: EPO 原論文 (arXiv:2509.22576) 在 PPO loss 上加 entropy bonus，每個 token 是被 sampled 的。我們的 setup 是 SFT-based LoRA finetune（teacher-forcing），token 是被監督的。將 entropy bonus 移植到 SFT compute_loss 是非平凡 adaptation：在 GT-token 位置 SFT gradient 鼓勵 peakiness、entropy gradient 鼓勵 flatness，兩個訊號衝突。Net effect 為 GT logit 仍升，但非 GT logit 升得更高，留下足夠 mass 讓 vLLM inference 時能 sample 到非 attractor token。這是論文 §5 的方法論貢獻，需在 paper §7 (future work) 與 §3 (method) 同時 cite。

---

## 關鍵程式碼（行號參考）

### compute_token_entropy (lora_subprocess_worker.py)

```python
def compute_token_entropy(logits, labels):
    shift_logits = logits[:, :-1, :].float()   # fp32 cast
    shift_labels = labels[:, 1:]
    valid_mask = (shift_labels != -100).float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    probs = log_probs.exp()
    token_entropy = -(probs * log_probs).sum(dim=-1)
    valid_count = valid_mask.sum()
    entropy_mean = (token_entropy * valid_mask).sum() / valid_count.clamp(min=1)
    return entropy_mean.detach(), int(valid_count.item())
```

### EPOSFTTrainer.compute_loss (lora_subprocess_worker.py)

```python
def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    sft_loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
    logits = outputs.logits
    labels = inputs.get("labels")
    if labels is not None and logits is not None:
        shift_logits = logits[:, :-1, :].float()  # fp32
        shift_labels = labels[:, 1:]
        valid_mask = (shift_labels != -100).float()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        probs = log_probs.exp()
        token_entropy = -(probs * log_probs).sum(dim=-1)
        valid_count = valid_mask.sum().clamp(min=1)
        entropy_batch = (token_entropy * valid_mask).sum() / valid_count  # NOT detached
        total_loss = sft_loss - self._epo_coef * entropy_batch
        # logging only:
        self._entropy_sum += entropy_batch.detach().item() * valid_count.item()
        self._entropy_token_count += int(valid_count.item())
    else:
        total_loss = sft_loss
    ...
```

---

## 測試結果

### 9 個 EPO 測試

```
tests/training/test_epo_entropy.py::TestDisabledByDefault::test_disabled_by_default
tests/training/test_epo_entropy.py::TestDisabledByDefault::test_epo_apply_to_default
tests/training/test_epo_entropy.py::TestDisabledByDefault::test_epo_min_threshold_default
tests/training/test_epo_entropy.py::TestDisabledByDefault::test_lora_config_disabled_by_default
tests/training/test_epo_entropy.py::TestEntropyCalculationCorrect::test_entropy_calculation_correct
tests/training/test_epo_entropy.py::TestEntropyCalculationCorrect::test_matches_reference_implementation
tests/training/test_epo_entropy.py::TestUniformDistributionMaxEntropy::test_uniform_distribution_max_entropy
tests/training/test_epo_entropy.py::TestOneHotZeroEntropy::test_one_hot_zero_entropy
tests/training/test_epo_entropy.py::TestAttentionMaskExcludesPadding::test_attention_mask_excludes_padding
tests/training/test_epo_entropy.py::TestAttentionMaskExcludesPadding::test_all_padding_returns_zero_count
tests/training/test_epo_entropy.py::TestLossDecreasesWithHigherCoef::test_loss_decreases_with_higher_coef
tests/training/test_epo_entropy.py::TestConfigSerializationRoundtrip::test_config_serialization_roundtrip
tests/training/test_epo_entropy.py::TestConfigSerializationRoundtrip::test_lora_config_serialization_roundtrip
tests/training/test_epo_entropy.py::TestSubprocessConfigPassesEpoCoef::test_subprocess_config_passes_epo_coef
tests/training/test_epo_entropy.py::TestBf16NoNan::test_bf16_no_nan
```

---

## 已知限制與風險

### 限制 1：EPO coef 需要調校

0.05 是根據 scale 計算的保守初始值。實際效果需觀察 `red_policy_entropy_mean` 指標：
- 若 entropy_mean > 0.9 * log(V)，系統會發出 epo_warning，建議將 coef 減半
- 若 entropy_mean 在訓練過程中不升高，可考慮增加 coef

### 限制 2：SFT-based EPO 的理論保證比 PPO-based 弱

原論文在 PPO 設定下有收斂保證。SFT-based adaptation 的 Net effect 是「non-GT logit 升高」，但沒有嚴格理論保證 mode collapse 一定被防止。這是論文 Limitations 章節需明確陳述的地方。

### 限制 3：EPOSFTTrainer 需要 return_outputs=True

若 TRL 未來版本更改 SFTTrainer.compute_loss 的介面，`super().compute_loss(..., return_outputs=True)` 可能需要更新。目前用 `**kwargs` 兼容版本差異。

### 風險：entropy_mean 在冷啟動後幾個 epoch 可能偏高

冷啟動後模型 logits 較均勻，entropy 自然較高。EPO coef 在這個時期可能不需要很大。未來可考慮在前幾個 epoch 動態調整 coef。

---

## 後續步驟

1. 等待使用者審查程式碼
2. 通過審查後執行 exp7_epo seed42 smoke test（--dry-run）
3. 確認 entropy_mean 有被正確寫入 wandb
4. 觀察 entropy_mean 趨勢決定是否調整 coef
5. 完整跑 exp7_epo vs exp7_baseline（3 seeds × 30 epochs）
6. 將結果寫入論文 §7 Future Work / §3 Method

---

**產出時間**: 2026-05-03
**開發人員**: Backend Engineer
**狀態**: 實作完成，等待審查（未 commit）
