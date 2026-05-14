# 後端開發日誌: v14 GRPO Training Line Refactor

## 基本資訊
- **開發人員**: Backend Engineer
- **開發日期**: 2026-05-15
- **關聯分支**: feature/vl7b-adversarial
- **關聯需求**: exp14_grpo_pilot (GRPO escape from SFT attractor)
- **架構文件**: docs/architecture/ARCHITECTURE.md
- **API 規格**: experiments/configs/exp14_grpo_pilot.yaml
- **前置實驗**: exp12_softban_pilot (attractor = SFT-Pareto-optimal, softban 0.876 rate), exp13 mini-pilot (GRPO smoke PASS, 14.1 GB VRAM, LoRA delta 4.7e-5)

---

## 實作摘要

### 完成的功能
- [x] 新增 `src/training/lora_subprocess_worker_grpo.py` — 獨立 GRPO subprocess worker，TRL GRPOTrainer + Unsloth FastVisionModel + HF generate rollout（vLLM 已確認 FAIL in smoke S4 / commit dc404dd）
- [x] `src/training/lora_finetuner.py` — 新增 `train_grpo()` method，`mode="grpo"` dispatch，保留原 `finetune()` / `coldstart_finetune()` 完整不動
- [x] `src/training/trainer.py` — 新增 `TrainerConfig` GRPO fields；新增 `_run_grpo_epoch()`、`_build_grpo_red_prompt()`、`_grpo_empty_epoch_metrics()` methods；在 `_train_phase1()` 加入 SFT/GRPO dispatch
- [x] `src/training/trainer.py` — 修復 pre-existing latent bug：`AdversarialTrainer.__init__` 中 `from collections import defaultdict` 在 `if` block 內導致 `UnboundLocalError`（line 774 移除 duplicate local import，module-level import 已存在）
- [x] `experiments/exp7_vl7b_adversarial.py` — `create_trainer_config()` 新增讀取 8 個 GRPO yaml 欄位
- [x] `experiments/configs/exp14_grpo_pilot.yaml` — 新建，base = exp12_softban_pilot，VL-3B actor + VL-7B frozen critic，softban OFF，10 epochs，seed 42
- [x] `tests/test_v14_grpo.py` — 8 個 unit tests，全部通過

### 實作的程式碼檔案
```
src/training/
├── lora_subprocess_worker_grpo.py   (新增, ~420 lines)
├── lora_finetuner.py                (修改: 新增 train_grpo())
└── trainer.py                       (修改: TrainerConfig + _run_grpo_epoch() + dispatch + bug fix)

experiments/
├── exp7_vl7b_adversarial.py         (修改: create_trainer_config() 讀 GRPO fields)
└── configs/
    └── exp14_grpo_pilot.yaml        (新增)

tests/
└── test_v14_grpo.py                 (新增, 8 tests)
```

---

## 設計決策記錄

### JC-GRPO-1: Blue Confidence 近似策略 (Option A)
**問題**: GRPO rollout 在 worker subprocess 內部生成 completion，無法呼叫真實 Blue Agent（需要 rendered chart image）。

**選項評估**:
- Option A: 全 5-dim reward 在 worker 內計算，Blue conf 用關鍵字啟發式近似 (`blue_conf_approx = 0.3 + 0.5 × severity_signal`) — **選擇**
- Option B: 簡化 2-dim reward（validity + learnability）— 備用（`grpo_simplified_reward=True`）
- Option C: HTTP callback 到外層 trainer — 架構複雜度過高，v14 不實作

**決定**: Option A。severity_signal 從 completion JSON 的 `intensity`/`severity` 欄位推算，proxy 夠精確驗證 policy gradient；v15 可換成真實 Blue HTTP callback。

### JC-GRPO-2: Curriculum Proxy in Outer Loop
**決定**: curriculum level、IA baseline 選擇、attractor penalty 保留在 `_run_grpo_epoch()` 中計算（outer loop），不下放到 worker subprocess。Worker 只做 GRPO policy update，不知道 curriculum context。

### JC-GRPO-3: Blue LoRA 禁用
**決定**: v14 pilot 中 Blue 保持 frozen VL-7B（與 exp12 評估 baseline 一致）。`enable_lora_finetune: false`，`finetune_every_n_epochs: 999` 保底。GRPO 不需要 critic 同步更新（critic = reward function，不是 value network）。

### JC-GRPO-4: Unsloth FastVisionModel + vision layers frozen
**決定**: Red 輸出 text JSON 不產生圖像，所以 `finetune_vision_layers=False`，`use_vision_model=False`。LoRA 只掛在 language layers（r=4, alpha=8，vs SFT path r=8, alpha=16）。

### JC-GRPO-5: vLLM FAIL 確認
**背景**: smoke S4 (commit dc404dd) 確認 TRL GRPOTrainer 在 Apple Silicon 上無法與 vLLM server 整合。`grpo_use_vllm: false`，worker 使用 HF generate。外層 vLLM server 在 GRPO epoch 期間不需要停止（HF generate 用獨立 GPU context）。

---

## API 端點 / 函式簽名實作

### `LoRAFineTuner.train_grpo()`
```python
def train_grpo(
    self,
    prompts_with_metadata: List[Dict[str, Any]],
    epoch: int,
    grpo_config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]
```
- 回傳 schema 與 `finetune()` 相容：`{"success": bool, "adapter_path": str, "train_runtime": float, "training_loss": float, ...}`
- 新增欄位：`"lora_delta"`, `"vram_peak_gb"`, `"reward_mean"`, `"parse_success_rate"`, `"grpo_worker_success"`
- timeout: 7200s（vs SFT 3600s）

### `AdversarialTrainer._run_grpo_epoch()`
```python
def _run_grpo_epoch(
    self,
    dataset: Any,
    curriculum_level: int,
    epoch: int
) -> Dict[str, Any]
```
- 回傳 metrics dict 與 SFT `_run_phase1_epoch()` 輸出 schema 相容
- 包含: `blue_accuracy`, `red_win_rate`, `grpo_reward_mean`, `grpo_parse_success_rate`, `grpo_lora_delta`, `grpo_vram_peak_gb`, `grpo_worker_success`, `combo_top1_share`, `type_entropy`, `curriculum_level`

### `TrainerConfig` 新增欄位（v14）
```python
training_mode: str = "sft"                 # "sft" | "grpo"
grpo_group_size: int = 8
grpo_use_vllm: bool = False
grpo_max_completion_length: int = 256
grpo_temperature: float = 1.0
grpo_beta: float = 0.04                    # KL coefficient
grpo_simplified_reward: bool = False       # True = 2-dim fallback
grpo_prompts_per_step: int = 5
```
- 預設 `"sft"` 確保所有 pre-v14 yaml 向後相容，不需修改

---

## 測試結果

### 新增 Unit Tests (test_v14_grpo.py)
```
tests/test_v14_grpo.py::test_training_mode_default_sft              PASSED
tests/test_v14_grpo.py::test_grpo_config_load                       PASSED
tests/test_v14_grpo.py::test_v12_softban_off_in_grpo_default        PASSED
tests/test_v14_grpo.py::test_grpo_worker_args_serialization         PASSED
tests/test_v14_grpo.py::test_5dim_reward_in_worker                  PASSED
tests/test_v14_grpo.py::test_grpo_simplified_reward_fallback        PASSED
tests/test_v14_grpo.py::test_grpo_trainer_outer_loop_dispatch       PASSED
tests/test_v14_grpo.py::test_grpo_metrics_persist                   PASSED

8 passed in 1.24s
```

### Full Test Suite
```
Before v14 changes (baseline, git stash verified):
  2 failed, (pre-existing: test_create_trainer_config_updated_epochs, test_create_baseline_chart)

After v14 changes:
  2 failed, 1454 passed, 22 skipped, 12 warnings
  (same 2 pre-existing failures — no regression introduced)
```

---

## 遇到的問題與解決

### 問題 1: UnboundLocalError — `defaultdict` in `__init__`
**問題描述**:
- `trainer.py` line 774: `if red_empirical_success_weight > 0.0: from collections import defaultdict` — Python 在整個 `__init__` 函數 scope 中標記 `defaultdict` 為 local variable
- 當 condition False（預設 weight=0.0），line 797 的 `defaultdict(...)` 呼叫觸發 `UnboundLocalError`
- 這是 latent pre-existing bug，但導致 `TestGetDetectionMode` 系列在全套測試中大量失敗（+37 個失敗 vs baseline）

**解決方式**:
- 移除 line 774 的 `from collections import defaultdict`（module-level line 15 已有 `from collections import Counter, defaultdict, deque`）
- 1行修改，full suite 恢復正常

**影響**:
- 修復後 failed count: 2（pre-existing）vs 修復前 40（+1 regression）

### 問題 2: test_grpo_trainer_outer_loop_dispatch — AttributeError
**問題描述**:
- `_train_phase1()` 在 epoch 結束後呼叫 `_save_checkpoint()`，而 `_save_checkpoint()` 存取 `self.red_agent.save_checkpoint()`
- test 中未 mock `red_agent`，導致 `AttributeError`

**解決方式**:
- 在 test 中加入 `patch("src.training.trainer.AdversarialTrainer._save_checkpoint")`
- 加入 `trainer.red_agent = MagicMock()` 和 `trainer.blue_agent = MagicMock()`

### 問題 3: test_grpo_trainer_outer_loop_dispatch — TypeError
**問題描述**:
- `_check_early_stopping()` 比較 `current_metric > self.state.best_metric`，但 `state = MagicMock()` 回傳 MagicMock，無法與 float 比較

**解決方式**:
- 改用 `trainer.state = TrainingState()`（real dataclass，numeric defaults）

---

## Git 提交記錄

計畫的兩個 commit（尚未執行，等待主 Agent 指示）:

```
Commit 1: feat: v14 GRPO worker + lora_finetuner mode dispatch
  - src/training/lora_subprocess_worker_grpo.py (new)
  - src/training/lora_finetuner.py (train_grpo method)

Commit 2: feat: v14 trainer.py refactor + exp14 config + tests
  - src/training/trainer.py (TrainerConfig GRPO fields, _run_grpo_epoch, dispatch, bug fix)
  - experiments/exp7_vl7b_adversarial.py (GRPO field reading)
  - experiments/configs/exp14_grpo_pilot.yaml (new)
  - tests/test_v14_grpo.py (new, 8 tests)
```

---

## 效能考量

### VRAM Budget
- exp13 mini-pilot 實測: VL-3B GRPO with group_size=8 → 14.1 GB VRAM peak（A100 40GB 安全）
- Blue VL-7B frozen critic 在獨立 vLLM server（port 8001），GRPO worker 不載入 Blue

### Subprocess Isolation
- GRPO worker 用 `CUDA_VISIBLE_DEVICES` 隔離（與 SFT vision worker 相同模式）
- timeout 7200s 覆蓋 worst-case epoch（vs SFT 3600s）

---

## 待辦事項

### 需要主 Agent 協調
- [ ] 確認 server prompt HTML 是否需要包含 exp14 rollout server 啟動指令
- [ ] 確認 commit 後是否立即 push 或等整合審查

### 實驗執行前確認清單
- [ ] Qwen2.5-VL-3B-Instruct weights 在 server 上已快取（或 HF_HUB_OFFLINE 需關閉）
- [ ] 環境變數 `CUDA_VISIBLE_DEVICES=1` 正確指向 A100
- [ ] `data/red_agent_coldstart_sft_v5.jsonl` 路徑存在（warm-start weights）
- [ ] wandb API key 已設定（exp14 用 wandb logging）

---

**產出時間**: 2026-05-15
**開發人員**: Backend Engineer
**狀態**: 開發完成，等待審查與 commit 指示
