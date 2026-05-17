# Phase 2 實作規劃文件

**日期**：2026-05-02
**作者**：Tech Lead
**前置文件**：
- `docs/thesis/phase2_strategy.md` — α + γ 雙軌策略
- `docs/decisions/2026-05-01-phase2-architecture.md` — 9 個已定技術決策
**狀態**：已定，交 Backend Engineer 實作

---

## 目錄

1. [技術判斷紀錄](#1-技術判斷紀錄)
2. [模組分工表](#2-模組分工表)
3. [關鍵 API 簽章](#3-關鍵-api-簽章)
4. [Smoke Test 行為定義](#4-smoke-test-行為定義)
5. [測試策略](#5-測試策略)
6. [Git Commit 規劃](#6-git-commit-規劃)
7. [不在範圍內的事](#7-不在範圍內的事)
8. [附錄：測試資料集生成腳本範本](#附錄測試資料集生成腳本範本)

---

## 1. 技術判斷紀錄

在閱讀既有程式碼後，針對任務中提出的四個待判斷事項做出以下決定：

### 1.1 α 的「無 Critic」對照組接法

**結論：使用 `generator.set_critic(None)` + 在 Pipeline 傳入 `use_critic=False` flag 控制流程。**

理由：
- `GeneratorAgent.generate()` 中條件是 `if self.critic and self.config.use_critic_feedback`，兩個條件都要滿足才進入 refinement loop。
- `config.use_critic_feedback` 是 `GeneratorConfig` 的欄位，修改它會改變 agent 的持久狀態，不適合用在 per-run 開關。
- 正確做法：在 `Phase2Pipeline` 層傳入 `use_critic: bool` 參數。當 `use_critic=False` 時，Pipeline **不呼叫 `generator.set_critic()`**（保持 `critic=None`），generator.generate() 就不進入 refinement loop。
- 這樣 GeneratorAgent 本身無需修改，符合「不動 Phase 1 code」約束。

### 1.2 測試資料集（50-100 條）的生成方案

**結論：Mac 端先跑 hybrid LLM-generate + rule-validate 腳本，產出 JSONL；server 端不用另外準備。**

理由：
- ChartQA test set 在 server 才有，但其格式是 QA pair，不完全符合本專案 `{data: CSV, requirement: str}` 格式。
- Mac 端用腳本（詳見附錄）呼叫本地 LLM（或 Claude API）批次生成 80 條，涵蓋 4 個 domain × 20 條。
- 生成後跑 rule-based validator 過濾掉格式錯誤的條目，確保每條都有合法 CSV + requirement。
- 生成腳本路徑：`scripts/generate_phase2_datasets.py`，輸出：`src/data/phase2_test_datasets.jsonl`。

### 1.3 γ 的 Generator LoRA 接法（務實 fallback）

**結論：γ 第一版使用「SFT 資料收集 + Phase 1 LoRAFineTuner reuse」方案，Generator 端不需要改 agent.py。**

分析：
- `LoRAFineTuner.finetune(collector, epoch)` 的 `collector` 參數型別是 `EpisodeCollectorProtocol`，只要實作 `total_episodes / is_ready_for_finetune / get_stats / save_jsonl` 就能接上。
- `LoRAFineTuner` 的 vLLM 路徑（`backend="vllm"`）會把訓練資料寫成 ChatML JSONL 然後跑 subprocess，subprocess 訓練後存 adapter，再用 `SyncVLLMClient.register_adapter(name, adapter_path)` 動態載入。
- γ 的 Generator 不需要「真正的 LLM forward」也能跑 SFT：
  1. Episode collector 把 best-of-N 選出的 `(requirement, best_chart_config, rationale)` 轉成 ChatML format（system prompt + user request + assistant rationale）。
  2. 用 LoRAFineTuner 訓練這個 SFT data，讓 LLM 學習「什麼 rationale 對應好的 chart config」。
  3. Generator 端的 generate() 流程不變，LoRA 只影響 LLM backbone（若 generator 改用 LLM-driven，可在後續版本接上）。
- 這樣 γ 的「自進化」體現在：LLM 學會產生更好的 rationale → 若未來 Generator 改用 LLM-driven forward，效果直接提升。論文可以誠實說明這是「rationale-level self-evolution」。

**LoRAConfig 給 γ 的覆寫值**（需在 `phase2_gamma_v5critic.yaml` 設定）：
```yaml
base_model: unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit
use_vision_model: true
backend: vllm
lora_r: 8
lora_alpha: 16
finetune_every_n_epochs: 5
min_episodes_for_finetune: 20  # phase2 dataset 小，調低門檻
training_device: "1"
```

### 1.4 6 維度 reward clamp 的 Pipeline 層處理

**結論：Pipeline 層不需要再 clamp 一次，但要在日誌驗收時加 assert。**

分析：
- `RewardCalculator.calculate()` 的總分有 `max(0.0, min(1.0, total))`。
- 各維度個別函式：`chart_type_fit` / `visual_clarity` / `data_ink_ratio` / `aesthetic` / `accessibility` 都在 return 前有 `max(0.0, min(1.0, score))` 或等效處理。
- `no_misleading` 回傳 0.1 / 0.3 / 0.5 / 0.6 / 1.0 這幾個固定值，天然在 [0,1]。
- 決策：Pipeline 層在 `Phase2Result` 寫入前加一行 assertion（dev mode）而非強制 clamp，這樣若 reward.py 未來出現 bug 能立即偵測到，而不是被 silent clamp 掉：

```python
# in phase2_pipeline.py
for dim, val in rewards.items():
    assert 0.0 <= val <= 1.0, f"Reward out of range: {dim}={val}"
```

---

## 2. 模組分工表

### 2.1 檔案清單與職責

| 路徑 | 類型 | 職責 | 依賴 |
|------|------|------|------|
| `src/training/phase2_pipeline.py` | 共用核心 | Generator + Critic + Reward 串接，單筆 dataset 的端對端推論 | GeneratorAgent, BlueAgent, RewardCalculator |
| `src/training/phase2_episode_collector.py` | 共用收集器 | 收集 (dataset, chart_config, reward) episode，支援 α 簡化版與 γ 完整版；實作 EpisodeCollectorProtocol | Phase2Pipeline, LoRAFineTuner |
| `src/training/phase2_alpha_runner.py` | α 獨有 | 批次跑 test_datasets，兩組（有/無 critic）對比，輸出結果 JSON | Phase2Pipeline, Phase2EpisodeCollector |
| `src/training/phase2_gamma_trainer.py` | γ 獨有 | 多 epoch 訓練 loop，best-of-N 採樣，呼叫 LoRAFineTuner | Phase2Pipeline, Phase2EpisodeCollector, LoRAFineTuner |
| `experiments/phase2_alpha.py` | α 主腳本 | CLI 入口，解析 config yaml，呼叫 AlphaRunner | phase2_alpha_runner |
| `experiments/phase2_gamma.py` | γ 主腳本 | CLI 入口，解析 config yaml，呼叫 GammaTrainer | phase2_gamma_trainer |
| `experiments/configs/phase2_alpha_v4critic.yaml` | 設定 | α 用 v4 Blue checkpoint | — |
| `experiments/configs/phase2_alpha_v5critic.yaml` | 設定 | α 用 v5 Blue checkpoint（主結果） | — |
| `experiments/configs/phase2_gamma_v5critic.yaml` | 設定 | γ 用 v5 Blue，30 epochs，best-of-N=4 | — |
| `src/data/phase2_test_datasets.jsonl` | 資料 | 80 條測試資料集（4 domain × 20 條） | — |
| `scripts/generate_phase2_datasets.py` | 生成腳本 | 呼叫 LLM 生成 + 規則驗證 | — |
| `tests/training/test_phase2_pipeline.py` | 測試 | phase2_pipeline 單元測試 | — |
| `tests/training/test_phase2_alpha.py` | 測試 | alpha_runner 單元測試 | — |
| `tests/training/test_phase2_gamma.py` | 測試 | gamma_trainer 單元測試 | — |
| `tests/training/test_phase2_episode_collector.py` | 測試 | episode_collector 單元測試 | — |

### 2.2 模組間關係圖

```
experiments/phase2_alpha.py
        │
        └─→ Phase2AlphaRunner
                │
                ├─→ Phase2Pipeline (每個 dataset)
                │       ├─→ GeneratorAgent.generate()
                │       ├─→ BlueAgent.evaluate()     ← Phase 1 checkpoint
                │       └─→ RewardCalculator.calculate()
                │
                └─→ Phase2EpisodeCollector (alpha mode)
                        └─→ 輸出 results JSON

experiments/phase2_gamma.py
        │
        └─→ Phase2GammaTrainer
                │
                ├─→ Phase2Pipeline (每個 dataset × N candidates)
                ├─→ Phase2EpisodeCollector (gamma mode)
                │       └─→ save_jsonl() → ChatML JSONL
                └─→ LoRAFineTuner.finetune(collector, epoch)
                        └─→ subprocess → adapter → vLLM register
```

---

## 3. 關鍵 API 簽章

### 3.1 Dataclasses

```python
# src/training/phase2_pipeline.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Phase2Config:
    """Phase 2 共用設定，α 和 γ 都讀這個基礎段。"""
    blue_checkpoint_path: str           # Phase 1 Blue LoRA adapter 路徑
    blue_adapter_name: str              # vLLM 載入時用的 adapter 名稱
    test_dataset_path: Path = Path("src/data/phase2_test_datasets.jsonl")
    max_refinement_iterations: int = 3  # Generator refinement loop 上限
    output_dir: Path = Path("outputs/phase2")
    smoke_test: bool = False            # True 時 mock 所有 LLM/LoRA 呼叫


@dataclass
class Phase2Result:
    """單筆 dataset 的推論結果。"""
    dataset_id: str
    domain: str
    used_critic: bool
    chart_config: Dict[str, Any]        # ChartConfig.to_dict()
    rationale: str
    refinement_iterations: int
    rewards: Dict[str, float]           # 6 dim + total
    critique: Optional[Dict[str, Any]]  # CritiqueResult.to_dict() or None
    elapsed_sec: float

    def to_dict(self) -> Dict[str, Any]: ...
```

```python
# src/training/phase2_episode_collector.py

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AlphaEpisode:
    """α track 的單筆 episode（用於分析，不訓練 LoRA）。"""
    dataset_id: str
    with_critic_result: "Phase2Result"
    without_critic_result: "Phase2Result"
    reward_gain: float  # with_critic.total - without_critic.total


@dataclass
class GammaEpisode:
    """γ track 的單筆 episode（best-of-N 選出，用於 SFT）。"""
    dataset_id: str
    epoch: int
    candidates: List["Phase2Result"]    # N 個候選
    best_idx: int
    best_reward: float
    # ChatML format，供 LoRAFineTuner 訓練用
    messages: List[Dict[str, str]]      # [{"role": "system", ...}, ...]
```

### 3.2 Phase2Pipeline

```python
# src/training/phase2_pipeline.py

class Phase2Pipeline:
    """
    Generator + Critic + RewardCalculator 的端對端串接。
    α 和 γ 都使用這個 class，差異在呼叫參數。
    """

    def __init__(
        self,
        generator: GeneratorAgent,
        reward_calc: RewardCalculator,
        config: Phase2Config,
        critic: Optional[BlueAgent] = None,  # None = 無 critic 對照組
    ) -> None: ...

    def run(
        self,
        dataset_record: Dict[str, Any],  # phase2_test_datasets.jsonl 的一筆
        use_critic: bool = True,          # False = 不進 refinement loop
    ) -> Phase2Result:
        """
        執行單筆推論。
        1. 解析 dataset_record 取得 data (DataFrame) 和 requirement (str)
        2. 若 use_critic=True 且 self.critic is not None：
               generator.set_critic(self.critic)
           否則：
               generator.set_critic(None)
        3. result = generator.generate(data, requirement)
        4. critique = self.critic.evaluate(...) if use_critic else None
        5. rewards = self.reward_calc.calculate(result.config, data, critique)
        6. assert all rewards in [0, 1]
        7. 回傳 Phase2Result
        """
        ...

    @classmethod
    def from_config(cls, config: Phase2Config) -> "Phase2Pipeline":
        """工廠方法：根據 config 建立 Pipeline（含 Blue checkpoint 載入）。"""
        ...
```

### 3.3 Phase2EpisodeCollector

```python
# src/training/phase2_episode_collector.py

class Phase2EpisodeCollector:
    """
    收集 Phase 2 episodes。
    實作 EpisodeCollectorProtocol，可直接傳入 LoRAFineTuner.finetune()。
    """

    def __init__(
        self,
        mode: str,           # "alpha" 或 "gamma"
        output_dir: Path,
        min_episodes: int = 20,
    ) -> None: ...

    # --- EpisodeCollectorProtocol 必要實作 ---

    @property
    def total_episodes(self) -> int: ...

    def is_ready_for_finetune(self) -> bool:
        """total_episodes >= min_episodes。"""
        ...

    def get_stats(self) -> Dict[str, Any]: ...

    def save_jsonl(self, output_path: Optional[Path] = None) -> Path:
        """
        將 gamma episodes 轉成 ChatML JSONL 並存檔。
        alpha mode 呼叫此方法會 raise RuntimeError（alpha 不訓練）。
        """
        ...

    # --- α track 專用 ---

    def collect_alpha(
        self,
        episode: "AlphaEpisode",
    ) -> None:
        """新增一筆 α episode。"""
        ...

    def get_alpha_summary(self) -> Dict[str, Any]:
        """
        回傳 α 分析結果：
        - mean/std of reward_gain
        - per-dimension delta
        - win rate (with_critic 贏的比例)
        """
        ...

    # --- γ track 專用 ---

    def collect_gamma(
        self,
        episode: "GammaEpisode",
    ) -> None:
        """新增一筆 γ episode（best-of-N 選出的）。"""
        ...

    def _build_chatml_messages(
        self,
        episode: "GammaEpisode",
    ) -> List[Dict[str, str]]:
        """
        把 best chart config + rationale 轉成 ChatML 格式：
        [
          {"role": "system", "content": SYSTEM_PROMPT},
          {"role": "user",   "content": f"Data: {csv_str}\nRequirement: {req}"},
          {"role": "assistant", "content": best_rationale},
        ]
        """
        ...
```

### 3.4 Phase2AlphaRunner

```python
# src/training/phase2_alpha_runner.py

class Phase2AlphaRunner:
    """
    α track：無訓練推論，對比有/無 critic 的品質差異。
    """

    def __init__(
        self,
        pipeline_with_critic: Phase2Pipeline,    # critic 已設定
        pipeline_without_critic: Phase2Pipeline, # critic=None
        collector: Phase2EpisodeCollector,       # mode="alpha"
        config: Phase2Config,
    ) -> None: ...

    def run(
        self,
        datasets: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        對每筆 dataset 跑兩次（有/無 critic），收集 episodes，
        輸出 summary JSON 到 output_path。
        回傳 summary dict（含 per-dimension stats）。
        """
        ...

    @classmethod
    def from_config(cls, config: Phase2Config) -> "Phase2AlphaRunner":
        """工廠方法：根據 config 建立兩個 Pipeline 並初始化 Runner。"""
        ...
```

### 3.5 Phase2GammaTrainer

```python
# src/training/phase2_gamma_trainer.py

@dataclass
class GammaConfig(Phase2Config):
    """γ 專用設定，繼承 Phase2Config。"""
    n_epochs: int = 30
    best_of_n: int = 4              # 每筆 dataset 取 N 個候選
    finetune_every_n_epochs: int = 5
    lora_config: Optional["LoRAConfig"] = None  # None 時用預設值


class Phase2GammaTrainer:
    """
    γ track：多 epoch best-of-N SFT 訓練。
    """

    def __init__(
        self,
        pipeline: Phase2Pipeline,
        collector: Phase2EpisodeCollector,   # mode="gamma"
        finetuner: "LoRAFineTuner",
        config: GammaConfig,
    ) -> None: ...

    def train(
        self,
        datasets: List[Dict[str, Any]],
    ) -> "TrainingMetrics":
        """
        主訓練 loop：
        for epoch in range(config.n_epochs):
            for ds in datasets:
                candidates = [pipeline.run(ds) for _ in range(config.best_of_n)]
                best = max(candidates, key=lambda r: r.rewards["total"])
                episode = GammaEpisode(candidates=candidates, best=best, ...)
                collector.collect_gamma(episode)
            if finetuner.should_finetune(epoch, collector):
                finetuner.finetune(collector, epoch)
        """
        ...

    @classmethod
    def from_config(cls, config: GammaConfig) -> "Phase2GammaTrainer":
        """工廠方法。"""
        ...


@dataclass
class TrainingMetrics:
    """γ 訓練結果摘要。"""
    total_epochs: int
    per_epoch_mean_reward: List[float]
    finetune_history: List[Dict[str, Any]]  # LoRAFineTuner.get_history()
    final_mean_reward: float
    improvement_vs_baseline: float  # epoch 0 vs last epoch delta
```

### 3.6 Blue checkpoint 載入方式

`BlueAgent` 沒有 `load_lora_adapter` 方法（架構設計決策 4 文件有誤，實際上是透過 vLLM client 的 `register_adapter` 機制）。正確載入方式如下：

```python
from src.llm.vllm_client import SyncVLLMClient
from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

# Step 1：建立帶 vLLM client 的 BlueAgent
vllm_client = SyncVLLMClient(base_url="http://localhost:8001", model="Qwen/Qwen2.5-VL-7B-Instruct")
blue = BlueAgent(config=BlueAgentConfig(), llm_client=vllm_client)
blue.set_llm_client(vllm_client)

# Step 2：透過 vLLM client 動態載入 Phase 1 LoRA adapter
vllm_client.register_adapter(
    name="blue-v5",  # adapter 名稱，對應 vLLM request 中的 model 欄位
    adapter_path="/path/to/outputs/exp6sysopt_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/v5",
)

# Step 3：切換 vllm_client.model 到 adapter 名稱
vllm_client.model = "blue-v5"

# Step 4：接上 generator
generator.set_critic(blue)
```

`Phase2Pipeline.from_config()` 工廠方法應封裝上述步驟。Smoke test 時用 `MagicMock` 直接跳過整段。

### 3.7 Smoke test Mock 設計

```python
# tests/training/test_phase2_pipeline.py（示範）

from unittest.mock import MagicMock, patch
import pandas as pd
from src.training.phase2_pipeline import Phase2Pipeline, Phase2Config
from src.training.reward import RewardCalculator

def make_fake_critique():
    """建立假 CritiqueResult。"""
    critique = MagicMock()
    critique.is_good = True
    critique.has_issues = False
    critique.issues = []
    critique.score = 0.9
    critique.severity_score = 0.1
    critique.feedback = "Good chart"
    critique.to_dict.return_value = {"is_good": True, "score": 0.9}
    return critique

def make_fake_generator_result(chart_config):
    """建立假 GenerationResult。"""
    result = MagicMock()
    result.config = chart_config
    result.rationale = "Bar chart suits categorical comparison."
    result.iterations = 0
    result.final_critique = None
    return result

def test_pipeline_run_with_mock():
    """Smoke test：Pipeline 不需要真實 LLM 或 GPU。"""
    # 準備 mock generator
    mock_generator = MagicMock()
    mock_chart_config = MagicMock()
    mock_chart_config.to_dict.return_value = {"chart_type": "bar"}
    mock_generator.generate.return_value = make_fake_generator_result(mock_chart_config)

    # 準備 mock critic
    mock_critic = MagicMock()
    mock_critic.evaluate.return_value = make_fake_critique()

    # 真實 RewardCalculator（不需要 GPU）
    reward_calc = RewardCalculator()

    config = Phase2Config(
        blue_checkpoint_path="",
        blue_adapter_name="blue-v5",
        smoke_test=True,
    )
    pipeline = Phase2Pipeline(
        generator=mock_generator,
        reward_calc=reward_calc,
        config=config,
        critic=mock_critic,
    )

    dataset_record = {
        "id": "ds_smoke_001",
        "domain": "business",
        "data": "category,value\nA,10\nB,20\nC,15",
        "requirement": "Compare revenue by category",
    }

    result = pipeline.run(dataset_record, use_critic=True)

    assert result.dataset_id == "ds_smoke_001"
    assert 0.0 <= result.rewards["total"] <= 1.0
    assert result.used_critic is True
    mock_generator.generate.assert_called_once()
    mock_critic.evaluate.assert_called_once()
```

---

## 4. Smoke Test 行為定義

### 4.1 Alpha Smoke Test

執行方式：
```bash
/Users/weiqihong/miniconda3/envs/adviz/bin/python experiments/phase2_alpha.py \
    --config experiments/configs/phase2_alpha_v5critic.yaml \
    --smoke-test
```

`--smoke-test` flag 行為：
- `Phase2Config.smoke_test = True`
- `Phase2Pipeline.from_config()` 跳過 vLLM 連線，直接建立 MagicMock critic（回傳固定 fake CritiqueResult）
- `Phase2Pipeline.from_config()` 跳過 Blue checkpoint 載入
- 只跑 5 筆（從 test_datasets 取前 5 筆）
- 每筆跑兩次（有/無 critic），共 10 次 pipeline.run()
- 輸出 `outputs/phase2/smoke_alpha_results.json`

**驗收條件**：
- 程序正常結束（exit code 0）
- 6 維度 reward 數值都在 [0.0, 1.0]
- `smoke_alpha_results.json` 存在且包含 5 筆 episode
- `with_critic` 與 `without_critic` 的 total reward 有數值差異（不強制方向）

### 4.2 Gamma Smoke Test

執行方式：
```bash
/Users/weiqihong/miniconda3/envs/adviz/bin/python experiments/phase2_gamma.py \
    --config experiments/configs/phase2_gamma_v5critic.yaml \
    --smoke-test
```

`--smoke-test` flag 行為：
- `GammaConfig.smoke_test = True`，`n_epochs = 1`，`best_of_n = 2`
- 只跑 5 筆 dataset
- Mock critic（同 α）
- Mock LoRAFineTuner：`finetuner.finetune()` 不實際跑 subprocess，直接回傳 `{"success": True, "training_loss": 0.5}`
- `finetune_every_n_epochs = 1`（讓 smoke test 必定觸發一次 finetune 路徑）
- 輸出 `outputs/phase2/smoke_gamma_results.json`

**驗收條件**：
- 程序正常結束（exit code 0）
- 1 個 epoch、5 筆 dataset、每筆 N=2，共 10 次 pipeline.run()
- collector 有 5 筆 GammaEpisode
- `finetuner.finetune()` 被呼叫一次
- `smoke_gamma_results.json` 包含 per-epoch reward 紀錄

---

## 5. 測試策略

### 5.1 測試檔案對應關係

| 測試檔案 | 測試目標 | 重點測項 |
|---------|---------|---------|
| `tests/training/test_phase2_pipeline.py` | Phase2Pipeline | run() 有/無 critic；rewards clamp assert；dataset record 解析；工廠方法 smoke_test=True |
| `tests/training/test_phase2_alpha.py` | Phase2AlphaRunner | run() 輸出格式；summary stats 計算；smoke_test flag；output JSON 結構 |
| `tests/training/test_phase2_gamma.py` | Phase2GammaTrainer | best-of-N 選擇邏輯；finetune 觸發條件；TrainingMetrics 結構；smoke_test flag |
| `tests/training/test_phase2_episode_collector.py` | Phase2EpisodeCollector | collect_alpha/gamma；get_alpha_summary 計算；save_jsonl ChatML 格式；EpisodeCollectorProtocol 相容性 |

### 5.2 Mock 原則

| 元件 | Mock 方式 | 理由 |
|------|----------|------|
| BlueAgent.evaluate() | MagicMock 回傳固定 CritiqueResult | 不依賴 vLLM server |
| GeneratorAgent.generate() | MagicMock 回傳固定 GenerationResult | 不依賴 LLM |
| LoRAFineTuner.finetune() | MagicMock 回傳 `{"success": True}` | 不依賴 GPU/Unsloth |
| RewardCalculator.calculate() | **不 mock**，用真實實作 | 純 Python 計算，無外部依賴 |
| pd.DataFrame parsing | 用真實 CSV string | 驗證資料解析邏輯 |

### 5.3 覆蓋率目標

- 新增 code 整體覆蓋率目標：**≥ 80%**
- 執行方式：
```bash
/Users/weiqihong/miniconda3/envs/adviz/bin/pytest \
    tests/training/test_phase2_*.py \
    --cov=src/training/phase2_pipeline \
    --cov=src/training/phase2_alpha_runner \
    --cov=src/training/phase2_gamma_trainer \
    --cov=src/training/phase2_episode_collector \
    --cov-report=term-missing \
    -v
```

### 5.4 不需要測試的邊界

- BlueAgent 本身（已有既有測試）
- RewardCalculator 本身（已有既有測試）
- LoRAFineTuner 本身（已有既有測試）
- 實際 GPU / vLLM 路徑（server 端人工驗收）

---

## 6. Git Commit 規劃

拆 5 個 logical commit，順序如下：

### Commit 1：共用 Pipeline + Episode Collector

```
feat(phase2): add Phase2Pipeline and Phase2EpisodeCollector

- src/training/phase2_pipeline.py
- src/training/phase2_episode_collector.py
- src/data/phase2_test_datasets.jsonl (初始 80 條)
- scripts/generate_phase2_datasets.py
```

### Commit 2：α track（Runner + 腳本 + Config）

```
feat(phase2): add alpha runner, script, and configs

- src/training/phase2_alpha_runner.py
- experiments/phase2_alpha.py
- experiments/configs/phase2_alpha_v4critic.yaml
- experiments/configs/phase2_alpha_v5critic.yaml
```

### Commit 3：γ track（Trainer + 腳本 + Config）

```
feat(phase2): add gamma trainer, script, and config

- src/training/phase2_gamma_trainer.py
- experiments/phase2_gamma.py
- experiments/configs/phase2_gamma_v5critic.yaml
```

### Commit 4：測試

```
test(phase2): add unit tests for all phase2 modules

- tests/training/test_phase2_pipeline.py
- tests/training/test_phase2_alpha.py
- tests/training/test_phase2_gamma.py
- tests/training/test_phase2_episode_collector.py
```

### Commit 5：文件更新（本文件 + server execution prompt）

```
docs(phase2): add implementation ADR and server execution prompt

- docs/decisions/2026-05-02-phase2-implementation.md
- docs/prompts/phase2_server_execution.md
```

**Commit 順序**：1 → 4 可以在加完 commit 1 後先執行 commit 4 驗收 pipeline 測試，再進行 commit 2 和 3。不需要等全部完成才 push。

---

## 7. 不在範圍內的事

以下是明確排除的工作：

| 禁止事項 | 理由 |
|---------|------|
| 修改 `src/agents/blue_agent/agent.py` | Phase 1 已完成模組，不能破壞既有功能 |
| 修改 `src/agents/red_agent/` | 同上 |
| 修改 `src/training/trainer.py` | Phase 1 訓練框架，不能改動 |
| 修改 `src/training/lora_finetuner.py` | Reuse 即可，不修改 |
| 修改 `src/agents/generator/agent.py` | generator.set_critic(None) 即可控制流程，不需改 |
| 實際跑 LoRA 訓練（Mac 端） | 無 GPU，只跑 smoke test |
| 修改 .env 檔案 | 包含 API 金鑰，禁止修改 |
| 修改論文 docx | 不在程式碼範圍 |
| 實作 DPO 或 PPO | 決策 7 已定：第一版用 SFT best-of-N |
| 加入新的 reward 維度 | 決策 5 已定：沿用既有 6 維度 |

---

## 附錄：測試資料集生成腳本範本

`scripts/generate_phase2_datasets.py` 的骨架，Backend Engineer 可直接填充 LLM 呼叫邏輯：

```python
"""
Phase 2 Test Dataset Generator

生成 80 條測試資料集，涵蓋 4 個 domain：
- business: 銷售、收入、市佔
- timeseries: 股價、用戶數、溫度
- scientific: 實驗結果、統計分布
- demographics: 人口、教育、健康

輸出格式（JSONL）：
{
  "id": "ds_001",
  "domain": "business",
  "data": "csv string",
  "requirement": "natural language requirement",
  "metadata": {
    "chart_hint": null,         # 可選，給定 chart type hint
    "expected_complexity": "medium"  # low / medium / high
  }
}

Usage:
    python scripts/generate_phase2_datasets.py \
        --output src/data/phase2_test_datasets.jsonl \
        --n-per-domain 20
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---- Domain templates ----
# 每個 domain 有固定的 schema 變體，搭配隨機生成的數字

DOMAIN_TEMPLATES = {
    "business": [
        {
            "schema": ["category", "revenue_q1", "revenue_q2", "revenue_q3", "revenue_q4"],
            "categories": ["Electronics", "Clothing", "Food", "Books", "Sports"],
            "requirement_templates": [
                "Compare quarterly revenue trends across product categories",
                "Show which product category has the highest annual revenue",
                "Visualize the seasonal revenue pattern for each category",
            ],
        },
        # ... 更多 schema 變體
    ],
    "timeseries": [
        {
            "schema": ["month", "active_users", "new_users"],
            "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            "requirement_templates": [
                "Show the monthly trend of active users over the year",
                "Compare new user acquisition vs total active users",
            ],
        },
    ],
    "scientific": [
        {
            "schema": ["condition", "mean_score", "std_dev", "n_samples"],
            "conditions": ["Control", "Treatment_A", "Treatment_B", "Treatment_C"],
            "requirement_templates": [
                "Compare the effect of different experimental conditions on the outcome",
                "Show the distribution and variability across conditions",
            ],
        },
    ],
    "demographics": [
        {
            "schema": ["age_group", "population", "education_pct", "income_median"],
            "age_groups": ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            "requirement_templates": [
                "Show the relationship between age group and educational attainment",
                "Compare income levels across different age groups",
            ],
        },
    ],
}


def generate_csv_from_template(template: Dict[str, Any], seed: int) -> str:
    """根據 template 生成隨機 CSV string。"""
    rng = random.Random(seed)
    schema = template["schema"]
    rows: List[List[Any]] = [schema]

    # 取得 categorical column（第一欄）的 values
    first_col = schema[0]
    categories_key = first_col + "s" if first_col + "s" in template else None
    if categories_key:
        categories = template[categories_key]
    else:
        # fallback
        categories = [f"Group_{i}" for i in range(5)]

    for cat in categories:
        row = [cat]
        for col in schema[1:]:
            if "pct" in col:
                row.append(round(rng.uniform(20, 80), 1))
            elif "std" in col:
                row.append(round(rng.uniform(0.5, 5.0), 2))
            elif "n_" in col:
                row.append(rng.randint(30, 500))
            else:
                row.append(round(rng.uniform(100, 10000), 2))
        rows.append(row)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(rows)
    return buf.getvalue().strip()


def validate_record(record: Dict[str, Any]) -> bool:
    """驗證一筆 dataset record 格式是否正確。"""
    required_keys = {"id", "domain", "data", "requirement"}
    if not required_keys.issubset(record.keys()):
        return False
    # 驗證 CSV 可解析
    try:
        reader = csv.reader(io.StringIO(record["data"]))
        rows = list(reader)
        if len(rows) < 2:
            return False
    except Exception:
        return False
    return True


def generate_datasets(n_per_domain: int, output_path: Path) -> None:
    """生成並驗證所有 datasets，寫入 JSONL。"""
    records: List[Dict[str, Any]] = []
    counter = 1

    for domain, templates in DOMAIN_TEMPLATES.items():
        per_template = max(1, n_per_domain // len(templates))

        for template in templates:
            for i in range(per_template):
                seed = hash(f"{domain}_{id(template)}_{i}") % (2**31)
                csv_str = generate_csv_from_template(template, seed)
                req_templates = template.get("requirement_templates", ["Visualize this data"])
                requirement = req_templates[i % len(req_templates)]

                record = {
                    "id": f"ds_{counter:03d}",
                    "domain": domain,
                    "data": csv_str,
                    "requirement": requirement,
                    "metadata": {
                        "chart_hint": None,
                        "expected_complexity": "medium",
                    },
                }

                if validate_record(record):
                    records.append(record)
                    counter += 1
                else:
                    print(f"[WARN] Invalid record skipped: {record['id']}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Generated {len(records)} records -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("src/data/phase2_test_datasets.jsonl"))
    parser.add_argument("--n-per-domain", type=int, default=20)
    args = parser.parse_args()
    generate_datasets(args.n_per_domain, args.output)
```

**注意**：上述腳本使用規則式隨機生成，不需要 LLM API。若需要更自然的 requirement 文字，可在 `requirement_templates` 列表中手動補充，或用 Claude API batch 生成後再 merge。

---

## 附錄 B：YAML Config 格式範本

```yaml
# experiments/configs/phase2_alpha_v5critic.yaml
blue_checkpoint_path: "outputs/exp6sysopt_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/v5"
blue_adapter_name: "blue-v5"
test_dataset_path: "src/data/phase2_test_datasets.jsonl"
max_refinement_iterations: 3
output_dir: "outputs/phase2/alpha_v5critic"
smoke_test: false

# experiments/configs/phase2_gamma_v5critic.yaml
blue_checkpoint_path: "outputs/exp6sysopt_vl7b_adversarial/blue-agent-evolved_lora_checkpoints_seed42/v5"
blue_adapter_name: "blue-v5"
test_dataset_path: "src/data/phase2_test_datasets.jsonl"
max_refinement_iterations: 3
output_dir: "outputs/phase2/gamma_v5critic"
smoke_test: false
n_epochs: 30
best_of_n: 4
finetune_every_n_epochs: 5
lora:
  base_model: "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"
  use_vision_model: true
  backend: "vllm"
  lora_r: 8
  lora_alpha: 16
  training_device: "1"
  min_episodes_for_finetune: 20
```
