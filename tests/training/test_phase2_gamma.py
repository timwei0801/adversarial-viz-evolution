"""
Phase 2 Gamma Trainer — 單元測試

測試範圍:
1. GammaConfig.from_yaml() 載入
2. TrainingMetrics / EpochMetrics dataclass
3. Phase2GammaTrainer.train() — best-of-N 選擇邏輯
4. finetune 觸發條件
5. Checkpoint save/load (stub)
6. smoke-test flag (--smoke-test)
7. CLI smoke test (phase2_gamma.py --smoke-test)

所有測試在無 GPU 環境下執行（mock Pipeline / LoRAFineTuner / collector）。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

# ---- Repo root on sys.path ----
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner

# ---- Imports under test ----
from src.training.phase2_gamma_trainer import (
    EpochMetrics,
    GammaConfig,
    Phase2GammaTrainer,
    TrainingMetrics,
)

# ============================================================
# Fixtures
# ============================================================

YAML_CONFIG = """\
blue_checkpoint_path: "outputs/phase1/blue_v5"
blue_adapter_name: "blue-v5"
test_dataset_path: "data/phase2_test_datasets.jsonl"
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
wandb_project: "adversarial-viz-evolution"
wandb_run_name: "phase2-gamma-test"
"""


@pytest.fixture()
def yaml_config_file(tmp_path: Path) -> Path:
    p = tmp_path / "test_gamma.yaml"
    p.write_text(YAML_CONFIG)
    return p


@pytest.fixture()
def gamma_config(tmp_path: Path) -> GammaConfig:
    return GammaConfig(
        blue_checkpoint_path="",
        blue_adapter_name="blue-v5",
        test_dataset_path=Path("data/phase2_test_datasets.jsonl"),
        max_refinement_iterations=3,
        output_dir=tmp_path / "outputs" / "gamma",
        smoke_test=True,
        n_epochs=1,
        best_of_n=2,
        finetune_every_n_epochs=1,
    )


def _make_fake_result(reward_total: float) -> MagicMock:
    """建立假 Phase2Result，total reward 固定為給定值。"""
    result = MagicMock()
    result.rewards = {
        "total": reward_total,
        "no_misleading": reward_total,
        "chart_type_fit": reward_total,
        "visual_clarity": reward_total,
        "data_ink_ratio": reward_total,
        "aesthetic": reward_total,
        "accessibility": reward_total,
    }
    result.dataset_id = "ds_test"
    result.domain = "test"
    result.rationale = "test rationale"
    result.chart_config = {"chart_type": "bar"}
    return result


def _make_fake_pipeline(rewards_per_call: List[float]) -> MagicMock:
    """建立假 Phase2Pipeline，每次 run() 依序回傳不同 reward。"""
    call_count = [0]

    def _run(ds, use_critic=True):
        idx = call_count[0] % len(rewards_per_call)
        call_count[0] += 1
        return _make_fake_result(rewards_per_call[idx])

    pipeline = MagicMock()
    pipeline.run.side_effect = _run
    return pipeline


def _make_fake_collector() -> MagicMock:
    """建立假 Phase2EpisodeCollector。"""
    collector = MagicMock()
    collector.get_stats.return_value = {"total_episodes": 5}
    collector.total_episodes = 5
    collector.is_ready_for_finetune.return_value = True

    def _build_gamma_episode(dataset_id, epoch, candidates):
        # Mirror the real collector: pick best by total reward,
        # populate ChatML messages so trainer downstream stats work.
        best_idx = max(
            range(len(candidates)),
            key=lambda i: candidates[i].rewards.get("total", 0.0),
        )
        episode = MagicMock()
        episode.dataset_id = dataset_id
        episode.epoch = epoch
        episode.candidates = candidates
        episode.best_idx = best_idx
        episode.best_reward = candidates[best_idx].rewards.get("total", 0.0)
        episode.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": "asst"},
        ]
        return episode

    collector.build_gamma_episode.side_effect = _build_gamma_episode
    return collector


def _make_fake_finetuner() -> MagicMock:
    """建立假 LoRAFineTuner。"""
    finetuner = MagicMock(spec=LoRAFineTuner)
    finetuner.finetune.return_value = {
        "success": True,
        "training_loss": 0.42,
        "run_id": "test_run",
    }
    finetuner.should_finetune.return_value = True
    finetuner.get_history.return_value = [{"run_id": "test_run", "training_loss": 0.42}]
    finetuner.config = MagicMock()
    finetuner.config.finetune_every_n_epochs = 1
    finetuner.config.min_episodes_for_finetune = 1
    return finetuner


def _make_sample_datasets(n: int = 3) -> List[Dict[str, Any]]:
    return [
        {
            "id": f"ds_{i:03d}",
            "domain": "business",
            "data": {
                "columns": ["category", "value"],
                "rows": [["A", 10], ["B", 20], ["C", 15]],
            },
            "requirement": f"Show data {i}",
            "metadata": {"chart_hint": None, "expected_complexity": "low"},
        }
        for i in range(1, n + 1)
    ]


# ============================================================
# Tests: GammaConfig
# ============================================================


class TestGammaConfig:
    def test_default_values(self):
        cfg = GammaConfig()
        assert cfg.n_epochs == 30
        assert cfg.best_of_n == 4
        assert cfg.finetune_every_n_epochs == 5
        assert cfg.smoke_test is False

    def test_from_yaml(self, yaml_config_file: Path):
        cfg = GammaConfig.from_yaml(yaml_config_file)
        assert cfg.blue_adapter_name == "blue-v5"
        assert cfg.n_epochs == 30
        assert cfg.best_of_n == 4
        assert cfg.finetune_every_n_epochs == 5
        assert cfg.lora_config is not None
        assert cfg.lora_config.lora_r == 8
        assert cfg.lora_config.use_vision_model is True
        assert cfg.lora_config.backend == "vllm"

    def test_from_yaml_path_conversion(self, yaml_config_file: Path):
        cfg = GammaConfig.from_yaml(yaml_config_file)
        assert isinstance(cfg.test_dataset_path, Path)
        assert isinstance(cfg.output_dir, Path)

    def test_to_phase2config_fields(self, gamma_config: GammaConfig):
        """to_phase2config 應產出正確欄位（mock Phase2Config import）。"""
        mock_phase2_cfg_cls = MagicMock()
        mock_instance = MagicMock()
        mock_phase2_cfg_cls.return_value = mock_instance

        with patch(
            "src.training.phase2_gamma_trainer._import_phase2config",
            return_value=mock_phase2_cfg_cls,
        ):
            result = gamma_config.to_phase2config()

        mock_phase2_cfg_cls.assert_called_once_with(
            blue_checkpoint_path=gamma_config.blue_checkpoint_path,
            blue_adapter_name=gamma_config.blue_adapter_name,
            test_dataset_path=gamma_config.test_dataset_path,
            max_refinement_iterations=gamma_config.max_refinement_iterations,
            output_dir=gamma_config.output_dir,
            smoke_test=gamma_config.smoke_test,
        )


# ============================================================
# Tests: TrainingMetrics / EpochMetrics
# ============================================================


class TestTrainingMetrics:
    def test_epoch_metrics_to_dict(self):
        m = EpochMetrics(
            epoch=0,
            n_datasets=5,
            n_candidates_total=10,
            mean_reward=0.75,
            std_reward=0.05,
            dim_means={"no_misleading": 0.8},
            best_reward=0.85,
            worst_reward=0.65,
            elapsed_sec=3.2,
            finetune_triggered=True,
            finetune_result={"success": True, "training_loss": 0.4},
        )
        d = m.to_dict()
        assert d["epoch"] == 0
        assert d["mean_reward"] == 0.75
        assert d["finetune_triggered"] is True
        assert d["finetune_result"]["training_loss"] == 0.4

    def test_training_metrics_to_dict(self):
        tm = TrainingMetrics(
            total_epochs=10,
            per_epoch_mean_reward=[0.5, 0.6, 0.7],
            finetune_history=[{"run_id": "v1"}],
            final_mean_reward=0.7,
            improvement_vs_baseline=0.2,
        )
        d = tm.to_dict()
        assert d["total_epochs"] == 10
        assert d["improvement_vs_baseline"] == pytest.approx(0.2)
        assert len(d["per_epoch_mean_reward"]) == 3


# ============================================================
# Tests: Phase2GammaTrainer — best-of-N logic
# ============================================================


class TestBestOfNSelection:
    def test_best_candidate_selected(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """best-of-N 應選出 reward 最高的候選。"""
        gamma_config.output_dir = tmp_path / "out"
        # N=2，兩個候選 reward 分別 0.3 和 0.8 → 應選 0.8
        pipeline = _make_fake_pipeline([0.3, 0.8])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        # mock GammaEpisode capture
        captured_episodes: List[Any] = []
        collector.collect_gamma.side_effect = captured_episodes.append

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), MagicMock),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )

            # Manually patch _import_collector used inside train()
            mock_gamma_episode_cls = MagicMock()
            mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

            with patch(
                "src.training.phase2_gamma_trainer._import_collector",
                return_value=(MagicMock(), mock_gamma_episode_cls),
            ):
                metrics = trainer.train(_make_sample_datasets(1))

        # 1 epoch × 1 dataset × N=2 candidates = 2 pipeline.run() calls
        assert pipeline.run.call_count == 2
        assert metrics.total_epochs == 1

    def test_best_idx_is_highest_reward(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """確認 best_idx 真的對應最高 reward。"""
        gamma_config.output_dir = tmp_path / "out2"
        rewards = [0.1, 0.9, 0.5, 0.3]
        pipeline = _make_fake_pipeline(rewards)
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        gamma_config.best_of_n = 4  # override

        captured_best_rewards: List[float] = []

        original_collect = collector.collect_gamma.side_effect

        def _capture(episode):
            captured_best_rewards.append(episode.best_reward)

        collector.collect_gamma.side_effect = _capture

        mock_gamma_episode_cls = MagicMock()

        def _build_episode(**kw):
            ep = MagicMock()
            ep.best_reward = kw.get("best_reward", 0.0)
            ep.best_idx = kw.get("best_idx", 0)
            return ep

        mock_gamma_episode_cls.side_effect = _build_episode

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            metrics = trainer.train(_make_sample_datasets(1))

        # best reward among [0.1, 0.9, 0.5, 0.3] = 0.9
        assert metrics.final_mean_reward == pytest.approx(0.9)


# ============================================================
# Tests: finetune trigger
# ============================================================


class TestFinetuneTrigger:
    def test_finetune_called_when_epoch_interval_reached(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """smoke_test=True 時，每 epoch 都應觸發一次 finetune。"""
        gamma_config.output_dir = tmp_path / "ft_out"
        pipeline = _make_fake_pipeline([0.6, 0.7])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            metrics = trainer.train(_make_sample_datasets(2))

        # smoke_test=True → finetune 每 epoch 觸發，1 epoch → 呼叫 1 次
        finetuner.finetune.assert_called_once()

    def test_finetune_not_called_when_not_enough_episodes(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """collector.is_ready_for_finetune() 回傳 False 時不觸發 finetune。"""
        gamma_config.output_dir = tmp_path / "no_ft_out"
        pipeline = _make_fake_pipeline([0.5])
        collector = _make_fake_collector()
        collector.is_ready_for_finetune.return_value = False
        finetuner = _make_fake_finetuner()
        finetuner.should_finetune.return_value = False  # collector not ready

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            trainer.train(_make_sample_datasets(1))

        finetuner.finetune.assert_not_called()


# ============================================================
# Tests: checkpoint
# ============================================================


class TestCheckpoint:
    def test_checkpoint_saved_after_epoch(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """每個 epoch 後應在 checkpoints/ 目錄下存 JSON 檔。"""
        gamma_config.output_dir = tmp_path / "ckpt_out"
        pipeline = _make_fake_pipeline([0.7])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            trainer.train(_make_sample_datasets(1))

        ckpt_dir = gamma_config.output_dir / "checkpoints"
        ckpts = list(ckpt_dir.glob("checkpoint_epoch_*.json"))
        assert len(ckpts) >= 1, "At least one checkpoint file should be created"

        # 驗證 checkpoint 格式
        with open(ckpts[0], "r") as f:
            ckpt_data = json.load(f)
        assert "last_epoch" in ckpt_data
        assert "per_epoch_mean_reward" in ckpt_data

    def test_resume_starts_from_correct_epoch(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """set_resume_checkpoint 後 _load_checkpoint 應回傳 last_epoch + 1。"""
        gamma_config.output_dir = tmp_path / "resume_out"
        pipeline = _make_fake_pipeline([0.6])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        # 手動建立 checkpoint 檔
        ckpt_path = tmp_path / "ckpt.json"
        ckpt_path.write_text(
            json.dumps(
                {
                    "last_epoch": 4,
                    "per_epoch_mean_reward": [0.5, 0.55, 0.6, 0.62, 0.65],
                }
            )
        )

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            trainer.set_resume_checkpoint(ckpt_path)

            loaded_per_epoch: List[float] = []
            start = trainer._load_checkpoint(ckpt_path, loaded_per_epoch)

        assert start == 5  # last_epoch=4 → start_epoch=5
        assert len(loaded_per_epoch) == 5


# ============================================================
# Tests: results JSON output
# ============================================================


class TestResultsOutput:
    def test_results_json_saved(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """train() 應在 output_dir 下儲存 gamma_results.json。"""
        gamma_config.output_dir = tmp_path / "json_out"
        pipeline = _make_fake_pipeline([0.75, 0.80])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            metrics = trainer.train(_make_sample_datasets(2))

        results_path = gamma_config.output_dir / "gamma_results.json"
        assert results_path.exists(), "gamma_results.json should be created"

        with open(results_path, "r") as f:
            data = json.load(f)

        assert "total_epochs" in data
        assert "per_epoch_mean_reward" in data
        assert "final_mean_reward" in data
        assert "improvement_vs_baseline" in data
        assert "epoch_details" in data


# ============================================================
# Tests: CLI smoke test (subprocess)
# ============================================================


class TestCLISmokeTest:
    def test_smoke_test_exits_zero(self, tmp_path: Path):
        """
        執行 phase2_gamma.py --smoke-test 應正常結束（exit code 0）。

        此測試直接呼叫 CLI，需要 Backend A 的 phase2_pipeline.py 存在。
        若 Backend A 尚未交付，跳過此測試。
        """
        pipeline_path = _REPO_ROOT / "src" / "training" / "phase2_pipeline.py"
        collector_path = _REPO_ROOT / "src" / "training" / "phase2_episode_collector.py"

        if not pipeline_path.exists() or not collector_path.exists():
            pytest.skip(
                "Backend A 尚未交付 (phase2_pipeline.py / phase2_episode_collector.py)，"
                "跳過 CLI smoke test"
            )

        config_path = (
            _REPO_ROOT / "experiments" / "configs" / "phase2_gamma_v5critic.yaml"
        )
        if not config_path.exists():
            pytest.skip("Config file not found, skipping CLI smoke test")

        dataset_path = _REPO_ROOT / "data" / "phase2_test_datasets.jsonl"
        if not dataset_path.exists():
            pytest.skip("Dataset file not found, skipping CLI smoke test")

        result = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "experiments" / "phase2_gamma.py"),
                "--config",
                str(config_path),
                "--smoke-test",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            print("STDOUT:", result.stdout[-2000:])
            print("STDERR:", result.stderr[-2000:])

        assert result.returncode == 0, (
            f"CLI smoke test failed with exit code {result.returncode}\n"
            f"STDERR: {result.stderr[-1000:]}"
        )

        smoke_results = (
            _REPO_ROOT
            / "outputs"
            / "phase2"
            / "smoke_gamma"
            / "smoke_gamma_results.json"
        )
        assert smoke_results.exists(), "smoke_gamma_results.json should be created"

        with open(smoke_results, "r") as f:
            data = json.load(f)

        assert "per_epoch_mean_reward" in data
        assert len(data.get("epoch_details", [])) >= 1


# ============================================================
# Tests: trainer unit test using mocked dependencies (no Backend A)
# ============================================================


class TestTrainerUnit:
    """
    Unit tests that do NOT require Backend A's files.
    Uses fully mocked pipeline + collector.
    """

    def test_train_returns_training_metrics(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        gamma_config.output_dir = tmp_path / "unit_out"
        pipeline = _make_fake_pipeline([0.6, 0.7, 0.8])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            metrics = trainer.train(_make_sample_datasets(3))

        assert isinstance(metrics, TrainingMetrics)
        assert metrics.total_epochs == 1
        assert len(metrics.per_epoch_mean_reward) == 1
        assert 0.0 <= metrics.final_mean_reward <= 1.0

    def test_pipeline_run_called_correctly(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """每個 dataset 應被呼叫 best_of_n 次。"""
        gamma_config.output_dir = tmp_path / "call_out"
        gamma_config.best_of_n = 2
        n_datasets = 3
        pipeline = _make_fake_pipeline([0.5] * 100)
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            trainer.train(_make_sample_datasets(n_datasets))

        # 1 epoch × 3 datasets × N=2 = 6 calls
        assert pipeline.run.call_count == n_datasets * gamma_config.best_of_n

    def test_collect_gamma_called_once_per_dataset(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """每個 dataset 處理後應呼叫 collector.collect_gamma 一次。"""
        gamma_config.output_dir = tmp_path / "collect_out"
        n_datasets = 5
        pipeline = _make_fake_pipeline([0.5] * 100)
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            trainer.train(_make_sample_datasets(n_datasets))

        assert collector.collect_gamma.call_count == n_datasets

    def test_improvement_vs_baseline_calculation(
        self,
        gamma_config: GammaConfig,
        tmp_path: Path,
    ):
        """improvement_vs_baseline = final - baseline (epoch 0 mean)。"""
        gamma_config.output_dir = tmp_path / "improve_out"
        # N=2 candidates with these rewards for 1 dataset → best = max
        pipeline = _make_fake_pipeline([0.4, 0.6])
        collector = _make_fake_collector()
        finetuner = _make_fake_finetuner()

        mock_gamma_episode_cls = MagicMock()
        mock_gamma_episode_cls.side_effect = lambda **kw: MagicMock(**kw)

        with patch(
            "src.training.phase2_gamma_trainer._import_collector",
            return_value=(MagicMock(), mock_gamma_episode_cls),
        ):
            trainer = Phase2GammaTrainer(
                pipeline=pipeline,
                collector=collector,
                finetuner=finetuner,
                config=gamma_config,
            )
            metrics = trainer.train(_make_sample_datasets(1))

        # 1 epoch → baseline == final
        assert metrics.improvement_vs_baseline == pytest.approx(0.0)
