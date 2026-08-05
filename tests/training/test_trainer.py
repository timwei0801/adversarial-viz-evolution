"""
Adversarial Trainer Tests

測試對抗訓練迴圈的各個組件。
Issue #12: 實作對抗訓練迴圈
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agents.blue_agent import DetectionMode, DetectionResult
from src.agents.red_agent import MisleadingChart, Severity
from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType
from src.training.trainer import (
    AdversarialTrainer,
    EpisodeResult,
    TrainerConfig,
    TrainingLogManager,
    TrainingState,
    WandbLogger,
)

# ========== Fixtures ==========


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"] * 20,
            "value": [10, 25, 15, 30, 20] * 20,
            "secondary": [5, 10, 8, 15, 12] * 20,
        }
    )


@pytest.fixture
def small_dataset():
    """Create a small dataset for quick tests."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C"],
            "value": [10, 20, 15],
        }
    )


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def trainer_config(temp_dir):
    """Create a minimal trainer config for testing."""
    return TrainerConfig(
        phase1_epochs=2,
        phase1_episodes_per_epoch=3,
        phase2_epochs=2,
        phase2_episodes_per_epoch=3,
        checkpoint_frequency=1,
        eval_frequency=1,
        output_dir=temp_dir / "outputs",
        checkpoint_dir=temp_dir / "checkpoints",
        log_dir=temp_dir / "logs",
        use_wandb=False,  # Disable wandb for tests
        save_sample_charts=False,
    )


@pytest.fixture
def mock_red_agent():
    """Create a mock Red Agent."""
    agent = MagicMock()
    agent.get_diversity_score.return_value = 0.5
    agent.get_metrics.return_value = {"total_generations": 10, "diversity": 0.5}

    # Mock generate_misleading_chart
    def mock_generate(
        data, original_chart, target_severity=None, curriculum_level=None
    ):
        return MisleadingChart(
            config=ChartConfig(chart_type="bar", x_field="category", y_field="value"),
            misleader_type=MisleaderType.TRUNCATED_AXIS,
            severity=target_severity or Severity.MODERATE,
            manipulation_details={"applied": True, "method": "truncate_axis"},
            original_config=original_chart,
            strategy_combo=[MisleaderType.TRUNCATED_AXIS],
            is_combo=False,
        )

    agent.generate_misleading_chart.side_effect = mock_generate
    return agent


@pytest.fixture
def mock_blue_agent():
    """Create a mock Blue Agent."""
    agent = MagicMock()
    agent.get_metrics.return_value = {"total_detections": 10, "accuracy": 0.8}

    # Mock detect method
    def mock_detect(chart_image=None, chart_config=None, data=None, mode=None):
        return DetectionResult(
            is_misleading=True,
            confidence=0.75,
            issues=[],
            detection_mode=DetectionMode.COMPREHENSIVE,
        )

    agent.detect.side_effect = mock_detect
    return agent


@pytest.fixture
def mock_generator():
    """Create a mock Generator Agent."""
    agent = MagicMock()
    return agent


@pytest.fixture
def mock_render_result():
    """Create a mock render result with valid PNG data."""
    import io

    from PIL import Image

    # Create a real PNG image in memory
    img = Image.new("RGB", (100, 100), color="white")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    result = MagicMock()
    result.success = True
    result.data = png_bytes  # Real PNG bytes
    result.error_message = None
    return result


# ========== TrainerConfig Tests ==========


class TestTrainerConfig:
    """Tests for TrainerConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = TrainerConfig()

        assert config.phase1_epochs == 100
        assert config.phase1_episodes_per_epoch == 100  # Issue #41: 50→100
        assert config.phase2_epochs == 50
        assert config.use_wandb is True
        assert config.wandb_project == "adversarial-viz-evolution"
        assert config.use_curriculum is True

    def test_custom_values(self, temp_dir):
        """Test custom configuration values."""
        config = TrainerConfig(
            phase1_epochs=10,
            phase1_episodes_per_epoch=5,
            use_wandb=False,
            output_dir=temp_dir / "custom_output",
        )

        assert config.phase1_epochs == 10
        assert config.phase1_episodes_per_epoch == 5
        assert config.use_wandb is False
        assert config.output_dir == temp_dir / "custom_output"

    def test_reward_settings(self):
        """Test reward configuration settings."""
        config = TrainerConfig(
            red_diversity_bonus=0.2,
            red_subtlety_bonus=0.25,
            blue_confidence_bonus=0.15,
            blue_false_positive_penalty=0.4,
        )

        assert config.red_diversity_bonus == 0.2
        assert config.red_subtlety_bonus == 0.25
        assert config.blue_confidence_bonus == 0.15
        assert config.blue_false_positive_penalty == 0.4


# ========== TrainingState Tests ==========


class TestTrainingState:
    """Tests for TrainingState dataclass."""

    def test_default_state(self):
        """Test default training state."""
        state = TrainingState()

        assert state.current_phase == 1
        assert state.current_epoch == 0
        assert state.current_step == 0
        assert state.best_metric == 0.0
        assert state.patience_counter == 0
        assert len(state.phase1_history) == 0
        assert len(state.phase2_history) == 0

    def test_to_dict(self):
        """Test state serialization."""
        state = TrainingState(
            current_phase=2,
            current_epoch=50,
            current_step=1000,
            best_metric=0.85,
            best_epoch=45,
            patience_counter=3,
        )

        state_dict = state.to_dict()

        assert state_dict["current_phase"] == 2
        assert state_dict["current_epoch"] == 50
        assert state_dict["current_step"] == 1000
        assert state_dict["best_metric"] == 0.85
        assert state_dict["best_epoch"] == 45
        assert state_dict["patience_counter"] == 3


# ========== EpisodeResult Tests ==========


class TestEpisodeResult:
    """Tests for EpisodeResult dataclass."""

    def test_episode_result_creation(self):
        """Test creating an episode result."""
        result = EpisodeResult(
            episode_id=1,
            misleader_type="truncated_axis",
            severity=0.7,
            detected=True,
            confidence=0.85,
            red_reward=-0.5,
            blue_reward=1.1,
            critic_score=0.8,
            issues_found=["truncated_axis"],
            detection_mode="comprehensive",
        )

        assert result.episode_id == 1
        assert result.misleader_type == "truncated_axis"
        assert result.severity == 0.7
        assert result.detected is True
        assert result.confidence == 0.85

    def test_to_dict(self):
        """Test episode result serialization."""
        result = EpisodeResult(
            episode_id=5,
            misleader_type="3d_distortion",
            severity=0.5,
            detected=False,
            confidence=0.3,
            red_reward=1.0,
            blue_reward=-0.5,
        )

        result_dict = result.to_dict()

        assert result_dict["episode_id"] == 5
        assert result_dict["misleader_type"] == "3d_distortion"
        assert result_dict["severity"] == 0.5
        assert result_dict["detected"] is False


# ========== WandbLogger Tests ==========


class TestWandbLogger:
    """Tests for WandbLogger class."""

    def test_init_without_wandb(self):
        """Test initialization when wandb is not available."""
        with patch.dict("sys.modules", {"wandb": None}):
            # This should not raise, just disable logging
            logger = WandbLogger(project="test", entity=None)
            assert logger.enabled is False

    def test_log_when_disabled(self):
        """Test logging when disabled does nothing."""
        logger = WandbLogger.__new__(WandbLogger)
        logger.enabled = False
        logger._wandb = None

        # Should not raise
        logger.log({"metric": 1.0})
        logger.log_table("test", [{"col": "val"}])
        logger.finish()


# ========== TrainingLogManager Tests ==========


class TestTrainingLogManager:
    """Tests for TrainingLogManager class."""

    def test_init_creates_directories(self, temp_dir):
        """Test that initialization creates necessary directories."""
        log_dir = temp_dir / "logs"
        _manager = TrainingLogManager(log_dir)  # noqa: F841

        assert (log_dir / "episodes").exists()
        assert (log_dir / "epochs").exists()
        assert (log_dir / "charts").exists()

    def test_log_episode(self, temp_dir):
        """Test logging an episode."""
        manager = TrainingLogManager(temp_dir / "logs")

        episode = EpisodeResult(
            episode_id=1,
            misleader_type="truncated_axis",
            severity=0.7,
            detected=True,
            confidence=0.85,
            red_reward=-0.5,
            blue_reward=1.1,
        )

        manager.log_episode(episode, epoch=1)

        assert len(manager.episode_logs) == 1
        assert manager.episode_logs[0]["episode_id"] == 1
        assert "timestamp" in manager.episode_logs[0]

    def test_log_epoch(self, temp_dir):
        """Test logging epoch metrics."""
        manager = TrainingLogManager(temp_dir / "logs")

        metrics = {
            "red_win_rate": 0.4,
            "blue_accuracy": 0.6,
            "blue_precision": 0.75,
            "blue_recall": 0.8,
        }

        manager.log_epoch(1, metrics)

        # Check file was created
        epoch_file = temp_dir / "logs" / "epochs" / "epoch_0001.json"
        assert epoch_file.exists()

        with open(epoch_file) as f:
            saved_data = json.load(f)

        assert saved_data["epoch"] == 1
        assert saved_data["red_win_rate"] == 0.4
        assert saved_data["blue_accuracy"] == 0.6

    def test_save_episode_logs(self, temp_dir):
        """Test saving episode logs."""
        manager = TrainingLogManager(temp_dir / "logs")

        # Add some episodes
        for i in range(3):
            episode = EpisodeResult(
                episode_id=i,
                misleader_type="test",
                severity=0.5,
                detected=True,
                confidence=0.7,
                red_reward=0.0,
                blue_reward=1.0,
            )
            manager.log_episode(episode, epoch=1)

        manager.save_episode_logs(1)

        # Check file was created
        episode_file = temp_dir / "logs" / "episodes" / "episodes_epoch_0001.json"
        assert episode_file.exists()

        # Check logs were cleared
        assert len(manager.episode_logs) == 0

    def test_save_summary(self, temp_dir):
        """Test saving phase summary."""
        manager = TrainingLogManager(temp_dir / "logs")

        results = {
            "epochs": [0, 1, 2],
            "blue_accuracy": [0.5, 0.6, 0.7],
        }

        manager.save_summary(phase=1, results=results)

        summary_file = temp_dir / "logs" / "phase1_summary.json"
        assert summary_file.exists()

    def test_save_chart_sample(self, temp_dir):
        """Test saving a chart sample."""
        manager = TrainingLogManager(temp_dir / "logs")

        chart_bytes = b"fake_png_data"
        path = manager.save_chart_sample(chart_bytes, epoch=1, episode=5, label="test")

        assert path.exists()
        assert "epoch0001" in str(path)
        assert "ep0005" in str(path)


# ========== AdversarialTrainer Tests ==========


class TestAdversarialTrainer:
    """Tests for AdversarialTrainer class."""

    def test_init(self, trainer_config):
        """Test trainer initialization."""
        trainer = AdversarialTrainer(config=trainer_config)

        assert trainer.config == trainer_config
        assert trainer.red_agent is not None
        assert trainer.blue_agent is not None
        assert trainer.generator is not None
        assert trainer.curriculum is not None
        assert trainer.reward_calculator is not None

    def test_setup_directories(self, trainer_config):
        """Test that directories are created on init."""
        _trainer = AdversarialTrainer(config=trainer_config)  # noqa: F841

        assert trainer_config.output_dir.exists()
        assert trainer_config.checkpoint_dir.exists()
        assert trainer_config.log_dir.exists()

    def test_add_callback(self, trainer_config):
        """Test adding a callback."""
        trainer = AdversarialTrainer(config=trainer_config)

        callback = MagicMock()
        trainer.add_callback(callback)

        assert callback in trainer.callbacks

    @patch("src.training.trainer.render_chart")
    def test_run_phase1_epoch(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_blue_agent,
        mock_render_result,
    ):
        """Test running a single Phase 1 epoch."""
        mock_render.return_value = mock_render_result

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
        )

        results = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert "red_win_rate" in results
        assert "blue_accuracy" in results
        assert "blue_precision" in results
        assert "blue_recall" in results
        assert "total_episodes" in results
        assert results["total_episodes"] > 0

    def test_calculate_episode_rewards_red_wins(self, trainer_config):
        """Test reward calculation when Red wins (Blue misses)."""
        trainer = AdversarialTrainer(config=trainer_config)

        red_reward, blue_reward = trainer._calculate_episode_rewards(
            actual_misleading=True,
            detected=False,
            detection_confidence=0.5,
            severity=0.5,
        )

        # Red should get positive reward with subtlety bonus
        assert red_reward > 1.0  # Base 1.0 + bonus
        assert blue_reward < 0  # Blue is penalized

    def test_calculate_episode_rewards_blue_wins(self, trainer_config):
        """Test reward calculation when Blue wins (correct detection)."""
        trainer = AdversarialTrainer(config=trainer_config)

        red_reward, blue_reward = trainer._calculate_episode_rewards(
            actual_misleading=True,
            detected=True,
            detection_confidence=0.9,
            severity=0.7,
        )

        assert red_reward < 0  # Red is penalized
        assert blue_reward > 1.0  # Base 1.0 + confidence bonus

    def test_calculate_episode_rewards_true_negative(self, trainer_config):
        """Test reward calculation for true negative."""
        trainer = AdversarialTrainer(config=trainer_config)

        red_reward, blue_reward = trainer._calculate_episode_rewards(
            actual_misleading=False,
            detected=False,
            detection_confidence=0.2,
            severity=0.1,
        )

        assert red_reward == 0.0  # No reward for Red
        assert blue_reward == 0.5  # Small reward for correct non-detection

    def test_calculate_episode_rewards_false_positive(self, trainer_config):
        """Test reward calculation for false positive."""
        trainer = AdversarialTrainer(config=trainer_config)

        red_reward, blue_reward = trainer._calculate_episode_rewards(
            actual_misleading=False,
            detected=True,
            detection_confidence=0.8,
            severity=0.1,
        )

        assert red_reward > 0  # Small reward for Red
        # Blue is penalized for false positive + high confidence penalty
        expected_penalty = -trainer_config.blue_false_positive_penalty - 0.1 * 0.8
        assert blue_reward == pytest.approx(expected_penalty, rel=0.01)

    def test_severity_to_float(self, trainer_config):
        """Test severity enum to float conversion."""
        trainer = AdversarialTrainer(config=trainer_config)

        assert trainer._severity_to_float(Severity.SUBTLE) == 0.3
        assert trainer._severity_to_float(Severity.MODERATE) == 0.6
        assert trainer._severity_to_float(Severity.OBVIOUS) == 0.9

    def test_create_baseline_chart(self, trainer_config, small_dataset):
        """Test baseline chart creation."""
        trainer = AdversarialTrainer(config=trainer_config)

        config = trainer._create_baseline_chart(small_dataset)

        # Chart type is randomised for negative-sample diversity; the
        # cat+numeric fixture admits these candidates.
        assert config.chart_type in {"bar", "grouped_bar", "box", "pie", "histogram"}
        assert config.y_field == "value"
        if config.chart_type != "histogram":
            assert config.x_field == "category"

    def test_generate_requirements(self, trainer_config):
        """Test requirement generation."""
        trainer = AdversarialTrainer(config=trainer_config)

        requirements = trainer._generate_requirements()

        assert len(requirements) > 0
        assert all(isinstance(r, str) for r in requirements)

    def test_check_early_stopping_improves(self, trainer_config):
        """Test early stopping check when metric improves."""
        trainer = AdversarialTrainer(config=trainer_config)
        trainer.state.best_metric = 0.5

        should_stop = trainer._check_early_stopping(0.7)

        assert should_stop is False
        assert trainer.state.best_metric == 0.7
        assert trainer.state.patience_counter == 0

    def test_check_early_stopping_stagnates(self, trainer_config):
        """Test early stopping check when metric stagnates."""
        trainer = AdversarialTrainer(config=trainer_config)
        trainer.state.best_metric = 0.7
        trainer.state.patience_counter = trainer_config.patience - 1

        should_stop = trainer._check_early_stopping(0.69)

        assert should_stop is True
        assert trainer.state.patience_counter == trainer_config.patience

    @patch("src.training.trainer.render_chart")
    def test_save_and_load_checkpoint(
        self,
        mock_render,
        trainer_config,
        mock_red_agent,
        mock_blue_agent,
        mock_generator,
        mock_render_result,
    ):
        """Test checkpoint saving and loading."""
        mock_render.return_value = mock_render_result

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
            generator=mock_generator,
        )

        trainer.state.current_epoch = 5
        trainer.state.current_step = 100
        trainer.state.best_metric = 0.85

        # Save checkpoint
        trainer._save_checkpoint("test_checkpoint")

        checkpoint_path = trainer_config.checkpoint_dir / "test_checkpoint"
        assert (checkpoint_path / "training_state.json").exists()
        assert (checkpoint_path / "curriculum_state.json").exists()

        # Verify training state was saved correctly
        with open(checkpoint_path / "training_state.json") as f:
            saved_state = json.load(f)

        assert saved_state["current_epoch"] == 5
        assert saved_state["current_step"] == 100
        assert saved_state["best_metric"] == 0.85


# ========== Integration Tests ==========


class TestTrainerIntegration:
    """Integration tests for the trainer."""

    @patch("src.training.trainer.render_chart")
    def test_train_phase1_only(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_blue_agent,
    ):
        """Test training Phase 1 only."""
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.data = b"fake_image"
        mock_result.error_message = None
        mock_render.return_value = mock_result

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
        )

        results = trainer.train_phase1_only(small_dataset)

        assert "epochs" in results
        assert "red_win_rate" in results
        assert "blue_accuracy" in results
        assert len(results["epochs"]) == trainer_config.phase1_epochs


# ========== Curriculum Integration Tests ==========


class TestCurriculumIntegration:
    """Tests for curriculum learning integration."""

    def test_curriculum_level_progression(self, trainer_config):
        """Test that curriculum levels progress correctly."""
        trainer = AdversarialTrainer(config=trainer_config)

        # Level should increase with epochs
        level_0 = trainer.curriculum.get_current_level(0)
        level_20 = trainer.curriculum.get_current_level(20)
        level_40 = trainer.curriculum.get_current_level(40)

        assert level_0 == 1
        assert level_20 >= level_0
        assert level_40 >= level_20

    def test_allowed_misleaders_increase(self, trainer_config):
        """Test that allowed misleaders increase with level."""
        trainer = AdversarialTrainer(config=trainer_config)

        level1_misleaders = trainer.curriculum.get_allowed_misleaders(1)
        level3_misleaders = trainer.curriculum.get_allowed_misleaders(3)
        level5_misleaders = trainer.curriculum.get_allowed_misleaders(5)

        assert len(level3_misleaders) >= len(level1_misleaders)
        assert len(level5_misleaders) >= len(level3_misleaders)


# ========== Issue #41: Negative Sample Tests ==========


class TestNegativeSamples:
    """Tests for Issue #41 negative sample training logic."""

    def test_negative_sample_ratio_config(self):
        """Test negative_sample_ratio default and custom values."""
        config = TrainerConfig()
        assert config.negative_sample_ratio == 0.2

        config = TrainerConfig(negative_sample_ratio=0.3)
        assert config.negative_sample_ratio == 0.3

    def test_negative_sample_ratio_zero(self):
        """Test that ratio=0 disables negative samples (backward compatible)."""
        config = TrainerConfig(negative_sample_ratio=0.0)
        assert config.negative_sample_ratio == 0.0

    @patch("src.training.trainer.render_chart")
    def test_negative_samples_produce_tn_or_fp(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_blue_agent,
        mock_render_result,
    ):
        """Test that negative samples produce TN or FP (not TP/FN)."""
        mock_render.return_value = mock_render_result

        # Force all episodes to be negative samples
        trainer_config.negative_sample_ratio = 1.0
        trainer_config.phase1_episodes_per_epoch = 10

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
        )

        results = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert results["total_episodes"] > 0
        # With ratio=1.0, all episodes are negative samples
        # So TP and FN should be 0 (no misleading charts)
        assert results["true_positives"] == 0
        assert results["false_negatives"] == 0
        # Should have either TN or FP (depending on Blue Agent behavior)
        assert results["true_negatives"] + results["false_positives"] > 0

    @patch("src.training.trainer.render_chart")
    def test_negative_samples_blue_always_detects_gets_fp(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Blue Agent that always says 'misleading' should get FP on negative samples."""
        mock_render.return_value = mock_render_result

        # Blue Agent always detects misleading
        blue_agent = MagicMock()
        blue_agent.get_metrics.return_value = {}

        def always_detect(**kwargs):
            return DetectionResult(
                is_misleading=True,
                confidence=0.9,
                issues=[],
                detection_mode=DetectionMode.COMPREHENSIVE,
            )

        blue_agent.detect.side_effect = always_detect

        trainer_config.negative_sample_ratio = 1.0
        trainer_config.phase1_episodes_per_epoch = 5

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=blue_agent,
        )

        results = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        # All negative samples flagged as misleading → all FP
        assert results["false_positives"] == results["total_episodes"]
        assert results["true_negatives"] == 0

    @patch("src.training.trainer.render_chart")
    def test_negative_samples_blue_never_detects_gets_tn(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Blue Agent that never detects should get TN on negative samples."""
        mock_render.return_value = mock_render_result

        # Blue Agent never detects misleading
        blue_agent = MagicMock()
        blue_agent.get_metrics.return_value = {}

        def never_detect(**kwargs):
            return DetectionResult(
                is_misleading=False,
                confidence=0.1,
                issues=[],
                detection_mode=DetectionMode.COMPREHENSIVE,
            )

        blue_agent.detect.side_effect = never_detect

        trainer_config.negative_sample_ratio = 1.0
        trainer_config.phase1_episodes_per_epoch = 5

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=blue_agent,
        )

        results = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        # All negative samples not flagged → all TN
        assert results["true_negatives"] == results["total_episodes"]
        assert results["false_positives"] == 0

    @patch("src.training.trainer.render_chart")
    def test_negative_samples_no_red_agent_update(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_blue_agent,
        mock_render_result,
    ):
        """Red Agent should NOT be updated during negative sample episodes."""
        mock_render.return_value = mock_render_result

        trainer_config.negative_sample_ratio = 1.0
        trainer_config.phase1_episodes_per_epoch = 5

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
        )

        mock_red_agent.update.reset_mock()
        trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        # Red Agent should NOT be called during negative samples
        mock_red_agent.update.assert_not_called()
        # But Blue Agent should be updated
        assert mock_blue_agent.update.call_count > 0

    @patch("src.training.trainer.render_chart")
    def test_mixed_positive_negative_samples(
        self,
        mock_render,
        trainer_config,
        small_dataset,
        mock_red_agent,
        mock_blue_agent,
        mock_render_result,
    ):
        """Test that F1 and negative_sample_ratio appear in metrics."""
        mock_render.return_value = mock_render_result

        trainer_config.negative_sample_ratio = 0.5
        trainer_config.phase1_episodes_per_epoch = 20

        trainer = AdversarialTrainer(
            config=trainer_config,
            red_agent=mock_red_agent,
            blue_agent=mock_blue_agent,
        )

        results = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert "blue_f1" in results
        assert "negative_sample_ratio" in results
        assert results["negative_sample_ratio"] == 0.5
        assert results["total_episodes"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
