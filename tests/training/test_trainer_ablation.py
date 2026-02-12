"""
Tests for Blue Agent Detection Mode Ablation Study (Issue #30)

Tests the Trainer's ability to control Blue Agent detection mode:
- TrainerConfig blue_detection_mode field
- _get_detection_mode() helper
- _call_blue_detect() parameter filtering
- Mode propagation in training and evaluation loops
- Experiment config parsing with variant overrides
"""

import io
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agents.blue_agent.agent import DetectionMode, DetectionResult
from src.agents.red_agent.agent import MisleadingChart, Severity
from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType
from src.training.trainer import AdversarialTrainer, TrainerConfig

# ===== Fixtures =====


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"] * 20,
            "value": [10, 25, 15, 30, 20] * 20,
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
def mock_render_result():
    """Create a mock render result with valid PNG data."""
    from PIL import Image

    img = Image.new("RGB", (100, 100), color="white")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    result = MagicMock()
    result.success = True
    result.data = png_bytes
    result.error_message = None
    return result


@pytest.fixture
def mock_red_agent():
    """Create a mock Red Agent."""
    agent = MagicMock()
    agent.get_diversity_score.return_value = 0.5
    agent.get_metrics.return_value = {"total_generations": 10, "diversity": 0.5}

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


def _create_mock_blue_agent(expected_mode=None):
    """Create a mock Blue Agent that tracks detect() calls."""
    agent = MagicMock()
    agent.get_metrics.return_value = {"total_detections": 10, "accuracy": 0.8}

    def mock_detect(chart_image=None, chart_config=None, data=None, mode=None):
        return DetectionResult(
            is_misleading=True,
            confidence=0.75,
            issues=[],
            detection_mode=mode or DetectionMode.COMPREHENSIVE,
        )

    agent.detect.side_effect = mock_detect
    return agent


@pytest.fixture
def mock_blue_agent():
    """Create a mock Blue Agent."""
    return _create_mock_blue_agent()


# ===== TrainerConfig Tests =====


class TestTrainerConfigDetectionMode:
    """Tests for blue_detection_mode in TrainerConfig."""

    def test_default_mode_is_comprehensive(self):
        """Default detection mode should be comprehensive."""
        config = TrainerConfig()
        assert config.blue_detection_mode == "comprehensive"

    def test_visual_only_mode(self):
        """Can set visual_only mode."""
        config = TrainerConfig(blue_detection_mode="visual_only")
        assert config.blue_detection_mode == "visual_only"

    def test_config_aware_mode(self):
        """Can set config_aware mode."""
        config = TrainerConfig(blue_detection_mode="config_aware")
        assert config.blue_detection_mode == "config_aware"

    def test_comprehensive_mode(self):
        """Can set comprehensive mode explicitly."""
        config = TrainerConfig(blue_detection_mode="comprehensive")
        assert config.blue_detection_mode == "comprehensive"


# ===== _get_detection_mode() Tests =====


class TestGetDetectionMode:
    """Tests for _get_detection_mode() helper."""

    def test_returns_visual_only(self, temp_dir):
        config = TrainerConfig(
            blue_detection_mode="visual_only",
            log_dir=temp_dir / "logs",
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer._get_detection_mode() == DetectionMode.VISUAL_ONLY

    def test_returns_config_aware(self, temp_dir):
        config = TrainerConfig(
            blue_detection_mode="config_aware",
            log_dir=temp_dir / "logs",
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer._get_detection_mode() == DetectionMode.CONFIG_AWARE

    def test_returns_comprehensive(self, temp_dir):
        config = TrainerConfig(
            blue_detection_mode="comprehensive",
            log_dir=temp_dir / "logs",
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer._get_detection_mode() == DetectionMode.COMPREHENSIVE

    def test_returns_none_for_unknown(self, temp_dir):
        config = TrainerConfig(
            blue_detection_mode="unknown_mode",
            log_dir=temp_dir / "logs",
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer._get_detection_mode() is None


# ===== _call_blue_detect() Tests =====


class TestCallBlueDetect:
    """Tests for _call_blue_detect() parameter filtering."""

    def _make_trainer(self, temp_dir, mode, blue_agent):
        config = TrainerConfig(
            blue_detection_mode=mode,
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        return AdversarialTrainer(config=config, blue_agent=blue_agent)

    def test_visual_only_passes_only_image(self, temp_dir):
        """In visual_only mode, only chart_image should be passed."""
        blue = _create_mock_blue_agent()
        trainer = self._make_trainer(temp_dir, "visual_only", blue)

        from PIL import Image

        img = Image.new("RGB", (100, 100))
        chart_config = ChartConfig(
            chart_type="bar", x_field="category", y_field="value"
        )
        data = pd.DataFrame({"a": [1]})

        trainer._call_blue_detect(
            chart_image=img,
            chart_config=chart_config,
            data=data,
        )

        # Verify detect was called with only image + mode
        blue.detect.assert_called_once()
        call_kwargs = blue.detect.call_args[1]
        assert "chart_image" in call_kwargs
        assert "chart_config" not in call_kwargs
        assert "data" not in call_kwargs
        assert call_kwargs["mode"] == DetectionMode.VISUAL_ONLY

    def test_config_aware_passes_image_and_config(self, temp_dir):
        """In config_aware mode, chart_image and chart_config should be passed."""
        blue = _create_mock_blue_agent()
        trainer = self._make_trainer(temp_dir, "config_aware", blue)

        from PIL import Image

        img = Image.new("RGB", (100, 100))
        chart_config = ChartConfig(
            chart_type="bar", x_field="category", y_field="value"
        )
        data = pd.DataFrame({"a": [1]})

        trainer._call_blue_detect(
            chart_image=img,
            chart_config=chart_config,
            data=data,
        )

        blue.detect.assert_called_once()
        call_kwargs = blue.detect.call_args[1]
        assert "chart_image" in call_kwargs
        assert "chart_config" in call_kwargs
        assert call_kwargs["chart_config"] == chart_config
        assert "data" not in call_kwargs
        assert call_kwargs["mode"] == DetectionMode.CONFIG_AWARE

    def test_comprehensive_passes_all(self, temp_dir):
        """In comprehensive mode, all parameters should be passed."""
        blue = _create_mock_blue_agent()
        trainer = self._make_trainer(temp_dir, "comprehensive", blue)

        from PIL import Image

        img = Image.new("RGB", (100, 100))
        chart_config = ChartConfig(
            chart_type="bar", x_field="category", y_field="value"
        )
        data = pd.DataFrame({"a": [1]})

        trainer._call_blue_detect(
            chart_image=img,
            chart_config=chart_config,
            data=data,
        )

        blue.detect.assert_called_once()
        call_kwargs = blue.detect.call_args[1]
        assert "chart_image" in call_kwargs
        assert "chart_config" in call_kwargs
        assert "data" in call_kwargs
        assert call_kwargs["mode"] == DetectionMode.COMPREHENSIVE


# ===== Phase 1 Training Loop Mode Tests =====


class TestPhase1DetectionMode:
    """Tests for detection mode in _run_phase1_epoch()."""

    @patch("src.training.trainer.render_chart")
    def test_epoch_uses_visual_only(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Training epoch should use visual_only mode when configured."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=1,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="visual_only",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        # Verify detect was called
        assert blue.detect.call_count > 0

        # All detect calls should have mode=VISUAL_ONLY and no config/data
        for c in blue.detect.call_args_list:
            kwargs = c[1]
            assert kwargs["mode"] == DetectionMode.VISUAL_ONLY
            assert "chart_config" not in kwargs
            assert "data" not in kwargs

    @patch("src.training.trainer.render_chart")
    def test_epoch_uses_config_aware(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Training epoch should use config_aware mode when configured."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=1,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="config_aware",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert blue.detect.call_count > 0
        for c in blue.detect.call_args_list:
            kwargs = c[1]
            assert kwargs["mode"] == DetectionMode.CONFIG_AWARE
            assert "chart_config" in kwargs
            assert "data" not in kwargs

    @patch("src.training.trainer.render_chart")
    def test_epoch_uses_comprehensive(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Training epoch should use comprehensive mode when configured."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=1,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="comprehensive",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert blue.detect.call_count > 0
        for c in blue.detect.call_args_list:
            kwargs = c[1]
            assert kwargs["mode"] == DetectionMode.COMPREHENSIVE
            assert "chart_config" in kwargs
            assert "data" in kwargs

    @patch("src.training.trainer.render_chart")
    def test_epoch_metrics_include_detection_mode(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Epoch metrics should include the detection mode used."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=1,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="visual_only",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        metrics = trainer._run_phase1_epoch(small_dataset, curriculum_level=1, epoch=0)

        assert "blue_detection_mode" in metrics
        assert metrics["blue_detection_mode"] == "visual_only"


# ===== Phase 1 Evaluation Mode Tests =====


class TestPhase1EvaluationMode:
    """Tests for detection mode in _evaluate_phase1()."""

    @patch("src.training.trainer.render_chart")
    def test_evaluate_uses_configured_mode(
        self,
        mock_render,
        temp_dir,
        sample_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """_evaluate_phase1 should use the configured detection mode."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            blue_detection_mode="config_aware",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        results = trainer._evaluate_phase1(sample_dataset)

        assert "blue_accuracy" in results
        assert blue.detect.call_count > 0

        # All detect calls should use config_aware mode
        for c in blue.detect.call_args_list:
            kwargs = c[1]
            assert kwargs["mode"] == DetectionMode.CONFIG_AWARE
            assert "chart_config" in kwargs
            assert "data" not in kwargs


# ===== Integration: Full Training Loop =====


class TestAblationIntegration:
    """Integration tests: full training loop with different modes."""

    @patch("src.training.trainer.render_chart")
    def test_full_training_visual_only(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Full Phase 1 training should complete with visual_only mode."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=2,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="visual_only",
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
            eval_frequency=1,
            checkpoint_frequency=1,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        results = trainer.train_phase1_only(small_dataset)

        assert "epochs" in results
        assert len(results["epochs"]) == 2
        assert "blue_accuracy" in results

    @patch("src.training.trainer.render_chart")
    def test_full_training_config_aware(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Full Phase 1 training should complete with config_aware mode."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=2,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="config_aware",
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
            eval_frequency=1,
            checkpoint_frequency=1,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        results = trainer.train_phase1_only(small_dataset)

        assert "epochs" in results
        assert len(results["epochs"]) == 2

    @patch("src.training.trainer.render_chart")
    def test_full_training_comprehensive(
        self,
        mock_render,
        temp_dir,
        small_dataset,
        mock_red_agent,
        mock_render_result,
    ):
        """Full Phase 1 training should complete with comprehensive mode."""
        mock_render.return_value = mock_render_result
        blue = _create_mock_blue_agent()

        config = TrainerConfig(
            phase1_epochs=2,
            phase1_episodes_per_epoch=2,
            blue_detection_mode="comprehensive",
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            save_sample_charts=False,
            eval_frequency=1,
            checkpoint_frequency=1,
        )
        trainer = AdversarialTrainer(
            config=config,
            red_agent=mock_red_agent,
            blue_agent=blue,
        )

        results = trainer.train_phase1_only(small_dataset)

        assert "epochs" in results
        assert len(results["epochs"]) == 2


# ===== Experiment Config Parsing Tests =====


class TestExperimentConfigParsing:
    """Tests for experiment config parsing with detection mode variants."""

    def test_exp5_config_loads_correctly(self):
        """exp5_ablation_mode.yaml should load and parse correctly."""
        import yaml

        config_path = (
            Path(__file__).parent.parent.parent
            / "experiments"
            / "configs"
            / "exp5_ablation_mode.yaml"
        )
        if not config_path.exists():
            pytest.skip("exp5_ablation_mode.yaml not found")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["experiment"]["name"] == "exp5_ablation_mode"
        assert "training" in config
        assert config["training"]["blue_detection_mode"] == "comprehensive"

        # Check variants
        variants = config["variants"]
        assert len(variants) == 3

        variant_names = [v["name"] for v in variants]
        assert "visual_only" in variant_names
        assert "config_aware" in variant_names
        assert "comprehensive" in variant_names

        # Check each variant has correct detection mode
        for v in variants:
            assert v["training"]["blue_detection_mode"] == v["name"]

    def test_variant_training_override(self):
        """Variant training settings should override base settings."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "experiments"))

        from run_experiment import ExperimentRunner

        runner = ExperimentRunner.__new__(ExperimentRunner)

        config = {
            "training": {
                "phase1_epochs": 100,
                "blue_detection_mode": "comprehensive",
            },
            "variants": [
                {
                    "name": "visual_only",
                    "training": {"blue_detection_mode": "visual_only"},
                },
            ],
        }

        trainer_config = runner.create_trainer_config(config, variant="visual_only")
        assert trainer_config.blue_detection_mode == "visual_only"

    def test_variant_training_override_config_aware(self):
        """Config_aware variant should override correctly."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "experiments"))

        from run_experiment import ExperimentRunner

        runner = ExperimentRunner.__new__(ExperimentRunner)

        config = {
            "training": {
                "phase1_epochs": 100,
                "blue_detection_mode": "comprehensive",
            },
            "variants": [
                {
                    "name": "config_aware",
                    "training": {"blue_detection_mode": "config_aware"},
                },
            ],
        }

        trainer_config = runner.create_trainer_config(config, variant="config_aware")
        assert trainer_config.blue_detection_mode == "config_aware"

    def test_no_variant_uses_default(self):
        """Without variant, should use base training config."""
        import sys

        sys.path.insert(0, str(Path(__file__).parent.parent.parent / "experiments"))

        from run_experiment import ExperimentRunner

        runner = ExperimentRunner.__new__(ExperimentRunner)

        config = {
            "training": {"blue_detection_mode": "comprehensive"},
        }

        trainer_config = runner.create_trainer_config(config, variant=None)
        assert trainer_config.blue_detection_mode == "comprehensive"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
