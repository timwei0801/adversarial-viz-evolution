"""
Tests for LoRA Fine-tuning Integration (Issue #46)

Tests:
- EpisodeCollector: collection, categorization, ChatML conversion, JSONL export
- LoRAFineTuner: config, should_finetune logic, model naming
- Trainer integration: episode collection during training, LoRA trigger
"""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.chart_config import ChartConfig
from src.training.episode_collector import EpisodeCollector, EpisodeCollectorConfig
from src.training.lora_finetuner import LoRAConfig, LoRAFineTuner
from src.training.trainer import AdversarialTrainer, TrainerConfig

# ===== Fixtures =====


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def collector_config(temp_dir):
    """Create a test collector config."""
    return EpisodeCollectorConfig(
        max_episodes=100,
        min_episodes_for_finetune=10,
        max_per_category=50,
        output_dir=temp_dir / "sft_data",
    )


@pytest.fixture
def collector(collector_config):
    """Create a test episode collector."""
    return EpisodeCollector(collector_config)


@pytest.fixture
def lora_config(temp_dir):
    """Create a test LoRA config."""
    return LoRAConfig(
        output_dir=temp_dir / "lora_checkpoints",
        gguf_output_dir=temp_dir / "gguf_models",
        finetune_every_n_epochs=5,
        min_episodes_for_finetune=10,
    )


@pytest.fixture
def finetuner(lora_config):
    """Create a test LoRA finetuner."""
    return LoRAFineTuner(lora_config)


# ===== EpisodeCollector Tests =====


class TestEpisodeCollector:
    """Tests for EpisodeCollector."""

    def test_collect_tp(self, collector):
        """Test collecting a true positive episode."""
        ep = collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="圖表類型: bar\nY軸設定: 最小值=95",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
            issues_found=["truncated_y_axis"],
        )
        assert ep.category == "TP"
        assert collector.category_counts["TP"] == 1
        assert collector.total_episodes == 1

    def test_collect_tn(self, collector):
        """Test collecting a true negative episode."""
        ep = collector.collect(
            actual_misleading=False,
            detected=False,
            chart_config_summary="圖表類型: bar",
            misleader_type="none",
            severity=0.0,
            confidence=0.1,
        )
        assert ep.category == "TN"

    def test_collect_fp(self, collector):
        """Test collecting a false positive episode."""
        ep = collector.collect(
            actual_misleading=False,
            detected=True,
            chart_config_summary="圖表類型: bar",
            misleader_type="none",
            severity=0.0,
            confidence=0.6,
            issues_found=["truncated_y_axis"],
        )
        assert ep.category == "FP"

    def test_collect_fn(self, collector):
        """Test collecting a false negative episode."""
        ep = collector.collect(
            actual_misleading=True,
            detected=False,
            chart_config_summary="圖表類型: bar\nY軸設定: 最小值=95",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.3,
        )
        assert ep.category == "FN"

    def test_ideal_response_misleading(self, collector):
        """Test ideal response for misleading chart."""
        ep = collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="test",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
        )
        assert ep.ideal_response is not None
        assert ep.ideal_response["is_misleading"] is True
        assert "truncated_y_axis" in ep.ideal_response["detected_types"]
        assert ep.ideal_response["confidence"] == 0.85  # TP confidence

    def test_ideal_response_clean(self, collector):
        """Test ideal response for clean chart."""
        ep = collector.collect(
            actual_misleading=False,
            detected=False,
            chart_config_summary="test",
            misleader_type="none",
            severity=0.0,
            confidence=0.1,
        )
        assert ep.ideal_response is not None
        assert ep.ideal_response["is_misleading"] is False
        assert ep.ideal_response["detected_types"] == []

    def test_ideal_response_fn_teaches_detection(self, collector):
        """FN ideal response should teach model to detect the missed type."""
        ep = collector.collect(
            actual_misleading=True,
            detected=False,
            chart_config_summary="test",
            misleader_type="inverted_axis",
            severity=0.6,
            confidence=0.3,
        )
        assert ep.ideal_response["is_misleading"] is True
        assert ep.ideal_response["confidence"] == 0.75  # FN lower confidence
        assert "inverted_axis" in ep.ideal_response["detected_types"]

    def test_ideal_response_fp_teaches_restraint(self, collector):
        """FP ideal response should teach model not to flag clean charts."""
        ep = collector.collect(
            actual_misleading=False,
            detected=True,
            chart_config_summary="test",
            misleader_type="none",
            severity=0.0,
            confidence=0.7,
        )
        assert ep.ideal_response["is_misleading"] is False
        assert ep.ideal_response["confidence"] == 0.20  # FP confidence

    def test_sliding_window(self, collector_config):
        """Test that sliding window works correctly."""
        config = EpisodeCollectorConfig(
            max_episodes=20,  # 5 per category
            min_episodes_for_finetune=5,
        )
        collector = EpisodeCollector(config)

        # Add 10 TP episodes (window size per category = 5)
        for i in range(10):
            collector.collect(
                actual_misleading=True,
                detected=True,
                chart_config_summary=f"test_{i}",
                misleader_type="truncated_y_axis",
                severity=0.8,
                confidence=0.9,
            )

        assert collector.category_counts["TP"] == 5  # Window limit

    def test_is_ready_for_finetune(self, collector):
        """Test readiness check."""
        assert not collector.is_ready_for_finetune()

        # Add mixed episodes
        for i in range(6):
            collector.collect(
                actual_misleading=True,
                detected=True,
                chart_config_summary=f"tp_{i}",
                misleader_type="truncated_y_axis",
                severity=0.8,
                confidence=0.9,
            )
        for i in range(6):
            collector.collect(
                actual_misleading=False,
                detected=False,
                chart_config_summary=f"tn_{i}",
                misleader_type="none",
                severity=0.0,
                confidence=0.1,
            )

        assert collector.is_ready_for_finetune()

    def test_to_chatml_messages(self, collector):
        """Test ChatML message conversion."""
        collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="圖表類型: bar\nY軸設定: 最小值=95",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
        )
        collector.collect(
            actual_misleading=False,
            detected=False,
            chart_config_summary="圖表類型: bar",
            misleader_type="none",
            severity=0.0,
            confidence=0.1,
        )

        messages = collector.to_chatml_messages()
        assert len(messages) == 2

        # Check structure
        msg = messages[0]
        assert "messages" in msg
        assert len(msg["messages"]) == 3
        assert msg["messages"][0]["role"] == "system"
        assert msg["messages"][1]["role"] == "user"
        assert msg["messages"][2]["role"] == "assistant"

        # Check assistant response is valid JSON
        response = json.loads(msg["messages"][2]["content"])
        assert "is_misleading" in response
        assert "confidence" in response
        assert "detected_types" in response

    def test_save_jsonl(self, collector, temp_dir):
        """Test JSONL export."""
        collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="test",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
        )

        output_path = temp_dir / "test_output.jsonl"
        result_path = collector.save_jsonl(output_path)

        assert result_path.exists()

        # Verify JSONL format
        with open(result_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 1

        data = json.loads(lines[0])
        assert "messages" in data

    def test_get_stats(self, collector):
        """Test statistics reporting."""
        collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="test",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
        )

        stats = collector.get_stats()
        assert stats["total_episodes"] == 1
        assert stats["category_counts"]["TP"] == 1
        assert stats["ready_for_finetune"] is False

    def test_clear(self, collector):
        """Test clearing episodes."""
        collector.collect(
            actual_misleading=True,
            detected=True,
            chart_config_summary="test",
            misleader_type="truncated_y_axis",
            severity=0.8,
            confidence=0.9,
        )
        assert collector.total_episodes == 1

        collector.clear()
        assert collector.total_episodes == 0


# ===== LoRAFineTuner Tests =====


class TestLoRAFineTuner:
    """Tests for LoRAFineTuner (unit tests without GPU dependencies)."""

    def test_init(self, finetuner):
        """Test initialization."""
        assert finetuner.finetune_count == 0
        assert finetuner.current_model_name == "qwen2.5:14b"

    def test_current_model_name_versioned(self, finetuner):
        """Test versioned model naming."""
        finetuner._finetune_count = 3
        assert finetuner.current_model_name == "blue-agent-evolved:v3"

    def test_should_finetune_interval(self, finetuner, collector):
        """Test fine-tune trigger based on epoch interval."""
        # Add enough episodes
        for i in range(15):
            collector.collect(
                actual_misleading=i % 2 == 0,
                detected=i % 2 == 0,
                chart_config_summary=f"test_{i}",
                misleader_type="truncated_y_axis" if i % 2 == 0 else "none",
                severity=0.8 if i % 2 == 0 else 0.0,
                confidence=0.9,
            )

        # finetune_every_n_epochs = 5
        assert not finetuner.should_finetune(0, collector)  # epoch 0: (0+1)%5=1
        assert not finetuner.should_finetune(3, collector)  # epoch 3: (3+1)%5=4
        assert finetuner.should_finetune(4, collector)  # epoch 4: (4+1)%5=0 ✓
        assert finetuner.should_finetune(9, collector)  # epoch 9: (9+1)%5=0 ✓

    def test_should_finetune_not_enough_data(self, finetuner, collector):
        """Test that fine-tuning doesn't trigger with insufficient data."""
        # Only 3 episodes, min is 10
        for i in range(3):
            collector.collect(
                actual_misleading=True,
                detected=True,
                chart_config_summary=f"test_{i}",
                misleader_type="truncated_y_axis",
                severity=0.8,
                confidence=0.9,
            )

        assert not finetuner.should_finetune(4, collector)

    def test_get_summary(self, finetuner):
        """Test summary generation."""
        summary = finetuner.get_summary()
        assert summary["total_finetune_runs"] == 0
        assert summary["current_model"] == "qwen2.5:14b"
        assert summary["history"] == []

    def test_config_defaults(self):
        """Test LoRA config defaults."""
        config = LoRAConfig()
        assert config.lora_r == 16
        assert config.lora_alpha == 16
        assert config.learning_rate == 2e-4
        assert config.num_train_epochs == 3
        assert config.finetune_every_n_epochs == 10
        assert config.gguf_quantization == "q4_k_m"


# ===== Trainer Integration Tests =====


class TestTrainerLoRAIntegration:
    """Tests for LoRA integration in AdversarialTrainer."""

    def test_trainer_lora_disabled_by_default(self, temp_dir):
        """Test that LoRA is disabled by default."""
        config = TrainerConfig(
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer.episode_collector is None
        assert trainer.lora_finetuner is None

    def test_trainer_lora_enabled(self, temp_dir):
        """Test that LoRA components are initialized when enabled."""
        config = TrainerConfig(
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
            enable_lora_finetune=True,
            lora_config=LoRAConfig(
                output_dir=temp_dir / "lora",
                gguf_output_dir=temp_dir / "gguf",
            ),
            episode_collector_config=EpisodeCollectorConfig(
                output_dir=temp_dir / "sft",
            ),
        )
        trainer = AdversarialTrainer(config=config)
        assert trainer.episode_collector is not None
        assert trainer.lora_finetuner is not None

    def test_chart_config_to_summary(self, temp_dir):
        """Test chart config summary generation."""
        config = TrainerConfig(
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
        )
        trainer = AdversarialTrainer(config=config)

        chart_config = ChartConfig(
            chart_type="bar",
            title="銷售大幅成長",
            x_field="category",
            y_field="value",
        )

        summary = trainer._chart_config_to_summary(chart_config)
        assert "bar" in summary
        assert "銷售大幅成長" in summary
        assert "category" in summary
        assert "value" in summary

    def test_chart_config_to_summary_with_axes(self, temp_dir):
        """Test chart config summary with axis settings."""
        from src.data.chart_config import AxisConfig

        config = TrainerConfig(
            output_dir=temp_dir / "outputs",
            checkpoint_dir=temp_dir / "checkpoints",
            log_dir=temp_dir / "logs",
            use_wandb=False,
        )
        trainer = AdversarialTrainer(config=config)

        chart_config = ChartConfig(
            chart_type="bar",
            y_field="value",
            y_axis=AxisConfig(
                title="Sales",
                min_value=95,
                max_value=100,
            ),
            use_3d=True,
            tilt_angle=30,
        )

        summary = trainer._chart_config_to_summary(chart_config)
        assert "95" in summary
        assert "100" in summary
        assert "3D" in summary
        assert "30" in summary
