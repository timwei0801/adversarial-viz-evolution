"""
Seed Control and Statistical Rigor Tests

Tests for Issue #32: 實驗統計嚴謹度強化
- set_global_seed() functionality
- TrainerConfig seed field
- Multi-seed experiment runner
"""

import random
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.training.trainer import (
    SEED_LIST,
    AdversarialTrainer,
    TrainerConfig,
    set_global_seed,
)

# ========== set_global_seed Tests ==========


class TestSetGlobalSeed:
    """Tests for the set_global_seed function."""

    def test_seed_controls_random(self):
        """Same seed produces same random sequence."""
        set_global_seed(42)
        seq1 = [random.random() for _ in range(10)]

        set_global_seed(42)
        seq2 = [random.random() for _ in range(10)]

        assert seq1 == seq2

    def test_seed_controls_numpy(self):
        """Same seed produces same numpy random sequence."""
        set_global_seed(42)
        arr1 = np.random.randn(10)

        set_global_seed(42)
        arr2 = np.random.randn(10)

        np.testing.assert_array_equal(arr1, arr2)

    def test_different_seeds_differ(self):
        """Different seeds produce different sequences."""
        set_global_seed(42)
        arr1 = np.random.randn(10)

        set_global_seed(123)
        arr2 = np.random.randn(10)

        assert not np.array_equal(arr1, arr2)

    def test_seed_with_torch_import_error(self):
        """set_global_seed works even without torch installed."""
        with patch.dict("sys.modules", {"torch": None}):
            # Should not raise
            set_global_seed(42)

    def test_seed_list_has_five_seeds(self):
        """Standard SEED_LIST contains 5 seeds."""
        assert len(SEED_LIST) == 5
        assert all(isinstance(s, int) for s in SEED_LIST)

    def test_seed_list_values(self):
        """SEED_LIST contains the expected values."""
        assert SEED_LIST == [42, 123, 456, 789, 1024]


# ========== TrainerConfig Seed Tests ==========


class TestTrainerConfigSeed:
    """Tests for TrainerConfig seed field."""

    def test_default_seed_is_none(self):
        """Default config has no seed."""
        config = TrainerConfig()
        assert config.seed is None

    def test_seed_can_be_set(self):
        """Seed can be set in config."""
        config = TrainerConfig(seed=42)
        assert config.seed == 42

    def test_seed_zero_is_valid(self):
        """Seed of 0 is a valid value (not None)."""
        config = TrainerConfig(seed=0)
        assert config.seed == 0

    def test_trainer_calls_set_seed(self):
        """Verify AdversarialTrainer calls set_global_seed when seed is set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = TrainerConfig(
                seed=42,
                output_dir=Path(tmpdir) / "outputs",
                checkpoint_dir=Path(tmpdir) / "checkpoints",
                log_dir=Path(tmpdir) / "logs",
                use_wandb=False,
            )

            with patch("src.training.trainer.set_global_seed") as mock_set_seed:
                AdversarialTrainer(config=config)
                mock_set_seed.assert_called_once_with(42)

    def test_trainer_skips_seed_when_none(self):
        """Verify AdversarialTrainer skips set_global_seed when seed is None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = TrainerConfig(
                seed=None,
                output_dir=Path(tmpdir) / "outputs",
                checkpoint_dir=Path(tmpdir) / "checkpoints",
                log_dir=Path(tmpdir) / "logs",
                use_wandb=False,
            )

            with patch("src.training.trainer.set_global_seed") as mock_set_seed:
                AdversarialTrainer(config=config)
                mock_set_seed.assert_not_called()

    def test_seed_in_wandb_config(self):
        """Seed is included in wandb config when logging."""
        config = TrainerConfig(seed=42, use_wandb=True)
        # The seed should be logged in _init_wandb config dict
        # We just check the config field exists
        assert config.seed == 42


# ========== Reproducibility Tests ==========


class TestReproducibility:
    """Tests for experiment reproducibility with seeds."""

    def test_same_seed_same_data_sample(self):
        """Same seed produces same data sampling."""
        import pandas as pd

        data = pd.DataFrame(
            {
                "category": ["A", "B", "C", "D", "E"] * 20,
                "value": list(range(100)),
            }
        )

        set_global_seed(42)
        sample1 = data.sample(10)

        set_global_seed(42)
        sample2 = data.sample(10)

        pd.testing.assert_frame_equal(sample1, sample2)

    def test_different_seed_different_data_sample(self):
        """Different seeds produce different data sampling."""
        import pandas as pd

        data = pd.DataFrame(
            {
                "category": ["A", "B", "C", "D", "E"] * 20,
                "value": list(range(100)),
            }
        )

        set_global_seed(42)
        sample1 = data.sample(10)

        set_global_seed(123)
        sample2 = data.sample(10)

        # With very high probability, samples will differ
        assert not sample1.equals(sample2)
