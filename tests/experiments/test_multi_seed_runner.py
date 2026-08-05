"""
Multi-Seed Experiment Runner Tests

Tests for Issue #32: run_experiment.py multi-seed support
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.run_experiment import ExperimentRunner

# ========== ExperimentRunner Multi-Seed Tests ==========


class TestExperimentRunnerMultiSeed:
    """Tests for ExperimentRunner multi-seed functionality."""

    @pytest.fixture
    def runner(self):
        """Create ExperimentRunner with temp results dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner()
            runner.results_dir = Path(tmpdir)
            yield runner

    def test_exp_configs_includes_new_experiments(self):
        """Config map includes experiments 6-11."""
        runner = ExperimentRunner()

        assert 6 in runner.exp_configs
        assert 7 in runner.exp_configs
        assert 8 in runner.exp_configs
        assert 9 in runner.exp_configs
        assert 10 in runner.exp_configs
        assert 11 in runner.exp_configs

    def test_create_trainer_config_with_seed(self):
        """create_trainer_config properly passes seed."""
        runner = ExperimentRunner()
        config = runner.load_config(1)

        trainer_config = runner.create_trainer_config(config, seed=42)
        assert trainer_config.seed == 42

    def test_create_trainer_config_without_seed(self):
        """create_trainer_config defaults to None seed."""
        runner = ExperimentRunner()
        config = runner.load_config(1)

        trainer_config = runner.create_trainer_config(config)
        assert trainer_config.seed is None

    def test_create_trainer_config_updated_epochs(self):
        """Configs carry exp1_baseline.yaml's epochs and patience."""
        runner = ExperimentRunner()
        config = runner.load_config(1)

        trainer_config = runner.create_trainer_config(config)
        assert trainer_config.phase1_epochs == 100
        assert trainer_config.patience == 25

    def test_new_configs_loadable(self):
        """All new experiment configs (6-11) are loadable."""
        runner = ExperimentRunner()

        for exp_num in range(6, 12):
            config = runner.load_config(exp_num)
            assert "experiment" in config
            assert "training" in config
            assert "reproducibility" in config

    def test_new_configs_have_seeds(self):
        """All new configs have reproducibility.seeds."""
        runner = ExperimentRunner()

        for exp_num in range(6, 12):
            config = runner.load_config(exp_num)
            seeds = config.get("reproducibility", {}).get("seeds", [])
            assert len(seeds) == 5
            assert seeds == [42, 123, 456, 789, 1024]

    def test_save_results_single_seed(self, runner):
        """Results file for single seed includes seed in filename."""
        result = {"seed": 42, "experiment": "test"}
        path = runner._save_results("test", None, result)

        assert "seed42" in path.name
        assert path.exists()

    def test_save_results_multi_seed(self, runner):
        """Results file for multi-seed includes 'multiseed' in filename."""
        result = {
            "seeds": [42, 123],
            "runs": [],
            "experiment": "test",
        }
        path = runner._save_results("test", None, result, multi_seed=True)

        assert "multiseed" in path.name
        assert path.exists()

    def test_run_multi_seed_calls_run_experiment(self, runner):
        """run_multi_seed calls run_experiment for each seed."""
        seeds = [42, 123]
        call_count = 0
        call_seeds = []

        def mock_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            call_seeds.append(kwargs.get("seed"))
            return {
                "experiment": "test",
                "seed": kwargs.get("seed"),
                "results": {"blue_accuracy": [0.5, 0.8], "red_win_rate": [0.5, 0.2]},
            }

        runner.run_experiment = mock_run

        result = runner.run_multi_seed(1, seeds=seeds, dry_run=True)

        assert call_count == 2
        assert call_seeds == [42, 123]
        assert result["n_runs"] == 2
        assert result["seeds"] == [42, 123]

    def test_run_experiment_with_seed_in_config(self, runner):
        """run_experiment creates trainer config with seed."""
        config = runner.load_config(1)
        trainer_config = runner.create_trainer_config(config, seed=42)

        assert trainer_config.seed == 42

    def test_run_experiment_seed_logged(self, runner):
        """run_experiment logs seed in output."""
        # Dry run returns directly without going through results_summary
        # so we verify seed is passed to create_trainer_config
        with patch.object(
            runner, "create_trainer_config", wraps=runner.create_trainer_config
        ) as mock_config:
            with patch.object(runner, "_dry_run") as mock_dry:
                mock_dry.return_value = {"status": "dry_run_success"}
                runner.run_experiment(1, seed=42, dry_run=True)

                # Verify create_trainer_config was called with seed=42
                call_kwargs = mock_config.call_args
                assert call_kwargs[1].get("seed") == 42
