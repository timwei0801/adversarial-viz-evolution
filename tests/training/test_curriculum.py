"""
Tests for Curriculum Learning Scheduler

Issue #13: 實作課程學習排程器
"""

import pytest

from src.training.curriculum import (
    AdaptiveCurriculumScheduler,
    CurriculumConfig,
    CurriculumScheduler,
    LevelProgress,
    LevelTransition,
)


class TestLevelProgress:
    """Tests for LevelProgress dataclass."""

    def test_record_epoch(self):
        """Test recording epoch data."""
        progress = LevelProgress(level=1)

        progress.record_epoch(0.7)
        progress.record_epoch(0.8)
        progress.record_epoch(0.9)

        assert progress.epochs_spent == 3
        assert progress.accuracy_history == [0.7, 0.8, 0.9]
        assert progress.best_accuracy == 0.9

    def test_get_recent_accuracy(self):
        """Test getting recent accuracy average."""
        progress = LevelProgress(level=1)

        # No data
        assert progress.get_recent_accuracy() == 0.0

        # Add data
        for acc in [0.5, 0.6, 0.7, 0.8, 0.9]:
            progress.record_epoch(acc)

        # Default window of 5
        assert progress.get_recent_accuracy(5) == pytest.approx(0.7)

        # Smaller window (last 3: 0.7, 0.8, 0.9 -> avg = 0.8)
        assert progress.get_recent_accuracy(3) == pytest.approx(0.8)

    def test_to_dict(self):
        """Test serialization to dictionary."""
        progress = LevelProgress(level=2)
        progress.record_epoch(0.75)
        progress.total_episodes = 100

        data = progress.to_dict()

        assert data["level"] == 2
        assert data["epochs_spent"] == 1
        assert data["total_episodes"] == 100
        assert data["best_accuracy"] == 0.75


class TestCurriculumConfig:
    """Tests for CurriculumConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = CurriculumConfig()

        assert config.num_levels == 5
        assert config.epochs_per_level == 20
        assert config.min_epochs_per_level == 5
        assert config.advance_patience == 5  # Issue #41: 3→5
        assert config.regress_patience == 2

    def test_level_thresholds(self):
        """Test level threshold configuration."""
        config = CurriculumConfig()

        # Default thresholds match Issue #13 spec
        assert config.level_thresholds[1] == 0.90  # Level 1 -> 2: 90%
        assert config.level_thresholds[2] == 0.80  # Level 2 -> 3: 80%
        assert config.level_thresholds[3] == 0.70  # Level 3 -> 4: 70%
        assert config.level_thresholds[4] == 0.60  # Level 4 -> 5: 60%

    def test_regression_thresholds(self):
        """Test regression threshold configuration."""
        config = CurriculumConfig()

        # Level 1 can't regress
        assert config.regression_thresholds[1] == 0.0
        # Higher levels have regression thresholds
        assert config.regression_thresholds[2] == 0.50
        assert config.regression_thresholds[3] == 0.45


class TestCurriculumScheduler:
    """Tests for CurriculumScheduler."""

    @pytest.fixture
    def scheduler(self):
        """Create a basic scheduler (fixed-threshold mode)."""
        config = CurriculumConfig(
            num_levels=5,
            min_epochs_per_level=3,
            advance_patience=2,
            regress_patience=2,
            use_dynamic_advancement=False,
        )
        return CurriculumScheduler(config)

    def test_initialization(self, scheduler):
        """Test scheduler initialization."""
        assert scheduler.current_level == 1
        assert scheduler.epochs_at_current_level == 0
        assert scheduler.total_epochs == 0
        assert len(scheduler.level_progress) == 5

    def test_get_advance_threshold(self, scheduler):
        """Test getting advance threshold for each level."""
        assert scheduler.get_advance_threshold(1) == 0.90
        assert scheduler.get_advance_threshold(2) == 0.80
        assert scheduler.get_advance_threshold(3) == 0.70

    def test_get_regress_threshold(self, scheduler):
        """Test getting regression threshold."""
        assert scheduler.get_regress_threshold(1) == 0.0
        assert scheduler.get_regress_threshold(2) == 0.50

    def test_should_advance_min_epochs(self, scheduler):
        """Test that advancement requires minimum epochs."""
        # High accuracy but not enough epochs
        assert scheduler.should_advance(0.95, epochs_at_level=1) is False
        assert scheduler.should_advance(0.95, epochs_at_level=2) is False

        # Enough epochs
        assert scheduler.should_advance(0.95, epochs_at_level=3) is True

    def test_should_advance_threshold(self, scheduler):
        """Test that advancement requires meeting threshold."""
        # Enough epochs but low accuracy
        assert scheduler.should_advance(0.70, epochs_at_level=5) is False

        # High enough accuracy
        assert scheduler.should_advance(0.90, epochs_at_level=5) is True
        assert scheduler.should_advance(0.95, epochs_at_level=5) is True

    def test_should_advance_max_level(self, scheduler):
        """Test that can't advance beyond max level."""
        scheduler.current_level = 5
        assert scheduler.should_advance(0.99, epochs_at_level=10) is False

    def test_should_regress(self, scheduler):
        """Test regression conditions."""
        scheduler.current_level = 3

        # Not enough epochs
        assert scheduler.should_regress(0.20, epochs_at_level=1) is False

        # Low accuracy with enough epochs
        assert scheduler.should_regress(0.20, epochs_at_level=5) is True

        # Accuracy above threshold
        assert scheduler.should_regress(0.50, epochs_at_level=5) is False

    def test_should_regress_level_1(self, scheduler):
        """Test that can't regress from level 1."""
        scheduler.current_level = 1
        assert scheduler.should_regress(0.10, epochs_at_level=10) is False

    def test_advance_level(self, scheduler):
        """Test level advancement."""
        assert scheduler.current_level == 1

        scheduler.advance_level()

        assert scheduler.current_level == 2
        assert scheduler.epochs_at_current_level == 0
        assert len(scheduler.transition_history) == 1
        assert scheduler.transition_history[0]["type"] == "advance"

    def test_regress_level(self, scheduler):
        """Test level regression."""
        scheduler.current_level = 3

        scheduler.regress_level()

        assert scheduler.current_level == 2
        assert scheduler.epochs_at_current_level == 0
        assert len(scheduler.transition_history) == 1
        assert scheduler.transition_history[0]["type"] == "regress"

    def test_update_stay(self, scheduler):
        """Test update when staying at same level."""
        transition = scheduler.update(blue_accuracy=0.75, num_episodes=50)

        assert transition == LevelTransition.STAY
        assert scheduler.current_level == 1
        assert scheduler.epochs_at_current_level == 1
        assert scheduler.total_epochs == 1

    def test_update_advance(self, scheduler):
        """Test update with advancement."""
        # Need enough epochs and consecutive high accuracy
        for _ in range(5):
            scheduler.update(blue_accuracy=0.95, num_episodes=50)

        # Should have advanced after meeting patience requirement
        assert scheduler.current_level == 2
        assert (
            LevelTransition.ADVANCE in [scheduler.update(0.95, 50) for _ in range(3)]
            or scheduler.current_level == 2
        )

    def test_update_regress(self, scheduler):
        """Test update with regression."""
        # First advance to level 2
        scheduler.current_level = 2
        scheduler.epochs_at_current_level = 5

        # Consistently bad performance
        for _ in range(3):
            scheduler.update(blue_accuracy=0.30, num_episodes=50)

        # Should have regressed
        assert scheduler.current_level == 1

    def test_level_progress_tracking(self, scheduler):
        """Test that progress is tracked per level."""
        scheduler.update(blue_accuracy=0.80, num_episodes=100)
        scheduler.update(blue_accuracy=0.85, num_episodes=100)

        progress = scheduler.level_progress[1]
        assert progress.epochs_spent == 2
        assert progress.total_episodes == 200
        assert progress.accuracy_history == [0.80, 0.85]
        assert progress.best_accuracy == 0.85

    def test_get_curriculum_summary(self, scheduler):
        """Test curriculum summary generation."""
        scheduler.update(0.80, 50)

        summary = scheduler.get_curriculum_summary()

        assert summary["current_level"] == 1
        assert summary["num_levels"] == 5
        assert summary["total_epochs"] == 1
        assert "level_progress" in summary
        assert "transition_history" in summary

    def test_get_progress_report(self, scheduler):
        """Test human-readable progress report."""
        scheduler.update(0.80, 50)
        scheduler.update(0.85, 50)

        report = scheduler.get_progress_report()

        assert "CURRICULUM PROGRESS REPORT" in report
        assert "Current Level: 1" in report
        assert "Total Epochs: 2" in report

    def test_allowed_misleaders(self, scheduler):
        """Test getting allowed misleaders by level."""
        # Level 1 should have few types
        level1_misleaders = scheduler.get_allowed_misleaders(1)
        assert len(level1_misleaders) > 0

        # Level 5 should have all types (if include_lower_levels is True)
        level5_misleaders = scheduler.get_allowed_misleaders(5)
        assert len(level5_misleaders) >= len(level1_misleaders)

    def test_sampling_weights(self, scheduler):
        """Test sampling weight calculation."""
        scheduler.current_level = 3

        weights = scheduler.get_sampling_weights()

        # Weights should be normalized
        total_weight = sum(weights.values())
        assert abs(total_weight - 1.0) < 0.001

        # Current level types should have higher weights
        # (This is more of a sanity check)
        assert len(weights) > 0


class TestAdaptiveCurriculumScheduler:
    """Tests for AdaptiveCurriculumScheduler."""

    @pytest.fixture
    def adaptive_scheduler(self):
        """Create an adaptive scheduler."""
        config = CurriculumConfig(
            num_levels=5,
            min_epochs_per_level=3,
            performance_window=5,
        )
        return AdaptiveCurriculumScheduler(config)

    def test_initialization(self, adaptive_scheduler):
        """Test adaptive scheduler initialization."""
        assert adaptive_scheduler.current_level == 1
        assert adaptive_scheduler.performance_history == []
        assert adaptive_scheduler.window_size == 5

    def test_update_performance(self, adaptive_scheduler):
        """Test performance history tracking."""
        adaptive_scheduler.update_performance(0.70)
        adaptive_scheduler.update_performance(0.75)

        assert adaptive_scheduler.performance_history == [0.70, 0.75]

    def test_get_performance_stats_empty(self, adaptive_scheduler):
        """Test stats with no data."""
        stats = adaptive_scheduler.get_performance_stats()

        assert stats["mean"] == 0.0
        assert stats["std"] == 0.0
        assert stats["trend"] == 0.0

    def test_get_performance_stats(self, adaptive_scheduler):
        """Test performance statistics calculation."""
        # Add increasing performance
        for acc in [0.60, 0.65, 0.70, 0.75, 0.80]:
            adaptive_scheduler.update_performance(acc)

        stats = adaptive_scheduler.get_performance_stats()

        assert stats["mean"] == 0.70
        assert stats["std"] > 0
        assert stats["trend"] > 0  # Positive trend

    def test_get_adaptive_level_insufficient_data(self, adaptive_scheduler):
        """Test adaptive level with insufficient data."""
        # Should return current level when not enough data
        adaptive_scheduler.update_performance(0.90)

        level = adaptive_scheduler.get_adaptive_level()
        assert level == adaptive_scheduler.current_level

    def test_get_adaptive_level_with_data(self, adaptive_scheduler):
        """Test adaptive level calculation with sufficient data."""
        # High accuracy should suggest higher level
        for _ in range(10):
            adaptive_scheduler.update_performance(0.95)

        level = adaptive_scheduler.get_adaptive_level()
        # With 95% accuracy, should suggest level >= 2
        assert level >= 2

    def test_get_current_level_uses_adaptive(self, adaptive_scheduler):
        """Test that get_current_level uses adaptive logic when ready."""
        # Initially uses epoch-based
        assert adaptive_scheduler.get_current_level(0) == 1

        # After enough data, uses adaptive
        for _ in range(10):
            adaptive_scheduler.update_performance(0.90)

        level = adaptive_scheduler.get_current_level(0)
        # Should use adaptive level now
        assert level >= 1

    def test_adaptive_summary_includes_stats(self, adaptive_scheduler):
        """Test that summary includes adaptive-specific stats."""
        # Need enough data
        for _ in range(10):
            adaptive_scheduler.update(0.80, 50)

        summary = adaptive_scheduler.get_curriculum_summary()

        assert "adaptive_stats" in summary
        assert "performance_mean" in summary["adaptive_stats"]
        assert "performance_std" in summary["adaptive_stats"]
        assert "recommended_level" in summary["adaptive_stats"]


class TestCurriculumIntegration:
    """Integration tests for curriculum learning."""

    def test_full_training_simulation(self):
        """Simulate a full training run with curriculum."""
        config = CurriculumConfig(
            num_levels=5,
            min_epochs_per_level=2,
            advance_patience=2,
            regress_patience=2,
            use_dynamic_advancement=False,
        )
        scheduler = CurriculumScheduler(config)

        # Simulate training with improving performance
        transitions = []
        for epoch in range(20):
            # Simulate improving accuracy over time
            accuracy = min(0.5 + epoch * 0.03, 0.98)

            transition = scheduler.update(accuracy, num_episodes=50)
            transitions.append(transition)

        # Should have advanced at least once
        advances = [t for t in transitions if t == LevelTransition.ADVANCE]
        assert len(advances) >= 1

        # Should be at higher level
        assert scheduler.current_level >= 2

        # Check progress tracking
        assert scheduler.total_epochs == 20
        assert len(scheduler.level_progress[1].accuracy_history) > 0

    def test_regression_recovery(self):
        """Test that scheduler can recover from regression."""
        config = CurriculumConfig(
            num_levels=5,
            min_epochs_per_level=2,
            advance_patience=2,
            regress_patience=2,
            use_dynamic_advancement=False,
        )
        scheduler = CurriculumScheduler(config)

        # Start at level 2
        scheduler.current_level = 2
        scheduler.epochs_at_current_level = 5

        # Perform badly
        for _ in range(3):
            scheduler.update(0.30, 50)

        # Should have regressed
        assert scheduler.current_level == 1

        # Now perform well
        for _ in range(10):
            scheduler.update(0.95, 50)

        # Should advance back
        assert scheduler.current_level >= 2

    def test_level_never_skipped(self):
        """Test that levels are never skipped (always advance by 1)."""
        config = CurriculumConfig(
            num_levels=5,
            min_epochs_per_level=1,
            advance_patience=1,
            use_dynamic_advancement=False,
        )
        scheduler = CurriculumScheduler(config)

        level_history = [scheduler.current_level]

        for _ in range(50):
            scheduler.update(0.99, 50)
            level_history.append(scheduler.current_level)

        # Check that no level was skipped
        for i in range(1, len(level_history)):
            diff = abs(level_history[i] - level_history[i - 1])
            assert (
                diff <= 1
            ), f"Level jumped from {level_history[i-1]} to {level_history[i]}"

    def test_target_accuracy_by_level(self):
        """Test that Issue #13 target accuracies are correct."""
        config = CurriculumConfig()
        scheduler = CurriculumScheduler(config)

        # Issue #13 spec:
        # Level 1: 90% to advance
        # Level 2: 80% to advance
        # Level 3: 70% to advance
        # Level 4: 60% to advance
        # Level 5: 50% (final level)

        assert scheduler.get_advance_threshold(1) == 0.90
        assert scheduler.get_advance_threshold(2) == 0.80
        assert scheduler.get_advance_threshold(3) == 0.70
        assert scheduler.get_advance_threshold(4) == 0.60
        assert scheduler.get_advance_threshold(5) == 0.50
