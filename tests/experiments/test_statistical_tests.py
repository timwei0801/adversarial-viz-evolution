"""
Statistical Tests Module Tests

Tests for Issue #32: experiments/analysis/statistical_tests.py
- Descriptive statistics with CI
- Paired comparison
- Independent comparison
- Multi-group comparison
- Multi-seed aggregation
"""

import numpy as np
import pytest

from experiments.analysis.statistical_tests import (
    aggregate_multi_seed_results,
    aggregate_training_curves,
    generate_statistical_report,
    independent_comparison,
    multi_group_comparison,
    paired_comparison,
    report_with_ci,
)

# ========== report_with_ci Tests ==========


class TestReportWithCI:
    """Tests for descriptive statistics with confidence intervals."""

    def test_basic_stats(self):
        """Basic mean and std calculation."""
        values = [0.90, 0.92, 0.88, 0.91, 0.89]
        result = report_with_ci(values, "accuracy")

        assert result.metric == "accuracy"
        assert result.n == 5
        assert 0.89 <= result.mean <= 0.91
        assert result.std > 0

    def test_ci_contains_mean(self):
        """95% CI should contain the mean."""
        values = [0.90, 0.92, 0.88, 0.91, 0.89]
        result = report_with_ci(values, "accuracy")

        assert result.ci_lower <= result.mean <= result.ci_upper

    def test_single_value(self):
        """Single value case: std=0, CI=mean."""
        result = report_with_ci([0.95], "accuracy")

        assert result.mean == 0.95
        assert result.std == 0.0
        assert result.ci_lower == 0.95
        assert result.ci_upper == 0.95

    def test_two_values(self):
        """Two values should still produce valid results."""
        result = report_with_ci([0.90, 0.92], "accuracy")

        assert result.n == 2
        assert result.mean == 0.91
        assert result.std > 0
        assert result.ci_lower < result.mean
        assert result.ci_upper > result.mean

    def test_format_string(self):
        """format() produces readable string."""
        result = report_with_ci([0.90, 0.92, 0.88], "accuracy")
        formatted = result.format()

        assert "±" in formatted
        assert "[" in formatted
        assert "]" in formatted

    def test_to_dict(self):
        """to_dict() returns proper dictionary."""
        result = report_with_ci([0.90, 0.92], "accuracy")
        d = result.to_dict()

        assert "metric" in d
        assert "mean" in d
        assert "std" in d
        assert "ci_lower" in d
        assert "ci_upper" in d
        assert "n" in d

    def test_custom_confidence_level(self):
        """Different confidence levels change CI width."""
        values = [0.90, 0.92, 0.88, 0.91, 0.89]

        ci_95 = report_with_ci(values, "acc", confidence=0.95)
        ci_99 = report_with_ci(values, "acc", confidence=0.99)

        # 99% CI should be wider than 95% CI
        width_95 = ci_95.ci_upper - ci_95.ci_lower
        width_99 = ci_99.ci_upper - ci_99.ci_lower
        assert width_99 > width_95


# ========== paired_comparison Tests ==========


class TestPairedComparison:
    """Tests for paired statistical comparison."""

    def test_significant_difference(self):
        """Detect significant difference between groups."""
        # Use 8 samples to ensure Wilcoxon can reach significance
        group_a = [0.95, 0.93, 0.94, 0.96, 0.95, 0.94, 0.93, 0.96]
        group_b = [0.80, 0.82, 0.78, 0.81, 0.79, 0.80, 0.81, 0.78]

        result = paired_comparison(group_a, group_b, "config_A", "config_B")

        assert result.significant is True
        assert result.p_value < 0.05
        assert result.cohens_d != 0

    def test_no_significant_difference(self):
        """Similar groups should not show significance."""
        group_a = [0.90, 0.91, 0.89, 0.92, 0.90]
        group_b = [0.90, 0.90, 0.91, 0.89, 0.91]

        result = paired_comparison(group_a, group_b, "A", "B")

        assert result.p_value > 0.05

    def test_unequal_length_raises(self):
        """Unequal group lengths should raise ValueError."""
        with pytest.raises(ValueError, match="equal length"):
            paired_comparison([0.9, 0.8], [0.7, 0.6, 0.5], "A", "B")

    def test_effect_size_interpretation(self):
        """Effect size should be interpreted correctly."""
        # Large effect
        group_a = [0.95, 0.93, 0.94, 0.96, 0.95]
        group_b = [0.70, 0.72, 0.68, 0.71, 0.69]

        result = paired_comparison(group_a, group_b, "A", "B")
        assert result.effect_size == "large"

    def test_comparison_label(self):
        """Comparison label is formatted correctly."""
        result = paired_comparison(
            [0.9, 0.8, 0.85], [0.7, 0.6, 0.65], "Config_A", "Config_B"
        )
        assert result.comparison == "Config_A vs Config_B"

    def test_format_p(self):
        """P-value formatting with significance stars."""
        result = paired_comparison(
            [0.95, 0.93, 0.94, 0.96, 0.95, 0.94, 0.93, 0.96],
            [0.70, 0.72, 0.68, 0.71, 0.69, 0.70, 0.71, 0.68],
            "A",
            "B",
        )
        formatted = result.format_p()
        assert "*" in formatted  # Should be significant

    def test_to_dict(self):
        """to_dict() returns proper dictionary."""
        result = paired_comparison([0.9, 0.8, 0.85], [0.7, 0.6, 0.65], "A", "B")
        d = result.to_dict()

        assert "comparison" in d
        assert "test" in d
        assert "p_value" in d
        assert "cohens_d" in d
        assert "effect_size" in d


# ========== independent_comparison Tests ==========


class TestIndependentComparison:
    """Tests for independent (unpaired) comparison."""

    def test_significant_difference(self):
        """Detect significant difference between independent groups."""
        group_a = [0.95, 0.93, 0.94, 0.96, 0.95]
        group_b = [0.80, 0.82, 0.78, 0.81, 0.79]

        result = independent_comparison(group_a, group_b, "A", "B")

        assert result.significant is True
        assert result.p_value < 0.05

    def test_unequal_sizes_ok(self):
        """Independent test works with unequal group sizes."""
        group_a = [0.95, 0.93, 0.94, 0.96, 0.95]
        group_b = [0.80, 0.82, 0.78]

        result = independent_comparison(group_a, group_b, "A", "B")
        # Should not raise
        assert result.test is not None


# ========== multi_group_comparison Tests ==========


class TestMultiGroupComparison:
    """Tests for multi-group statistical comparison."""

    def test_three_groups_significant(self):
        """Detect significant difference among 3 groups."""
        groups = {
            "visual_only": [0.55, 0.58, 0.53, 0.57, 0.54],
            "config_aware": [0.80, 0.82, 0.78, 0.81, 0.79],
            "comprehensive": [0.94, 0.93, 0.95, 0.92, 0.94],
        }

        result = multi_group_comparison(groups)

        assert result.significant is True
        assert result.p_value < 0.05
        assert len(result.groups) == 3

    def test_post_hoc_when_significant(self):
        """Post-hoc tests are generated when omnibus is significant."""
        groups = {
            "A": [0.55, 0.58, 0.53, 0.57, 0.54],
            "B": [0.80, 0.82, 0.78, 0.81, 0.79],
            "C": [0.94, 0.93, 0.95, 0.92, 0.94],
        }

        result = multi_group_comparison(groups)

        assert result.post_hoc is not None
        # 3 groups → 3 pairwise comparisons
        assert len(result.post_hoc) == 3

    def test_two_groups(self):
        """Works with just 2 groups (no post-hoc needed)."""
        groups = {
            "A": [0.80, 0.82, 0.78, 0.81, 0.79],
            "B": [0.94, 0.93, 0.95, 0.92, 0.94],
        }

        result = multi_group_comparison(groups)
        assert result.post_hoc is None  # Only 2 groups, no post-hoc

    def test_insufficient_groups_raises(self):
        """Less than 2 groups should raise ValueError."""
        with pytest.raises(ValueError, match="at least 2"):
            multi_group_comparison({"A": [0.9, 0.8, 0.85]})

    def test_group_stats_included(self):
        """Each group should have descriptive stats."""
        groups = {
            "A": [0.80, 0.82, 0.78],
            "B": [0.94, 0.93, 0.95],
        }

        result = multi_group_comparison(groups)

        assert "A" in result.groups
        assert "B" in result.groups
        assert result.groups["A"].mean < result.groups["B"].mean

    def test_to_dict(self):
        """to_dict() returns proper dictionary."""
        groups = {
            "A": [0.80, 0.82, 0.78],
            "B": [0.94, 0.93, 0.95],
        }

        result = multi_group_comparison(groups)
        d = result.to_dict()

        assert "test" in d
        assert "p_value" in d
        assert "groups" in d


# ========== aggregate_multi_seed_results Tests ==========


class TestAggregateMultiSeed:
    """Tests for multi-seed result aggregation."""

    def _make_run(self, blue_acc, red_wr, seed=42):
        """Helper to create a mock run dict."""
        n = len(blue_acc)
        return {
            "seed": seed,
            "results": {
                "epochs": list(range(n)),
                "blue_accuracy": blue_acc,
                "red_win_rate": red_wr,
                "blue_precision": [0.8] * n,
                "blue_recall": [0.7] * n,
            },
        }

    def test_aggregate_basic(self):
        """Basic aggregation of 3 runs."""
        runs = [
            self._make_run([0.5, 0.7, 0.9], [0.5, 0.3, 0.1], seed=42),
            self._make_run([0.4, 0.6, 0.85], [0.6, 0.4, 0.15], seed=123),
            self._make_run([0.6, 0.75, 0.92], [0.4, 0.25, 0.08], seed=456),
        ]

        agg = aggregate_multi_seed_results(runs)

        assert "blue_accuracy" in agg
        assert agg["blue_accuracy"].n == 3
        # Mean of [0.9, 0.85, 0.92]
        assert 0.85 <= agg["blue_accuracy"].mean <= 0.93

    def test_aggregate_empty(self):
        """Empty runs returns empty dict."""
        assert aggregate_multi_seed_results([]) == {}

    def test_convergence_epoch(self):
        """Convergence epoch is tracked."""
        runs = [
            self._make_run([0.5, 0.7, 0.85], [0.5, 0.3, 0.15], seed=42),
            self._make_run([0.4, 0.6, 0.82], [0.6, 0.4, 0.18], seed=123),
        ]

        agg = aggregate_multi_seed_results(runs)

        assert "convergence_epoch" in agg
        # Both converge at epoch 2 (first >= 0.8)
        assert agg["convergence_epoch"].mean == 2.0


# ========== aggregate_training_curves Tests ==========


class TestAggregateTrainingCurves:
    """Tests for training curve aggregation."""

    def test_basic_aggregation(self):
        """Basic curve aggregation with mean and std."""
        runs = [
            {
                "results": {
                    "blue_accuracy": [0.5, 0.7, 0.9],
                    "red_win_rate": [0.5, 0.3, 0.1],
                }
            },
            {
                "results": {
                    "blue_accuracy": [0.4, 0.6, 0.8],
                    "red_win_rate": [0.6, 0.4, 0.2],
                }
            },
        ]

        curves = aggregate_training_curves(runs)

        assert "blue_accuracy" in curves
        assert len(curves["blue_accuracy"]["mean"]) == 3
        assert len(curves["blue_accuracy"]["std"]) == 3
        assert len(curves["blue_accuracy"]["upper"]) == 3
        assert len(curves["blue_accuracy"]["lower"]) == 3

    def test_unequal_length_aligned(self):
        """Curves of different lengths are aligned to shortest."""
        runs = [
            {"results": {"blue_accuracy": [0.5, 0.7, 0.9, 0.95]}},
            {"results": {"blue_accuracy": [0.4, 0.6, 0.8]}},
        ]

        curves = aggregate_training_curves(runs)

        # Should be aligned to length 3
        assert len(curves["blue_accuracy"]["mean"]) == 3

    def test_empty_runs(self):
        """Empty runs returns empty dict."""
        assert aggregate_training_curves([]) == {}

    def test_upper_lower_bounds(self):
        """Upper = mean + std, lower = mean - std."""
        runs = [
            {"results": {"blue_accuracy": [0.5, 0.7]}},
            {"results": {"blue_accuracy": [0.6, 0.8]}},
        ]

        curves = aggregate_training_curves(runs)
        mean = np.array(curves["blue_accuracy"]["mean"])
        std = np.array(curves["blue_accuracy"]["std"])
        upper = np.array(curves["blue_accuracy"]["upper"])
        lower = np.array(curves["blue_accuracy"]["lower"])

        np.testing.assert_allclose(upper, mean + std)
        np.testing.assert_allclose(lower, mean - std)


# ========== generate_statistical_report Tests ==========


class TestGenerateStatisticalReport:
    """Tests for statistical report generation."""

    def test_basic_report(self):
        """Generate a basic report with 2 groups."""
        groups = {
            "baseline": [
                {"results": {"blue_accuracy": [0.5, 0.7, 0.85]}},
                {"results": {"blue_accuracy": [0.4, 0.6, 0.80]}},
                {"results": {"blue_accuracy": [0.45, 0.65, 0.82]}},
            ],
            "improved": [
                {"results": {"blue_accuracy": [0.5, 0.8, 0.95]}},
                {"results": {"blue_accuracy": [0.45, 0.75, 0.93]}},
                {"results": {"blue_accuracy": [0.5, 0.78, 0.94]}},
            ],
        }

        report = generate_statistical_report(groups, metric="blue_accuracy")

        assert "Statistical Analysis" in report
        assert "baseline" in report
        assert "improved" in report
        assert "±" in report

    def test_report_with_baseline(self):
        """Report uses specified baseline for comparisons."""
        groups = {
            "config_A": [
                {"results": {"blue_accuracy": [0.9]}},
                {"results": {"blue_accuracy": [0.92]}},
            ],
            "config_B": [
                {"results": {"blue_accuracy": [0.85]}},
                {"results": {"blue_accuracy": [0.87]}},
            ],
        }

        report = generate_statistical_report(groups, baseline_name="config_A")

        assert "config_A" in report
        # Baseline should show "—" for p-value
        assert "—" in report

    def test_empty_data(self):
        """Empty data returns appropriate message."""
        report = generate_statistical_report({})
        assert "No data" in report
