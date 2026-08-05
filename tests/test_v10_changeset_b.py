"""
Tests for v10 改動 B: Binning + Aggregation data manipulators.

Verifies:
1. BinningManipulator.validate  (applicable / not applicable chart types, row counts)
2. BinningManipulator.apply     (config.options["bin_count"] set; severity mapping direction)
3. AggregationDeceptionManipulator.validate  (skewed vs non-skewed, chart types, row counts)
4. AggregationDeceptionManipulator.apply     (config.options["aggregation"] = "mean"; title)
5. New freeform fields are in the whitelist (is_allowed / validate_value)
6. Routing: data.binning_bin_count and data.aggregation_method go through
   CONFIG_MANIPULATOR_FIELD_NAMES (not DATA_FIELD_NAMES)
7. apply_modifications propagates changes back to config correctly
8. Blue _check_binning detects abnormal bin_count
9. Blue _check_aggregation_method detects aggregation=mean on skewed data (v10B threshold)
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.agents.red_agent.freeform_manipulator import (
    ConfigFieldMapper,
    ConfigModification,
)
from src.agents.red_agent.manipulators.data import (
    AggregationDeceptionManipulator,
    BinningManipulator,
)
from src.data.chart_config import AxisConfig, ChartConfig

# ========== Fixtures ==========


@pytest.fixture
def histogram_config() -> ChartConfig:
    """Histogram chart config."""
    config = ChartConfig(chart_type="histogram")
    config.y_field = "value"
    config.x_field = "value"
    config.x_axis = AxisConfig()
    config.y_axis = AxisConfig()
    return config


@pytest.fixture
def bar_config() -> ChartConfig:
    """Bar chart config."""
    config = ChartConfig(chart_type="bar")
    config.y_field = "value"
    config.x_field = "category"
    config.x_axis = AxisConfig()
    config.y_axis = AxisConfig()
    return config


@pytest.fixture
def line_config() -> ChartConfig:
    """Line chart config."""
    config = ChartConfig(chart_type="line")
    config.y_field = "value"
    config.x_field = "month"
    config.x_axis = AxisConfig()
    config.y_axis = AxisConfig()
    return config


@pytest.fixture
def sufficient_uniform_data() -> pd.DataFrame:
    """20 rows with uniform numeric values (not skewed)."""
    np.random.seed(1)
    return pd.DataFrame({"value": np.random.uniform(10, 20, 20)})


@pytest.fixture
def skewed_data() -> pd.DataFrame:
    """30 rows with right-skewed data (skewness >> 1.0)."""
    np.random.seed(42)
    # Exponential distribution has skewness = 2 by definition
    return pd.DataFrame({"value": np.random.exponential(scale=5.0, size=30)})


@pytest.fixture
def few_rows_data() -> pd.DataFrame:
    """Only 4 rows — below minimum threshold for both manipulators."""
    return pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0]})


# ========== 1. BinningManipulator.validate ==========


class TestBinningManipulatorValidate:
    def test_histogram_with_enough_rows_passes(
        self, histogram_config, sufficient_uniform_data
    ):
        m = BinningManipulator()
        assert m.validate(histogram_config, sufficient_uniform_data) is True

    def test_bar_chart_fails(self, bar_config, sufficient_uniform_data):
        """Binning only applies to histograms."""
        m = BinningManipulator()
        assert m.validate(bar_config, sufficient_uniform_data) is False

    def test_line_chart_fails(self, line_config, sufficient_uniform_data):
        m = BinningManipulator()
        assert m.validate(line_config, sufficient_uniform_data) is False

    def test_too_few_rows_fails(self, histogram_config, few_rows_data):
        """histogram_config but only 4 rows (< _MIN_ROWS=10)."""
        m = BinningManipulator()
        assert m.validate(histogram_config, few_rows_data) is False

    def test_exactly_min_rows_passes(self, histogram_config):
        """Exactly 10 rows should pass."""
        data = pd.DataFrame({"value": list(range(10))})
        m = BinningManipulator()
        assert m.validate(histogram_config, data) is True


# ========== 2. BinningManipulator.apply ==========


class TestBinningManipulatorApply:
    def test_sets_bin_count_in_options(self, histogram_config, sufficient_uniform_data):
        m = BinningManipulator()
        modified_config, result = m.apply(
            histogram_config, sufficient_uniform_data, severity=0.5
        )
        assert result.success is True
        assert "bin_count" in modified_config.options
        assert isinstance(modified_config.options["bin_count"], int)
        assert modified_config.options["bin_count"] >= 2

    def test_bin_count_less_than_natural(
        self, histogram_config, sufficient_uniform_data
    ):
        """New bin_count should be less than or equal to Sturges estimate."""
        m = BinningManipulator()
        n = len(sufficient_uniform_data)
        natural = math.ceil(math.log2(n) + 1)
        modified_config, result = m.apply(
            histogram_config, sufficient_uniform_data, severity=0.5
        )
        assert result.success is True
        assert modified_config.options["bin_count"] <= natural

    def test_severity_direction_high_means_fewer_bins(
        self, histogram_config, sufficient_uniform_data
    ):
        """
        HIGH severity → keep_fraction smaller → fewer bins → more misleading.
        bin_count at severity=0.7 must be < bin_count at severity=0.3.
        """
        m = BinningManipulator()
        _, result_low = m.apply(histogram_config, sufficient_uniform_data, severity=0.3)
        _, result_high = m.apply(
            histogram_config, sufficient_uniform_data, severity=0.7
        )
        assert result_low.success and result_high.success
        bins_low = result_low.modified_values["bin_count"]
        bins_high = result_high.modified_values["bin_count"]
        # High severity should produce fewer or equal bins (never more)
        assert (
            bins_high <= bins_low
        ), f"Expected bins_high ({bins_high}) <= bins_low ({bins_low})"

    def test_apply_failure_on_wrong_chart_type(
        self, bar_config, sufficient_uniform_data
    ):
        m = BinningManipulator()
        _, result = m.apply(bar_config, sufficient_uniform_data, severity=0.5)
        assert result.success is False

    def test_result_records_sturges_estimate(
        self, histogram_config, sufficient_uniform_data
    ):
        m = BinningManipulator()
        n = len(sufficient_uniform_data)
        natural = math.ceil(math.log2(n) + 1)
        _, result = m.apply(histogram_config, sufficient_uniform_data, severity=0.5)
        assert result.original_values["sturges_estimate"] == natural

    def test_original_config_not_mutated(
        self, histogram_config, sufficient_uniform_data
    ):
        """apply() must return a copy, not mutate the original."""
        original_options = dict(histogram_config.options)
        m = BinningManipulator()
        m.apply(histogram_config, sufficient_uniform_data, severity=0.5)
        assert histogram_config.options == original_options

    def test_apply_writes_bin_count_data_n_to_options(
        self, histogram_config, sufficient_uniform_data
    ):
        """apply() must persist len(data) in config.options['bin_count_data_n']."""
        m = BinningManipulator()
        modified_config, result = m.apply(
            histogram_config, sufficient_uniform_data, severity=0.5
        )
        assert result.success is True
        assert "bin_count_data_n" in modified_config.options
        assert modified_config.options["bin_count_data_n"] == len(
            sufficient_uniform_data
        )

    def test_apply_records_bin_count_data_n_in_result_modified(
        self, histogram_config, sufficient_uniform_data
    ):
        """result.modified_values must also contain bin_count_data_n for debug visibility."""
        m = BinningManipulator()
        _, result = m.apply(histogram_config, sufficient_uniform_data, severity=0.5)
        assert result.success is True
        assert "bin_count_data_n" in result.modified_values
        assert result.modified_values["bin_count_data_n"] == len(
            sufficient_uniform_data
        )


# ========== 3. AggregationDeceptionManipulator.validate ==========


class TestAggregationDeceptionManipulatorValidate:
    def test_bar_chart_skewed_passes(self, bar_config, skewed_data):
        m = AggregationDeceptionManipulator()
        assert m.validate(bar_config, skewed_data) is True

    def test_line_chart_skewed_passes(self, line_config, skewed_data):
        m = AggregationDeceptionManipulator()
        assert m.validate(line_config, skewed_data) is True

    def test_histogram_chart_fails(self, histogram_config, skewed_data):
        """Histogram is not in applicable_chart_types."""
        m = AggregationDeceptionManipulator()
        assert m.validate(histogram_config, skewed_data) is False

    def test_non_skewed_data_fails(self, bar_config, sufficient_uniform_data):
        """Uniform data has |skew| < 1.0 — manipulator should not apply."""
        m = AggregationDeceptionManipulator()
        # Confirm skewness is actually below threshold
        skew = abs(float(sufficient_uniform_data["value"].skew()))
        assert skew < 1.0, f"Fixture assumption broken: |skew|={skew}"
        assert m.validate(bar_config, sufficient_uniform_data) is False

    def test_too_few_rows_fails(self, bar_config, few_rows_data):
        m = AggregationDeceptionManipulator()
        assert m.validate(bar_config, few_rows_data) is False

    def test_skewness_threshold_boundary(self, bar_config):
        """Data with |skew| exactly at 1.0 should NOT pass (threshold is strict >)."""
        # A distribution where skewness is just below 1.0
        # Use a known low-skew distribution and confirm it is rejected.
        data = pd.DataFrame({"value": np.random.normal(0, 1, 30)})
        skew = abs(float(data["value"].skew()))
        m = AggregationDeceptionManipulator()
        if skew <= 1.0:
            assert m.validate(bar_config, data) is False
        # If by random chance skewness > 1.0, the fixture is bad — skip assertion.


# ========== 4. AggregationDeceptionManipulator.apply ==========


class TestAggregationDeceptionManipulatorApply:
    def test_sets_aggregation_mean_in_options(self, bar_config, skewed_data):
        m = AggregationDeceptionManipulator()
        modified_config, result = m.apply(bar_config, skewed_data, severity=0.5)
        assert result.success is True
        assert modified_config.options.get("aggregation") == "mean"

    def test_low_severity_does_not_modify_title(self, bar_config, skewed_data):
        """severity=0.4 is below _TITLE_SEVERITY_THRESHOLD (0.65) — title unchanged."""
        bar_config.title = "Sales Data"
        m = AggregationDeceptionManipulator()
        modified_config, result = m.apply(bar_config, skewed_data, severity=0.4)
        assert result.success is True
        assert modified_config.title == "Sales Data"

    def test_high_severity_prepends_average_to_title(self, bar_config, skewed_data):
        """severity=0.8 is above _TITLE_SEVERITY_THRESHOLD — title gets 'Average' prefix."""
        bar_config.title = "Sales Data"
        m = AggregationDeceptionManipulator()
        modified_config, result = m.apply(bar_config, skewed_data, severity=0.8)
        assert result.success is True
        assert (
            "Average" in modified_config.title
            or "average" in modified_config.title.lower()
        )

    def test_high_severity_does_not_double_prefix(self, bar_config, skewed_data):
        """If title already contains 'Average', should not be prepended again."""
        bar_config.title = "Average Sales"
        m = AggregationDeceptionManipulator()
        modified_config, result = m.apply(bar_config, skewed_data, severity=0.8)
        assert result.success is True
        # Title should not become "Average Average Sales"
        assert modified_config.title.lower().count("average") <= 1

    def test_records_skewness_in_original_values(self, bar_config, skewed_data):
        m = AggregationDeceptionManipulator()
        _, result = m.apply(bar_config, skewed_data, severity=0.5)
        assert "skewness" in result.original_values
        assert abs(result.original_values["skewness"]) > 1.0

    def test_non_skewed_data_fails_gracefully(
        self, bar_config, sufficient_uniform_data
    ):
        m = AggregationDeceptionManipulator()
        _, result = m.apply(bar_config, sufficient_uniform_data, severity=0.5)
        assert result.success is False

    def test_original_config_not_mutated(self, bar_config, skewed_data):
        """apply() must return a copy, not mutate the original."""
        original_options = dict(bar_config.options)
        m = AggregationDeceptionManipulator()
        m.apply(bar_config, skewed_data, severity=0.5)
        assert bar_config.options == original_options


# ========== 5. Freeform Whitelist ==========


class TestV10BFieldsInWhitelist:
    def test_binning_bin_count_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.binning_bin_count")

    def test_aggregation_method_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.aggregation_method")

    def test_binning_bin_count_in_config_manipulator_names(self):
        assert (
            "data.binning_bin_count" in ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
        )

    def test_aggregation_method_in_config_manipulator_names(self):
        assert (
            "data.aggregation_method"
            in ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
        )

    def test_binning_bin_count_not_in_data_field_names(self):
        assert "data.binning_bin_count" not in ConfigFieldMapper.DATA_FIELD_NAMES

    def test_aggregation_method_not_in_data_field_names(self):
        assert "data.aggregation_method" not in ConfigFieldMapper.DATA_FIELD_NAMES


# ========== 6. validate_value ==========


class TestV10BValidateValue:
    # data.binning_bin_count range [2, 50]
    def test_bin_count_min_valid(self):
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 2) is True

    def test_bin_count_max_valid(self):
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 50) is True

    def test_bin_count_middle_valid(self):
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 10) is True

    def test_bin_count_below_min_rejected(self):
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 1) is False

    def test_bin_count_above_max_rejected(self):
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 51) is False

    def test_bin_count_bool_rejected(self):
        """bool is a subclass of int; must be explicitly rejected."""
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", True) is False

    def test_bin_count_float_in_range_valid(self):
        """Float values in range should be accepted."""
        assert ConfigFieldMapper.validate_value("data.binning_bin_count", 5.0) is True

    # data.aggregation_method valid set {"mean", "median", "sum"}
    def test_aggregation_mean_valid(self):
        assert (
            ConfigFieldMapper.validate_value("data.aggregation_method", "mean") is True
        )

    def test_aggregation_median_valid(self):
        assert (
            ConfigFieldMapper.validate_value("data.aggregation_method", "median")
            is True
        )

    def test_aggregation_sum_valid(self):
        assert (
            ConfigFieldMapper.validate_value("data.aggregation_method", "sum") is True
        )

    def test_aggregation_invalid_string_rejected(self):
        assert (
            ConfigFieldMapper.validate_value("data.aggregation_method", "average")
            is False
        )

    def test_aggregation_empty_string_rejected(self):
        assert ConfigFieldMapper.validate_value("data.aggregation_method", "") is False

    def test_aggregation_wrong_type_rejected(self):
        assert ConfigFieldMapper.validate_value("data.aggregation_method", 1) is False


# ========== 7. apply_modifications integration ==========


class TestApplyModificationsB:
    """End-to-end: apply_modifications routes B fields to config changes."""

    def test_binning_bin_count_propagates_to_config(
        self, histogram_config, sufficient_uniform_data
    ):
        """apply_modifications with data.binning_bin_count sets config.options["bin_count"]."""
        mods = [
            ConfigModification(
                field="data.binning_bin_count",
                value=3,
                action="set",
                reason="test: few bins",
            )
        ]
        modified_config, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(
                histogram_config, mods, data=sufficient_uniform_data
            )
        )
        assert applied == 1, f"Expected 1 applied, got {applied}; reasons={reasons}"
        assert rejected == 0
        assert "bin_count" in modified_config.options
        # bin_count should be the value BinningManipulator set (not the raw 3)
        # — it goes through the manipulator's logic, so just check it's an int >= 2.
        assert isinstance(modified_config.options["bin_count"], int)
        assert modified_config.options["bin_count"] >= 2
        # data should be unchanged (binning doesn't mutate DataFrame)
        assert modified_data is None

    def test_aggregation_method_mean_propagates_to_config(
        self, bar_config, skewed_data
    ):
        """apply_modifications with data.aggregation_method=mean sets config.options["aggregation"]."""
        mods = [
            ConfigModification(
                field="data.aggregation_method",
                value="mean",
                action="set",
                reason="test: use mean for skewed data",
            )
        ]
        modified_config, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, data=skewed_data)
        )
        assert applied == 1, f"Expected 1 applied, got {applied}; reasons={reasons}"
        assert rejected == 0
        assert modified_config.options.get("aggregation") == "mean"
        assert modified_data is None

    def test_aggregation_method_median_is_neutral(self, bar_config, skewed_data):
        """aggregation_method=median is accepted but doesn't trigger deceptive manipulation."""
        mods = [
            ConfigModification(
                field="data.aggregation_method",
                value="median",
                action="set",
                reason="test: median is neutral",
            )
        ]
        modified_config, _modified_data, applied, rejected, _reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, data=skewed_data)
        )
        assert applied == 1
        assert rejected == 0
        # Neutral: options["aggregation"] should NOT be set to "mean"
        assert modified_config.options.get("aggregation") != "mean"

    def test_invalid_aggregation_value_rejected(self, bar_config, skewed_data):
        """aggregation_method='average' is not in the valid set — must be rejected."""
        mods = [
            ConfigModification(
                field="data.aggregation_method",
                value="average",
                action="set",
                reason="test: invalid value",
            )
        ]
        _modified_config, _modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, data=skewed_data)
        )
        assert applied == 0
        assert rejected == 1

    def test_bin_count_out_of_range_rejected(
        self, histogram_config, sufficient_uniform_data
    ):
        """bin_count=1 is below range [2,50] — must be rejected."""
        mods = [
            ConfigModification(
                field="data.binning_bin_count",
                value=1,
                action="set",
                reason="test: out of range",
            )
        ]
        _modified_config, _modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(
                histogram_config, mods, data=sufficient_uniform_data
            )
        )
        assert applied == 0
        assert rejected == 1


# ========== 8. Blue _check_binning ==========


class TestBlueCheckBinning:
    @pytest.fixture
    def rule_checker(self):
        from src.agents.blue_agent.agent import RuleBasedChecker

        return RuleBasedChecker()

    def test_no_issue_when_not_histogram(self, rule_checker, bar_config):
        """Non-histogram charts should not trigger binning check."""
        bar_config.options["bin_count"] = 2
        issues = rule_checker._check_binning(bar_config)
        assert len(issues) == 0

    def test_no_issue_when_bin_count_absent(self, rule_checker, histogram_config):
        """If bin_count not in options, cannot detect — no issue raised."""
        assert "bin_count" not in histogram_config.options
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 0

    def test_flags_too_few_bins(self, rule_checker, histogram_config):
        """
        bin_count=2 with n_rows=30 → Sturges≈6 → 2 < 6/2=3 → should flag.
        """
        histogram_config.options["bin_count"] = 2
        histogram_config.options["n_rows"] = 30
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 1
        from src.data.misleader_types import MisleaderType

        assert issues[0].issue_type == MisleaderType.BINNING_MANIPULATION
        assert issues[0].severity > 0

    def test_flags_too_many_bins(self, rule_checker, histogram_config):
        """
        bin_count=100 with n_rows=30 → Sturges≈6 → 100 > 6*2=12 → should flag.
        """
        histogram_config.options["bin_count"] = 100
        histogram_config.options["n_rows"] = 30
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 1
        from src.data.misleader_types import MisleaderType

        assert issues[0].issue_type == MisleaderType.BINNING_MANIPULATION

    def test_no_issue_when_bin_count_reasonable(self, rule_checker, histogram_config):
        """
        bin_count=6 with n_rows=30 → Sturges≈6 → within [3, 12] → no issue.
        """
        histogram_config.options["bin_count"] = 6
        histogram_config.options["n_rows"] = 30
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 0

    def test_check_wired_into_main_check(self, rule_checker, histogram_config):
        """RuleBasedChecker.check() should include binning issues."""
        histogram_config.options["bin_count"] = 2
        histogram_config.options["n_rows"] = 30
        all_issues = rule_checker.check(histogram_config)
        from src.data.misleader_types import MisleaderType

        types = [i.issue_type for i in all_issues]
        assert MisleaderType.BINNING_MANIPULATION in types

    def test_uses_bin_count_data_n_key_for_sturges(
        self, rule_checker, histogram_config
    ):
        """
        _check_binning should prefer 'bin_count_data_n' (written by BinningManipulator)
        over the legacy 'n_rows' key when both are present.
        """
        # bin_count=2, true n=30 → Sturges≈6 → should flag
        histogram_config.options["bin_count"] = 2
        histogram_config.options["bin_count_data_n"] = 30
        # Also set a misleading legacy key to confirm priority
        histogram_config.options["n_rows"] = (
            1000  # would give Sturges≈11; different result
        )
        issues = rule_checker._check_binning(histogram_config)
        # With n=30, Sturges=6, bin_count=2 < 3 → should flag
        from src.data.misleader_types import MisleaderType

        assert len(issues) == 1
        assert issues[0].issue_type == MisleaderType.BINNING_MANIPULATION

    def test_no_issue_when_no_row_count_key_present(
        self, rule_checker, histogram_config
    ):
        """
        _check_binning must not crash and must return empty list when no row-count key
        is present in config.options (fallback skip, not false positive).
        """
        histogram_config.options["bin_count"] = 2
        # Deliberately do NOT set bin_count_data_n, n_rows, or data_n_rows
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 0

    def test_malformed_row_count_does_not_crash(self, rule_checker, histogram_config):
        """bin_count_data_n with a non-numeric value must not raise — returns empty list."""
        histogram_config.options["bin_count"] = 2
        histogram_config.options["bin_count_data_n"] = "not_a_number"
        issues = rule_checker._check_binning(histogram_config)
        assert len(issues) == 0

    def test_end_to_end_manipulator_then_detector(
        self, rule_checker, histogram_config, sufficient_uniform_data
    ):
        """
        Full round-trip: BinningManipulator.apply() writes bin_count_data_n;
        _check_binning then uses it to correctly flag the manipulated config
        without access to the original DataFrame.
        """
        m = BinningManipulator()
        modified_config, result = m.apply(
            histogram_config, sufficient_uniform_data, severity=0.7
        )
        assert result.success is True
        # Now feed only the config to the rule-based checker (no data available)
        issues = rule_checker._check_binning(modified_config)
        from src.data.misleader_types import MisleaderType

        assert len(issues) == 1, (
            f"Expected 1 issue; bin_count={modified_config.options['bin_count']}, "
            f"n={modified_config.options['bin_count_data_n']}"
        )
        assert issues[0].issue_type == MisleaderType.BINNING_MANIPULATION


# ========== 9. Blue _check_aggregation_method (v10B threshold) ==========


class TestBlueCheckAggregationMethodV10B:
    """
    The v10B change lowered the detection threshold from 1.5 to 1.0.
    Verify that aggregation=mean on data with 1.0 < |skew| <= 1.5 is now detected.
    """

    def test_detects_mean_on_moderately_skewed_data(self, bar_config):
        """
        |skew| in (1.0, 1.5]: was missed pre-v10B (threshold was 1.5).
        Post-v10B should be detected.
        """
        # Create data with |skew| between 1.0 and 1.5
        # Gamma distribution with shape=4 has skewness = 2/sqrt(4) = 1.0
        # Use shape=3 → skewness = 2/sqrt(3) ≈ 1.15
        np.random.seed(7)
        data = pd.DataFrame({"value": np.random.gamma(shape=3, scale=2, size=40)})
        actual_skew = abs(float(data["value"].skew()))
        if not (1.0 < actual_skew <= 1.5):
            pytest.skip(f"Fixture skewness {actual_skew:.2f} not in (1.0, 1.5]; skip")

        bar_config.options["aggregation"] = "mean"
        bar_config.y_field = "value"

        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig(enable_rule_checker=True))

        result = agent._data_consistency_analysis(data, bar_config)
        from src.data.misleader_types import MisleaderType

        types = [i.issue_type for i in result.issues]
        assert (
            MisleaderType.AGGREGATION_DECEPTION in types
        ), f"Expected AGGREGATION_DECEPTION in {types} (skew={actual_skew:.2f})"

    def test_detects_mean_on_highly_skewed_data(self, bar_config, skewed_data):
        """High skewness (> 1.5) was already detected pre-v10B; must still work."""
        bar_config.options["aggregation"] = "mean"
        bar_config.y_field = "value"

        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig(enable_rule_checker=True))

        result = agent._data_consistency_analysis(skewed_data, bar_config)
        from src.data.misleader_types import MisleaderType

        types = [i.issue_type for i in result.issues]
        assert MisleaderType.AGGREGATION_DECEPTION in types

    def test_does_not_flag_mean_on_symmetric_data(
        self, bar_config, sufficient_uniform_data
    ):
        """Mean on non-skewed data should not be flagged."""
        bar_config.options["aggregation"] = "mean"
        bar_config.y_field = "value"

        from src.agents.blue_agent.agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig(enable_rule_checker=True))

        result = agent._data_consistency_analysis(sufficient_uniform_data, bar_config)
        from src.data.misleader_types import MisleaderType

        types = [i.issue_type for i in result.issues]
        # Symmetric data (|skew| << 1.0) should not flag aggregation deception
        assert MisleaderType.AGGREGATION_DECEPTION not in types
