"""
Unit tests for data-layer manipulators (修6).

Tests CherryPickingManipulator, OutlierHidingManipulator, and BaselineManipulator:
- apply() succeeds and returns expected types
- apply_with_data() correctly modifies the DataFrame
- severity affects magnitude of manipulation
- ManipulationResult has correct fields
- Backward compat: apply_with_data is available on BaseManipulator
"""

import numpy as np
import pandas as pd
import pytest

from src.agents.red_agent.manipulators.base import BaseManipulator, ManipulationResult
from src.agents.red_agent.manipulators.data import (
    BaselineManipulator,
    CherryPickingManipulator,
    OutlierHidingManipulator,
    _get_value_column,
)
from src.data.chart_config import AxisConfig, ChartConfig

# ========== Fixtures ==========


@pytest.fixture
def bar_config():
    """Simple bar chart config with y_field='value'."""
    config = ChartConfig(chart_type="bar")
    config.y_field = "value"
    config.x_field = "category"
    return config


@pytest.fixture
def line_config():
    """Line chart config with y_field='value'."""
    config = ChartConfig(chart_type="line")
    config.y_field = "value"
    config.x_field = "date"
    return config


@pytest.fixture
def sample_data():
    """Sample DataFrame with known distribution."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "category": list("ABCDEFGHIJKLMNOPQRST"),
            "value": [
                10,
                20,
                30,
                40,
                50,
                60,
                70,
                80,
                90,
                100,
                15,
                25,
                35,
                45,
                55,
                65,
                75,
                85,
                95,
                105,
            ],
        }
    )


@pytest.fixture
def data_with_outliers():
    """DataFrame with clear outliers for IQR testing."""
    base = [50.0] * 8 + [51.0] * 8  # tight cluster
    outlier_low = [0.0]  # below Q1 - 1.5*IQR
    outlier_high = [200.0]  # above Q3 + 1.5*IQR
    values = base + outlier_low + outlier_high
    return pd.DataFrame(
        {
            "category": [f"X{i}" for i in range(len(values))],
            "value": values,
        }
    )


# ========== _get_value_column helper ==========


class TestGetValueColumn:
    def test_uses_y_field_from_config(self, bar_config, sample_data):
        col = _get_value_column(bar_config, sample_data)
        assert col == "value"

    def test_falls_back_to_first_numeric_col(self, sample_data):
        """When y_field not set, returns first numeric column."""
        config = ChartConfig(chart_type="bar")
        col = _get_value_column(config, sample_data)
        assert col == "value"  # 'value' is first numeric col

    def test_returns_none_when_no_numeric_col(self, bar_config):
        data = pd.DataFrame({"cat": ["a", "b"], "label": ["x", "y"]})
        col = _get_value_column(bar_config, data)
        assert col is None


# ========== BaseManipulator.apply_with_data default ==========


class TestApplyWithDataDefault:
    """Verify default apply_with_data in BaseManipulator returns data unchanged."""

    def test_default_returns_same_data(self, bar_config, sample_data):
        """Non-data manipulators should return same data object via default impl."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manip = TruncatedAxisManipulator()
        bar_config.y_field = "value"
        # Ensure validate passes
        config, data_out, result = manip.apply_with_data(
            bar_config, sample_data, severity=0.5
        )
        # data should be same object (not mutated)
        assert data_out is sample_data


# ========== CherryPickingManipulator ==========


class TestCherryPickingManipulator:
    def test_apply_returns_correct_types(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        config, result = manip.apply(bar_config, sample_data, severity=0.8)
        assert isinstance(config, ChartConfig)
        assert isinstance(result, ManipulationResult)
        assert result.success is True
        assert result.misleader_type.value == "cherry_picking"

    def test_apply_with_data_reduces_rows(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        config, modified, result = manip.apply_with_data(
            bar_config, sample_data, severity=0.8
        )
        assert isinstance(modified, pd.DataFrame)
        assert len(modified) < len(sample_data)
        assert result.success is True

    def test_higher_severity_drops_more_rows(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        _, mod_low, _ = manip.apply_with_data(bar_config, sample_data, severity=0.5)
        _, mod_high, _ = manip.apply_with_data(bar_config, sample_data, severity=1.0)
        # Higher severity keeps fewer (or equal) rows
        assert len(mod_low) >= len(mod_high)

    def test_result_records_rows_dropped(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        _, modified, result = manip.apply_with_data(
            bar_config, sample_data, severity=0.8
        )
        dropped = result.modified_values.get("rows_dropped", 0)
        assert dropped == len(sample_data) - len(modified)

    def test_never_drops_all_rows(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        _, modified, result = manip.apply_with_data(
            bar_config, sample_data, severity=1.0
        )
        assert len(modified) > 0

    def test_validate_requires_enough_rows(self, bar_config):
        """Fails validation with fewer than 6 rows."""
        small_data = pd.DataFrame({"value": [1, 2, 3], "category": ["a", "b", "c"]})
        manip = CherryPickingManipulator()
        assert manip.validate(bar_config, small_data) is False

    def test_validate_ok_with_sufficient_data(self, bar_config, sample_data):
        manip = CherryPickingManipulator()
        assert manip.validate(bar_config, sample_data) is True

    def test_severity_clamped_to_metadata_range(self, bar_config, sample_data):
        """apply_with_data should clamp severity to [0.5, 1.0] per taxonomy."""
        manip = CherryPickingManipulator()
        # Severity 0.0 is below min=0.5 — should clamp
        _, modified, result = manip.apply_with_data(
            bar_config, sample_data, severity=0.0
        )
        assert result.severity_applied >= 0.5


# ========== OutlierHidingManipulator ==========


class TestOutlierHidingManipulator:
    def test_apply_returns_correct_types(self, bar_config, data_with_outliers):
        manip = OutlierHidingManipulator()
        config, result = manip.apply(bar_config, data_with_outliers, severity=0.6)
        assert isinstance(config, ChartConfig)
        assert isinstance(result, ManipulationResult)
        assert result.success is True
        assert result.misleader_type.value == "outlier_hiding"

    def test_apply_with_data_removes_outliers(self, bar_config, data_with_outliers):
        manip = OutlierHidingManipulator()
        config, modified, result = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.6
        )
        assert isinstance(modified, pd.DataFrame)
        # Should have removed the two extreme outliers
        assert len(modified) < len(data_with_outliers)
        # Extreme values should be gone
        assert modified["value"].max() < 200.0
        assert modified["value"].min() > 0.0

    def test_higher_severity_removes_more(self, bar_config, data_with_outliers):
        manip = OutlierHidingManipulator()
        _, mod_low, _ = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.4
        )
        _, mod_high, _ = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.9
        )
        # Higher severity = tighter IQR bounds = fewer rows
        assert len(mod_low) >= len(mod_high)

    def test_result_records_outliers_removed(self, bar_config, data_with_outliers):
        manip = OutlierHidingManipulator()
        _, modified, result = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.6
        )
        removed = result.modified_values.get("outliers_removed", 0)
        assert removed == len(data_with_outliers) - len(modified)

    def test_never_drops_all_rows(self, bar_config, data_with_outliers):
        manip = OutlierHidingManipulator()
        _, modified, result = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.9
        )
        assert len(modified) > 0

    def test_validate_fails_on_zero_iqr(self, bar_config):
        """Cannot apply when all values are identical (IQR=0)."""
        constant_data = pd.DataFrame(
            {"value": [50.0] * 10, "category": list("ABCDEFGHIJ")}
        )
        manip = OutlierHidingManipulator()
        assert not manip.validate(bar_config, constant_data)

    def test_iqr_multiplier_range(self):
        """_iqr_multiplier should stay in [0.5, 2.0]."""
        assert OutlierHidingManipulator._iqr_multiplier(0.4) == pytest.approx(
            1.5, abs=0.01
        )
        assert OutlierHidingManipulator._iqr_multiplier(0.9) == pytest.approx(
            0.5, abs=0.01
        )
        # Extreme values stay clamped
        assert OutlierHidingManipulator._iqr_multiplier(0.0) == 2.0
        assert OutlierHidingManipulator._iqr_multiplier(1.0) == 0.5

    def test_severity_clamped_to_metadata_range(self, bar_config, data_with_outliers):
        """Severity 0.0 below min=0.4 should be clamped."""
        manip = OutlierHidingManipulator()
        _, modified, result = manip.apply_with_data(
            bar_config, data_with_outliers, severity=0.0
        )
        assert result.severity_applied >= 0.4


# ========== BaselineManipulator ==========


class TestBaselineManipulator:
    def test_apply_returns_correct_types(self, line_config, sample_data):
        manip = BaselineManipulator()
        config, result = manip.apply(line_config, sample_data, severity=0.6)
        assert isinstance(config, ChartConfig)
        assert isinstance(result, ManipulationResult)
        assert result.success is True
        assert result.misleader_type.value == "baseline_manipulation"

    def test_apply_with_data_shifts_values(self, line_config, sample_data):
        manip = BaselineManipulator()
        original_mean = sample_data["value"].mean()
        config, modified, result = manip.apply_with_data(
            line_config, sample_data, severity=0.6
        )
        assert isinstance(modified, pd.DataFrame)
        # Values should be shifted downward
        assert modified["value"].mean() < original_mean
        # Shift amount should be positive (we subtract)
        shift = result.modified_values.get("shift_amount", 0)
        assert shift > 0

    def test_higher_severity_shifts_more(self, line_config, sample_data):
        manip = BaselineManipulator()
        original_mean = float(sample_data["value"].mean())
        _, mod_low, res_low = manip.apply_with_data(
            line_config, sample_data, severity=0.4
        )
        _, mod_high, res_high = manip.apply_with_data(
            line_config, sample_data, severity=0.8
        )
        shift_low = original_mean - float(mod_low["value"].mean())
        shift_high = original_mean - float(mod_high["value"].mean())
        assert shift_high >= shift_low

    def test_does_not_mutate_original_data(self, line_config, sample_data):
        manip = BaselineManipulator()
        original_values = sample_data["value"].copy()
        _, modified, result = manip.apply_with_data(
            line_config, sample_data, severity=0.6
        )
        # original sample_data should be unchanged
        pd.testing.assert_series_equal(sample_data["value"], original_values)
        # modified should differ
        assert not modified["value"].equals(original_values)

    def test_validate_requires_chart_type_in_applicable(self, sample_data):
        """BaselineManipulator is only applicable to bar/line/area charts."""
        pie_config = ChartConfig(chart_type="pie")
        pie_config.y_field = "value"
        manip = BaselineManipulator()
        assert manip.validate(pie_config, sample_data) is False

    def test_validate_ok_for_bar_chart(self, bar_config, sample_data):
        manip = BaselineManipulator()
        assert manip.validate(bar_config, sample_data) is True

    def test_severity_clamped_to_metadata_range(self, line_config, sample_data):
        """Severity 0.0 below min=0.4 should be clamped."""
        manip = BaselineManipulator()
        _, modified, result = manip.apply_with_data(
            line_config, sample_data, severity=0.0
        )
        assert result.severity_applied >= 0.4


# ========== Integration: manipulators registered in ManipulatorRegistry ==========


class TestDataManipulatorsRegistered:
    def test_cherry_picking_in_registry(self):
        from src.agents.red_agent.manipulators.registry import ManipulatorRegistry
        from src.data.misleader_types import MisleaderType

        m = ManipulatorRegistry.get(MisleaderType.CHERRY_PICKING)
        assert m is not None
        assert isinstance(m, CherryPickingManipulator)

    def test_outlier_hiding_in_registry(self):
        from src.agents.red_agent.manipulators.registry import ManipulatorRegistry
        from src.data.misleader_types import MisleaderType

        m = ManipulatorRegistry.get(MisleaderType.OUTLIER_HIDING)
        assert m is not None
        assert isinstance(m, OutlierHidingManipulator)

    def test_baseline_manipulation_in_registry(self):
        from src.agents.red_agent.manipulators.registry import ManipulatorRegistry
        from src.data.misleader_types import MisleaderType

        m = ManipulatorRegistry.get(MisleaderType.BASELINE_MANIPULATION)
        assert m is not None
        assert isinstance(m, BaselineManipulator)

    def test_registry_count_is_22(self):
        # v10B added BinningManipulator + AggregationDeceptionManipulator (+2 → 22)
        from src.agents.red_agent.manipulators.registry import ManipulatorRegistry

        assert ManipulatorRegistry.count() == 22


# ========== Integration: MisleadingChart carries modified data ==========


class TestMisleadingChartData:
    def test_misleading_chart_data_field_exists(self):
        """MisleadingChart dataclass has data field."""
        from src.agents.red_agent.agent import MisleadingChart, Severity
        from src.data.chart_config import ChartConfig
        from src.data.misleader_types import MisleaderType

        config = ChartConfig(chart_type="bar")
        chart = MisleadingChart(
            config=config,
            misleader_type=MisleaderType.CHERRY_PICKING,
            severity=Severity.MODERATE,
            manipulation_details={},
            original_config=config,
        )
        # Default should be None
        assert chart.data is None

    def test_misleading_chart_data_stored(self):
        """When data is provided, it is stored in the chart."""
        from src.agents.red_agent.agent import MisleadingChart, Severity
        from src.data.chart_config import ChartConfig
        from src.data.misleader_types import MisleaderType

        config = ChartConfig(chart_type="bar")
        df = pd.DataFrame({"value": [1, 2, 3]})
        chart = MisleadingChart(
            config=config,
            misleader_type=MisleaderType.CHERRY_PICKING,
            severity=Severity.MODERATE,
            manipulation_details={},
            original_config=config,
            data=df,
        )
        assert chart.data is not None
        assert len(chart.data) == 3
