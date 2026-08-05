"""
Tests for Red Agent Manipulators

Tests the manipulator implementations for Issue #5:
- Axis manipulation (6 types)
- Visual distortion (6 types)
- Design deception (5 types)
"""

import numpy as np
import pandas as pd
import pytest

from src.agents.red_agent.manipulators import (
    ManipulatorRegistry,
    get_manipulator,
    list_manipulators,
)
from src.agents.red_agent.manipulators.axis import (
    InvertedAxisManipulator,
    MissingAxisLabelsManipulator,
    TruncatedAxisManipulator,
)
from src.agents.red_agent.manipulators.design import (
    ChartTypeMismatchManipulator,
    ColorManipulationManipulator,
    FramingBiasManipulator,
    LegendManipulationManipulator,
)
from src.agents.red_agent.manipulators.visual import (
    AspectRatioManipulator,
    BubbleSizeScalingManipulator,
    ThreeDDistortionManipulator,
)
from src.data.chart_config import AxisConfig, ChartConfig, ColorConfig
from src.data.misleader_types import MisleaderType


# Test fixtures
@pytest.fixture
def sample_bar_data():
    """Sample data for bar charts."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"],
            "value": [85, 90, 92, 88, 95],
        }
    )


@pytest.fixture
def sample_line_data():
    """Sample data for line charts."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=12, freq="ME"),
            "value": [100, 105, 103, 110, 115, 112, 120, 125, 130, 128, 135, 140],
        }
    )


@pytest.fixture
def sample_scatter_data():
    """Sample data for scatter/bubble charts."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "x": np.random.randn(50),
            "y": np.random.randn(50),
            "size": np.random.randint(10, 100, 50),
            "category": np.random.choice(["A", "B", "C"], 50),
        }
    )


@pytest.fixture
def bar_chart_config():
    """Sample bar chart configuration."""
    return ChartConfig(
        chart_type="bar",
        title="Sales by Category",
        x_field="category",
        y_field="value",
        x_axis=AxisConfig(field="category"),
        y_axis=AxisConfig(field="value", min_value=0),
    )


@pytest.fixture
def line_chart_config():
    """Sample line chart configuration."""
    return ChartConfig(
        chart_type="line",
        title="Monthly Trend",
        x_field="date",
        y_field="value",
        x_axis=AxisConfig(field="date"),
        y_axis=AxisConfig(field="value"),
    )


@pytest.fixture
def pie_chart_config():
    """Sample pie chart configuration."""
    return ChartConfig(
        chart_type="pie",
        title="Market Share",
        x_field="category",
        y_field="value",
        color=ColorConfig(scheme="default"),
    )


# ===== Registry Tests =====


class TestManipulatorRegistry:
    """Tests for the manipulator registry."""

    def test_registry_has_manipulators(self):
        """Registry should have registered manipulators."""
        assert ManipulatorRegistry.count() > 0

    def test_list_manipulators(self):
        """Should list all registered manipulator types."""
        types = list_manipulators()
        assert len(types) >= 17  # We implemented 17 manipulators

    def test_get_manipulator_by_type(self):
        """Should get manipulator by type."""
        manipulator = get_manipulator(MisleaderType.TRUNCATED_AXIS)
        assert manipulator is not None
        assert manipulator.misleader_type == MisleaderType.TRUNCATED_AXIS

    def test_get_nonexistent_manipulator(self):
        """Should return None for types not in the registry."""
        # Use a type that is defined in the enum but has no registered manipulator.
        # CORRELATION_CAUSATION is in MisleaderType but not yet implemented.
        manipulator = get_manipulator(MisleaderType.CORRELATION_CAUSATION)
        assert manipulator is None

    def test_get_manipulators_for_chart_type(self):
        """Should filter manipulators by chart type."""
        bar_manipulators = ManipulatorRegistry.get_for_chart_type("bar")
        assert len(bar_manipulators) > 0

        # All should be applicable to bar charts
        for m in bar_manipulators:
            assert m.is_applicable_to_chart_type("bar")


# ===== Axis Manipulator Tests =====


class TestTruncatedAxisManipulator:
    """Tests for truncated axis manipulation."""

    def test_validate_applicable(self, bar_chart_config, sample_bar_data):
        """Should validate when data has positive minimum."""
        manipulator = TruncatedAxisManipulator()
        assert manipulator.validate(bar_chart_config, sample_bar_data)

    def test_validate_not_applicable_zero_min(self, bar_chart_config):
        """Should not validate when data includes zero."""
        data = pd.DataFrame({"category": ["A", "B"], "value": [0, 100]})
        manipulator = TruncatedAxisManipulator()
        assert not manipulator.validate(bar_chart_config, data)

    def test_apply_truncation(self, bar_chart_config, sample_bar_data):
        """Should apply axis truncation."""
        manipulator = TruncatedAxisManipulator()
        modified, result = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.7
        )

        assert result.success
        assert modified.y_axis.min_value > 0
        assert "exaggeration" in result.description.lower()

    def test_severity_affects_truncation(self, bar_chart_config, sample_bar_data):
        """Higher severity should mean more truncation."""
        manipulator = TruncatedAxisManipulator()

        _, result_low = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.3
        )
        _, result_high = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.9
        )

        # Higher severity should result in higher minimum (more truncation)
        assert (
            result_high.modified_values["y_axis_min"]
            > result_low.modified_values["y_axis_min"]
        )


class TestInvertedAxisManipulator:
    """Tests for inverted axis manipulation."""

    def test_apply_inversion(self, bar_chart_config, sample_bar_data):
        """Should invert Y-axis."""
        manipulator = InvertedAxisManipulator()
        modified, result = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.5
        )

        assert result.success
        assert modified.y_axis.reversed

    def test_high_severity_inverts_both(self, bar_chart_config, sample_bar_data):
        """High severity should invert both axes."""
        manipulator = InvertedAxisManipulator()
        modified, result = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.9
        )

        assert result.success
        assert modified.y_axis.reversed
        assert modified.x_axis.reversed


class TestMissingAxisLabelsManipulator:
    """Tests for missing axis labels manipulation."""

    def test_validate_not_pie(self, bar_chart_config, sample_bar_data):
        """Should validate for non-pie charts."""
        manipulator = MissingAxisLabelsManipulator()
        assert manipulator.validate(bar_chart_config, sample_bar_data)

    def test_validate_pie_not_applicable(self, pie_chart_config, sample_bar_data):
        """Should not validate for pie charts."""
        manipulator = MissingAxisLabelsManipulator()
        assert not manipulator.validate(pie_chart_config, sample_bar_data)

    def test_progressive_removal(self, bar_chart_config, sample_bar_data):
        """Should progressively remove labels based on severity.

        Note: MISSING_AXIS_LABELS has max_severity=0.5 in taxonomy,
        so severity is clamped. This is by design - hiding all labels
        would be too obvious a manipulation.
        """
        manipulator = MissingAxisLabelsManipulator()

        # Low severity (0.2) - just hide Y title
        modified_low, result_low = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.2
        )
        assert result_low.success
        assert not modified_low.y_axis.show_title
        assert modified_low.y_axis.show_labels  # Still showing at low severity

        # Medium severity (0.35) - hide both titles
        modified_med, result_med = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.35
        )
        assert result_med.success
        assert not modified_med.y_axis.show_title
        assert not modified_med.x_axis.show_title

        # Max severity for this type (0.5) - also removes tick format
        modified_high, result_high = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.9  # Will be clamped to 0.5
        )
        assert result_high.success
        # At max severity (0.5), tick format is removed
        assert modified_high.y_axis.tick_format == ""
        # But labels still show (would need severity >= 0.7)
        assert modified_high.y_axis.show_labels  # Still true because clamped to 0.5


# ===== Visual Manipulator Tests =====


class TestAspectRatioManipulator:
    """Tests for aspect ratio manipulation."""

    def test_apply_distortion(self, line_chart_config, sample_line_data):
        """Should distort aspect ratio."""
        manipulator = AspectRatioManipulator()
        original_ratio = line_chart_config.aspect_ratio

        modified, result = manipulator.apply(
            line_chart_config, sample_line_data, severity=0.7
        )

        assert result.success
        assert modified.aspect_ratio != original_ratio

    def test_line_chart_stretches_vertically(self, line_chart_config, sample_line_data):
        """Line charts should stretch vertically to exaggerate trends."""
        manipulator = AspectRatioManipulator()

        modified, _ = manipulator.apply(
            line_chart_config, sample_line_data, severity=0.5
        )

        # Smaller ratio = stretched vertically
        assert modified.aspect_ratio < line_chart_config.aspect_ratio


class TestThreeDDistortionManipulator:
    """Tests for 3D distortion manipulation."""

    def test_apply_3d_to_bar(self, bar_chart_config, sample_bar_data):
        """Should apply 3D effects to bar chart."""
        manipulator = ThreeDDistortionManipulator()
        modified, result = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.5
        )

        assert result.success
        assert modified.use_3d
        assert modified.tilt_angle > 0

    def test_apply_3d_to_pie(self, pie_chart_config, sample_bar_data):
        """Should apply 3D effects to pie chart."""
        manipulator = ThreeDDistortionManipulator()
        modified, result = manipulator.apply(
            pie_chart_config, sample_bar_data, severity=0.7
        )

        assert result.success
        assert modified.use_3d

    def test_not_applicable_to_line(self, line_chart_config, sample_line_data):
        """Should not apply to line charts."""
        manipulator = ThreeDDistortionManipulator()
        assert not manipulator.validate(line_chart_config, sample_line_data)


class TestBubbleSizeScalingManipulator:
    """Tests for bubble size scaling manipulation."""

    def test_validate_with_size_field(self, sample_scatter_data):
        """Should validate when size field exists."""
        config = ChartConfig(
            chart_type="bubble",
            x_field="x",
            y_field="y",
            size_field="size",
        )
        manipulator = BubbleSizeScalingManipulator()
        assert manipulator.validate(config, sample_scatter_data)

    def test_apply_radius_scaling(self, sample_scatter_data):
        """Should change to radius-based scaling."""
        config = ChartConfig(
            chart_type="bubble",
            x_field="x",
            y_field="y",
            size_field="size",
        )
        manipulator = BubbleSizeScalingManipulator()
        modified, result = manipulator.apply(config, sample_scatter_data, severity=0.6)

        assert result.success
        assert modified.options.get("bubble_scale") == "radius"


# ===== Design Manipulator Tests =====


class TestColorManipulationManipulator:
    """Tests for color manipulation."""

    def test_always_applicable(self, bar_chart_config, sample_bar_data):
        """Should always be applicable."""
        manipulator = ColorManipulationManipulator()
        assert manipulator.validate(bar_chart_config, sample_bar_data)

    def test_apply_changes_scheme(self, bar_chart_config, sample_bar_data):
        """Should change color scheme."""
        manipulator = ColorManipulationManipulator()
        modified, result = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=0.5
        )

        assert result.success
        assert modified.color.scheme != "default" or modified.color.range is not None


class TestFramingBiasManipulator:
    """Tests for framing bias manipulation."""

    def test_apply_biased_title(self, line_chart_config, sample_line_data):
        """Should apply biased framing to title."""
        manipulator = FramingBiasManipulator()
        original_title = line_chart_config.title

        modified, result = manipulator.apply(
            line_chart_config, sample_line_data, severity=0.7
        )

        assert result.success
        assert modified.title != original_title
        # High severity should have dramatic language
        assert any(
            word in modified.title.lower()
            for word in ["growth", "rise", "improvement", "breakthrough"]
        ) or any(
            word in modified.title.lower()
            for word in ["crisis", "decline", "collapse", "concerning"]
        )


class TestChartTypeMismatchManipulator:
    """Tests for chart type mismatch manipulation."""

    def test_change_line_to_pie(self, line_chart_config, sample_line_data):
        """Should change line to inappropriate pie chart."""
        manipulator = ChartTypeMismatchManipulator()
        modified, result = manipulator.apply(
            line_chart_config, sample_line_data, severity=0.5
        )

        assert result.success
        assert modified.chart_type in ["pie", "donut"]


class TestLegendManipulationManipulator:
    """Tests for legend manipulation."""

    def test_validate_needs_color_field(self, sample_bar_data):
        """Should validate when color field exists."""
        config = ChartConfig(
            chart_type="bar",
            x_field="category",
            y_field="value",
            color_field="category",
        )
        manipulator = LegendManipulationManipulator()
        assert manipulator.validate(config, sample_bar_data)

    def test_medium_severity_swaps_labels(self, sample_bar_data):
        """Medium severity should swap legend labels.

        Combo-vocab fix (2026-07-06): branch thresholds are rescaled to the
        taxonomy range [0.2, 0.6] so ALL four levers are reachable
        (previously hide/reposition sat above max_severity=0.6 as dead code):
        >=0.5 hide, >=0.4 reposition, >=0.3 swap, else similar colors.
        """
        config = ChartConfig(
            chart_type="bar",
            x_field="category",
            y_field="value",
            color_field="category",
        )
        manipulator = LegendManipulationManipulator()
        # severity in [0.3, 0.4) triggers label swap
        modified, result = manipulator.apply(config, sample_bar_data, severity=0.35)

        assert result.success
        assert modified.options.get("swap_legend_labels") is True

    def test_high_severity_hides_legend(self, sample_bar_data):
        """Top-of-range severity (>=0.5) hides the legend entirely —
        reachable now that thresholds are rescaled to the taxonomy cap."""
        config = ChartConfig(
            chart_type="bar",
            x_field="category",
            y_field="value",
            color_field="category",
        )
        manipulator = LegendManipulationManipulator()
        modified, result = manipulator.apply(config, sample_bar_data, severity=0.6)

        assert result.success
        assert modified.legend is not None
        assert modified.legend.show is False


# ===== Integration Tests =====


class TestManipulatorIntegration:
    """Integration tests for manipulators with RedAgent."""

    def test_manipulator_result_serialization(self, bar_chart_config, sample_bar_data):
        """Manipulation results should be serializable."""
        manipulator = TruncatedAxisManipulator()
        _, result = manipulator.apply(bar_chart_config, sample_bar_data, severity=0.5)

        # Should convert to dict without error
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert "misleader_type" in result_dict
        assert "severity_applied" in result_dict

    def test_multiple_manipulators_same_config(self, bar_chart_config, sample_bar_data):
        """Multiple manipulators should work on same config."""
        # Apply truncation first
        trunc = TruncatedAxisManipulator()
        modified1, _ = trunc.apply(bar_chart_config, sample_bar_data, severity=0.5)

        # Then apply color manipulation
        color = ColorManipulationManipulator()
        modified2, result = color.apply(modified1, sample_bar_data, severity=0.5)

        assert result.success
        # Both modifications should be present
        assert modified2.y_axis.min_value > 0  # From truncation
        assert modified2.color.scheme != "default"  # From color manipulation

    def test_severity_clamping(self, bar_chart_config, sample_bar_data):
        """Severity should be clamped to valid range."""
        manipulator = TruncatedAxisManipulator()

        # Try with out-of-range severity
        _, result_low = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=-0.5
        )
        _, result_high = manipulator.apply(
            bar_chart_config, sample_bar_data, severity=1.5
        )

        # Should clamp to valid range
        assert 0 <= result_low.severity_applied <= 1
        assert 0 <= result_high.severity_applied <= 1
