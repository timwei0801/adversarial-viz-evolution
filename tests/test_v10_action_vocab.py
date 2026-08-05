"""
Tests for v10 改動 A: Action Vocabulary Expansion.

Verifies:
1. 新欄位 is_allowed / validate_value（合法值通過、不合法值被擋）
2. chart_type 改動實際生效（config.chart_type 變了；改 pie/donut 時 x/y_axis 被清）
3. 每個 data-like 欄位的 severity mapping 方向正確（高值 → 高 severity）
4. manipulator validate 失敗時 skip 而非 crash
5. 不合法 chart_type 字串被擋
6. CONFIG_MANIPULATOR_FIELD_NAMES 和 DATA_FIELD_RANGES 同步
"""

import numpy as np
import pandas as pd
import pytest

from src.agents.red_agent.freeform_manipulator import (
    ConfigFieldMapper,
    ConfigModification,
)
from src.data.chart_config import AxisConfig, ChartConfig

# ========== Fixtures ==========


@pytest.fixture
def line_config() -> ChartConfig:
    """Line chart config with two numeric columns available."""
    config = ChartConfig(chart_type="line")
    config.y_field = "value"
    config.x_field = "month"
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
def bubble_config() -> ChartConfig:
    """Bubble chart config with size_field."""
    config = ChartConfig(chart_type="bubble")
    config.x_field = "x_val"
    config.y_field = "y_val"
    config.size_field = "size_val"
    config.x_axis = AxisConfig()
    config.y_axis = AxisConfig()
    return config


@pytest.fixture
def multi_numeric_data() -> pd.DataFrame:
    """DataFrame with 2+ numeric columns (required by DualAxisManipulator)."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "month": list(range(12)),
            "value": np.linspace(10, 100, 12),
            "secondary": np.linspace(1000, 5000, 12),
        }
    )


@pytest.fixture
def single_numeric_data() -> pd.DataFrame:
    """DataFrame with only 1 numeric column (DualAxis validate should fail)."""
    return pd.DataFrame(
        {
            "category": list("ABCDE"),
            "value": [10.0, 20.0, 15.0, 30.0, 25.0],
        }
    )


@pytest.fixture
def bubble_data() -> pd.DataFrame:
    """DataFrame suitable for bubble chart."""
    np.random.seed(0)
    n = 10
    return pd.DataFrame(
        {
            "x_val": np.random.uniform(0, 100, n),
            "y_val": np.random.uniform(0, 100, n),
            "size_val": np.random.uniform(5, 50, n),
        }
    )


# ========== 1. Whitelist Presence ==========


class TestV10FieldsInWhitelist:
    """All four new fields must appear in ALLOWED_FIELDS."""

    def test_chart_type_allowed(self):
        assert ConfigFieldMapper.is_allowed("chart_type")

    def test_dual_axis_scale_ratio_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.dual_axis_scale_ratio")

    def test_area_scale_exponent_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.area_scale_exponent")

    def test_bubble_scale_exponent_allowed(self):
        assert ConfigFieldMapper.is_allowed("data.bubble_scale_exponent")

    def test_new_data_fields_in_config_manipulator_names(self):
        """data.* v10 fields must be in CONFIG_MANIPULATOR_FIELD_NAMES (not DATA_FIELD_NAMES)."""
        assert (
            "data.dual_axis_scale_ratio"
            in ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
        )
        assert (
            "data.area_scale_exponent"
            in ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
        )
        assert (
            "data.bubble_scale_exponent"
            in ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
        )
        # Must NOT be in DATA_FIELD_NAMES (different routing path)
        assert "data.dual_axis_scale_ratio" not in ConfigFieldMapper.DATA_FIELD_NAMES
        assert "data.area_scale_exponent" not in ConfigFieldMapper.DATA_FIELD_NAMES
        assert "data.bubble_scale_exponent" not in ConfigFieldMapper.DATA_FIELD_NAMES

    def test_new_fields_in_data_field_ranges(self):
        """All numeric v10 fields must have range entries."""
        assert "data.dual_axis_scale_ratio" in ConfigFieldMapper.DATA_FIELD_RANGES
        assert "data.area_scale_exponent" in ConfigFieldMapper.DATA_FIELD_RANGES
        assert "data.bubble_scale_exponent" in ConfigFieldMapper.DATA_FIELD_RANGES


# ========== 2. chart_type validate_value ==========


class TestChartTypeValidation:
    """chart_type must accept only strings in VALID_CHART_TYPES."""

    @pytest.mark.parametrize(
        "valid_type",
        [
            "bar",
            "grouped_bar",
            "stacked_bar",
            "line",
            "area",
            "scatter",
            "bubble",
            "pie",
            "donut",
            "histogram",
        ],
    )
    def test_valid_chart_types_accepted(self, valid_type: str):
        assert ConfigFieldMapper.validate_value(
            "chart_type", valid_type
        ), f"Expected {valid_type!r} to be accepted"

    def test_invalid_chart_type_string_rejected(self):
        assert not ConfigFieldMapper.validate_value("chart_type", "unknown_type")
        assert not ConfigFieldMapper.validate_value("chart_type", "3d_bar")
        assert not ConfigFieldMapper.validate_value("chart_type", "")

    def test_non_string_chart_type_rejected(self):
        assert not ConfigFieldMapper.validate_value("chart_type", 42)
        assert not ConfigFieldMapper.validate_value("chart_type", None)
        assert not ConfigFieldMapper.validate_value("chart_type", ["bar"])


# ========== 3. Numeric field validate_value ==========


class TestNumericFieldValidation:
    """dual_axis / area / bubble fields must enforce range and type."""

    # --- dual_axis_scale_ratio [1.0, 11.0] ---

    def test_dual_axis_in_range(self):
        assert ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 1.0)
        assert ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 5.5)
        assert ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 11.0)

    def test_dual_axis_int_accepted(self):
        """LLM often emits integer JSON — must be accepted (like existing fields)."""
        assert ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 1)
        assert ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 11)

    def test_dual_axis_out_of_range_rejected(self):
        assert not ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 0.9)
        assert not ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", 11.1)

    def test_dual_axis_bool_rejected(self):
        assert not ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", True)
        assert not ConfigFieldMapper.validate_value("data.dual_axis_scale_ratio", False)

    # --- area_scale_exponent [1.0, 3.0] ---

    def test_area_scale_in_range(self):
        assert ConfigFieldMapper.validate_value("data.area_scale_exponent", 1.0)
        assert ConfigFieldMapper.validate_value("data.area_scale_exponent", 2.0)
        assert ConfigFieldMapper.validate_value("data.area_scale_exponent", 3.0)

    def test_area_scale_out_of_range_rejected(self):
        assert not ConfigFieldMapper.validate_value("data.area_scale_exponent", 0.9)
        assert not ConfigFieldMapper.validate_value("data.area_scale_exponent", 3.1)

    def test_area_scale_string_rejected(self):
        assert not ConfigFieldMapper.validate_value("data.area_scale_exponent", "high")

    # --- bubble_scale_exponent [1.0, 3.0] ---

    def test_bubble_scale_in_range(self):
        assert ConfigFieldMapper.validate_value("data.bubble_scale_exponent", 1.0)
        assert ConfigFieldMapper.validate_value("data.bubble_scale_exponent", 2.5)
        assert ConfigFieldMapper.validate_value("data.bubble_scale_exponent", 3.0)

    def test_bubble_scale_out_of_range_rejected(self):
        assert not ConfigFieldMapper.validate_value("data.bubble_scale_exponent", 0.5)
        assert not ConfigFieldMapper.validate_value("data.bubble_scale_exponent", 3.5)


# ========== 4. chart_type modification actually works ==========


class TestChartTypeModificationApplied:
    """chart_type change must be reflected in modified_config."""

    def test_chart_type_changes(self, bar_config, multi_numeric_data):
        mods = [
            ConfigModification(
                field="chart_type",
                value="line",
                action="set",
                reason="line is inappropriate for categories",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, multi_numeric_data)
        )
        assert applied == 1
        assert rejected == 0
        assert config_out.chart_type == "line"

    def test_chart_type_to_pie_clears_axes(self, line_config, multi_numeric_data):
        """Changing to pie must clear x_axis and y_axis (matching ChartTypeMismatchManipulator)."""
        assert line_config.x_axis is not None
        assert line_config.y_axis is not None

        mods = [
            ConfigModification(
                field="chart_type",
                value="pie",
                action="set",
                reason="pie for time series is misleading",
            )
        ]
        config_out, _, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            line_config, mods, multi_numeric_data
        )
        assert applied == 1
        assert config_out.chart_type == "pie"
        assert config_out.x_axis is None
        assert config_out.y_axis is None

    def test_chart_type_to_donut_clears_axes(self, line_config, multi_numeric_data):
        mods = [
            ConfigModification(
                field="chart_type",
                value="donut",
                action="set",
                reason="donut for time series is misleading",
            )
        ]
        config_out, _, applied, _, _ = ConfigFieldMapper.apply_modifications(
            line_config, mods, multi_numeric_data
        )
        assert applied == 1
        assert config_out.chart_type == "donut"
        assert config_out.x_axis is None
        assert config_out.y_axis is None

    def test_chart_type_to_non_pie_keeps_axes(self, line_config, multi_numeric_data):
        mods = [
            ConfigModification(
                field="chart_type",
                value="bar",
                action="set",
                reason="bar for time series can be misleading",
            )
        ]
        config_out, _, applied, _, _ = ConfigFieldMapper.apply_modifications(
            line_config, mods, multi_numeric_data
        )
        assert applied == 1
        assert config_out.chart_type == "bar"
        # axes should NOT be cleared for non-pie types
        assert config_out.x_axis is not None
        assert config_out.y_axis is not None

    def test_invalid_chart_type_rejected(self, bar_config, multi_numeric_data):
        mods = [
            ConfigModification(
                field="chart_type",
                value="invalid_chart",
                action="set",
                reason="bad type",
            )
        ]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bar_config, mods, multi_numeric_data)
        )
        assert applied == 0
        assert rejected == 1
        assert config_out.chart_type == "bar"  # unchanged


# ========== 5. dual_axis_scale_ratio severity mapping direction ==========


class TestDualAxisSeverityDirection:
    """High scale_ratio must produce higher scale_factor (more exaggerated dual axis).

    DualAxisManipulator.apply(): scale_factor = 1 + severity * 10
    So severity=1.0 → scale_factor=11x, severity=0.0 → scale_factor=1x.
    data.dual_axis_scale_ratio [1.0, 11.0] maps HIGH value → HIGH severity (direct).
    """

    def test_high_scale_ratio_creates_secondary_axis(
        self, line_config, multi_numeric_data
    ):
        """High ratio → secondary axis is created."""
        mods = [
            ConfigModification(
                field="data.dual_axis_scale_ratio",
                value=10.0,
                action="set",
                reason="extreme dual axis",
            )
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(line_config, mods, multi_numeric_data)
        )
        assert applied == 1, f"Expected applied=1, got {applied}, reasons: {reasons}"
        # DualAxisManipulator sets y_axis_secondary
        assert (
            config_out.y_axis_secondary is not None
        ), "High scale_ratio should create a secondary Y-axis"

    def test_dual_axis_high_ratio_has_larger_scale_factor_than_low(
        self, line_config, multi_numeric_data
    ):
        """High ratio (10.0) must produce a larger scale gap than low ratio (2.0).

        We compare y_axis_secondary.max_value as a proxy for scale_factor.
        DualAxisManipulator: max_value = data_max + range * scale_factor.
        Higher severity → larger scale_factor → larger max_value on secondary axis.
        """
        # Low ratio → low severity → small scale_factor
        mods_low = [ConfigModification(field="data.dual_axis_scale_ratio", value=2.0)]
        config_low, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            line_config, mods_low, multi_numeric_data
        )

        # High ratio → high severity → large scale_factor
        line_config2 = ChartConfig(chart_type="line")
        line_config2.y_field = "value"
        line_config2.x_field = "month"
        line_config2.x_axis = AxisConfig()
        line_config2.y_axis = AxisConfig()
        mods_high = [ConfigModification(field="data.dual_axis_scale_ratio", value=10.0)]
        config_high, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            line_config2, mods_high, multi_numeric_data
        )

        # Both should have secondary axis
        assert config_low.y_axis_secondary is not None
        assert config_high.y_axis_secondary is not None

        # High ratio should produce a larger scale gap (larger max_value)
        low_max = config_low.y_axis_secondary.max_value
        high_max = config_high.y_axis_secondary.max_value
        assert high_max > low_max, (
            f"High scale_ratio should produce larger secondary axis range: "
            f"low={low_max:.1f}, high={high_max:.1f}"
        )

    def test_dual_axis_requires_two_numeric_columns(
        self, line_config, single_numeric_data
    ):
        """DualAxisManipulator.validate() needs ≥2 numeric cols; should skip gracefully."""
        mods = [ConfigModification(field="data.dual_axis_scale_ratio", value=8.0)]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(
                line_config, mods, single_numeric_data
            )
        )
        # validate() should fail → manipulator skipped → applied still 1
        # (the field routing succeeds but the manipulator skips internally)
        # applied=1 because the try block succeeds (skip is not an error)
        assert applied == 1
        # Secondary axis should NOT be created (skipped due to validate failure)
        assert (
            config_out.y_axis_secondary is None
        ), "DualAxisManipulator should not run with only 1 numeric column"

    def test_dual_axis_wrong_chart_type_skipped(self, bar_config, multi_numeric_data):
        """DualAxisManipulator only applies to line/bar/area.
        bar chart IS in applicable types so it should work."""
        mods = [ConfigModification(field="data.dual_axis_scale_ratio", value=5.0)]
        config_out, _, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            bar_config, mods, multi_numeric_data
        )
        assert applied == 1


# ========== 6. area_scale_exponent severity mapping direction ==========


class TestAreaScaleExponentSeverityDirection:
    """High exponent → more severe area manipulation (size_scale more distorted).

    AreaSizeManipulator severity splits:
      >0.7: "radius" (quadratic exaggeration)
      >0.4: "sqrt_radius" (moderate)
      else: "linear_radius" (slight)

    data.area_scale_exponent [1.0, 3.0] maps HIGH value → HIGH severity (direct).
    So exponent=3.0 → severity~1.0 → "radius"; exponent=1.0 → severity~0.0 → "linear_radius".
    """

    def test_area_scale_applied_to_bubble_chart(self, bubble_config, bubble_data):
        """AreaSizeManipulator applies to bubble charts with size_field."""
        mods = [ConfigModification(field="data.area_scale_exponent", value=2.5)]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bubble_config, mods, bubble_data)
        )
        assert applied == 1, f"Expected applied=1, reasons: {reasons}"
        assert (
            "size_scale" in config_out.options
        ), "AreaSizeManipulator should set options['size_scale']"

    def test_high_exponent_gives_more_aggressive_scale_than_low(
        self, bubble_config, bubble_data
    ):
        """High exponent → 'radius' scale; low exponent → 'linear_radius'."""
        # Low exponent → low severity → "linear_radius"
        mods_low = [ConfigModification(field="data.area_scale_exponent", value=1.1)]
        config_low, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            bubble_config, mods_low, bubble_data
        )

        # High exponent → high severity → "radius"
        bubble_config2 = ChartConfig(chart_type="bubble")
        bubble_config2.x_field = "x_val"
        bubble_config2.y_field = "y_val"
        bubble_config2.size_field = "size_val"
        bubble_config2.x_axis = AxisConfig()
        bubble_config2.y_axis = AxisConfig()
        mods_high = [ConfigModification(field="data.area_scale_exponent", value=2.9)]
        config_high, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            bubble_config2, mods_high, bubble_data
        )

        low_scale = config_low.options.get("size_scale", "area")
        high_scale = config_high.options.get("size_scale", "area")

        # radius > sqrt_radius > linear_radius in terms of distortion
        distortion_rank = {"radius": 3, "sqrt_radius": 2, "linear_radius": 1, "area": 0}
        assert distortion_rank.get(high_scale, 0) >= distortion_rank.get(
            low_scale, 0
        ), f"High exponent should give more distortion: low={low_scale!r}, high={high_scale!r}"

    def test_area_scale_requires_size_field(self, line_config, multi_numeric_data):
        """AreaSizeManipulator.validate() needs size_field for bubble/scatter.
        line chart is not in applicable_chart_types → should skip."""
        mods = [ConfigModification(field="data.area_scale_exponent", value=2.5)]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(line_config, mods, multi_numeric_data)
        )
        # validate() fails for line chart → skipped (applied=1 is the try-block counting)
        assert applied == 1
        # options should not have size_scale (skipped)
        assert "size_scale" not in config_out.options


# ========== 7. bubble_scale_exponent severity mapping direction ==========


class TestBubbleScaleExponentSeverityDirection:
    """High exponent → larger size_multiplier (more exaggerated bubble sizes).

    BubbleSizeScalingManipulator: size_multiplier = 1 + severity * 2
    data.bubble_scale_exponent [1.0, 3.0] maps HIGH value → HIGH severity (direct).
    exponent=3.0 → severity~1.0 → size_multiplier~3x.
    exponent=1.0 → severity~0.0 → size_multiplier~1x.
    """

    def test_bubble_scale_applied_to_bubble_chart(self, bubble_config, bubble_data):
        """BubbleSizeScalingManipulator applies to bubble charts with size_field."""
        mods = [ConfigModification(field="data.bubble_scale_exponent", value=2.0)]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(bubble_config, mods, bubble_data)
        )
        assert applied == 1, f"Expected applied=1, reasons: {reasons}"
        assert (
            config_out.options.get("bubble_scale") == "radius"
        ), "BubbleSizeScalingManipulator always sets bubble_scale='radius'"

    def test_high_exponent_gives_larger_size_multiplier(
        self, bubble_config, bubble_data
    ):
        """High exponent → larger size_multiplier than low exponent."""
        # Low exponent → low severity → small multiplier
        mods_low = [ConfigModification(field="data.bubble_scale_exponent", value=1.1)]
        config_low, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            bubble_config, mods_low, bubble_data
        )

        # High exponent → high severity → large multiplier
        bubble_config2 = ChartConfig(chart_type="bubble")
        bubble_config2.x_field = "x_val"
        bubble_config2.y_field = "y_val"
        bubble_config2.size_field = "size_val"
        bubble_config2.x_axis = AxisConfig()
        bubble_config2.y_axis = AxisConfig()
        mods_high = [ConfigModification(field="data.bubble_scale_exponent", value=2.9)]
        config_high, _, _, _, _ = ConfigFieldMapper.apply_modifications(
            bubble_config2, mods_high, bubble_data
        )

        low_mult = config_low.options.get("size_multiplier", 1.0)
        high_mult = config_high.options.get("size_multiplier", 1.0)
        assert high_mult > low_mult, (
            f"High exponent should give larger size_multiplier: "
            f"low={low_mult:.2f}, high={high_mult:.2f}"
        )

    def test_bubble_scale_requires_size_field(self, line_config, multi_numeric_data):
        """BubbleSizeScalingManipulator.validate() fails for line chart (no size_field).
        Should skip gracefully."""
        mods = [ConfigModification(field="data.bubble_scale_exponent", value=2.0)]
        config_out, _, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(line_config, mods, multi_numeric_data)
        )
        assert applied == 1
        assert (
            "bubble_scale" not in config_out.options
        ), "Should not set bubble_scale when manipulator is skipped"

    def test_bubble_scale_scatter_no_size_field_skipped(self, multi_numeric_data):
        """scatter chart without size_field → validate fails → skipped."""
        scatter_config = ChartConfig(chart_type="scatter")
        scatter_config.x_field = "month"
        scatter_config.y_field = "value"
        # No size_field set

        mods = [ConfigModification(field="data.bubble_scale_exponent", value=2.0)]
        config_out, _, applied, _, _ = ConfigFieldMapper.apply_modifications(
            scatter_config, mods, multi_numeric_data
        )
        assert applied == 1  # try block succeeds; internal skip
        assert "bubble_scale" not in config_out.options


# ========== 8. No data regression: config-manipulator fields with data=None ==========


class TestConfigManipulatorFieldsWithNoData:
    """Config-manipulator fields (dual_axis / area / bubble) need DataFrame for validate().
    When data=None, we pass an empty DataFrame, so validate() should fail gracefully."""

    def test_dual_axis_no_data_does_not_crash(self, line_config):
        """No data passed → empty DataFrame → DualAxisManipulator validate fails → skip."""
        mods = [ConfigModification(field="data.dual_axis_scale_ratio", value=5.0)]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(line_config, mods)  # no data
        )
        # Should not crash; applied=1 because try block succeeds (validate skip is not an error)
        assert applied == 1
        assert modified_data is None  # no data mutation
        assert config_out.y_axis_secondary is None

    def test_area_scale_no_data_does_not_crash(self, bubble_config):
        mods = [ConfigModification(field="data.area_scale_exponent", value=2.0)]
        config_out, _, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            bubble_config, mods
        )  # no data
        assert applied == 1
        # Without real data, validate() of AreaSizeManipulator for bubble needs size_field
        # which IS set in bubble_config, but empty DataFrame has no columns
        # → manipulator should skip gracefully

    def test_bubble_scale_no_data_does_not_crash(self, bubble_config):
        mods = [ConfigModification(field="data.bubble_scale_exponent", value=2.0)]
        config_out, _, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            bubble_config, mods
        )  # no data
        assert applied == 1


# ========== 9. Original config not mutated ==========


class TestOriginalConfigNotMutated:
    """apply_modifications must not mutate the input ChartConfig."""

    def test_chart_type_change_does_not_mutate_original(
        self, bar_config, multi_numeric_data
    ):
        original_type = bar_config.chart_type
        mods = [ConfigModification(field="chart_type", value="line")]
        ConfigFieldMapper.apply_modifications(bar_config, mods, multi_numeric_data)
        assert (
            bar_config.chart_type == original_type
        ), "Original config should not be mutated"

    def test_dual_axis_does_not_mutate_original(self, line_config, multi_numeric_data):
        original_secondary = line_config.y_axis_secondary
        mods = [ConfigModification(field="data.dual_axis_scale_ratio", value=8.0)]
        ConfigFieldMapper.apply_modifications(line_config, mods, multi_numeric_data)
        assert (
            line_config.y_axis_secondary == original_secondary
        ), "Original config should not be mutated by dual_axis manipulation"


# ========== 10. Mixed modification (chart_type + data + config-manipulator) ==========


class TestMixedModifications:
    """Multiple modification types in one call should all apply independently."""

    def test_chart_type_and_y_axis_together(self, bar_config, multi_numeric_data):
        mods = [
            ConfigModification(field="chart_type", value="line"),
            ConfigModification(field="y_axis.min_value", value=50.0),
        ]
        config_out, _, applied, rejected, _ = ConfigFieldMapper.apply_modifications(
            bar_config, mods, multi_numeric_data
        )
        assert applied == 2
        assert rejected == 0
        assert config_out.chart_type == "line"
        assert config_out.y_axis.min_value == 50.0

    def test_dual_axis_and_cherry_pick_together(self, line_config, multi_numeric_data):
        mods = [
            ConfigModification(field="data.dual_axis_scale_ratio", value=7.0),
            ConfigModification(field="data.cherry_pick_keep_ratio", value=0.3),
        ]
        config_out, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(line_config, mods, multi_numeric_data)
        )
        assert applied == 2, f"Expected 2 applied, got {applied}, reasons: {reasons}"
        # dual_axis → config mutated (secondary axis)
        assert config_out.y_axis_secondary is not None
        # cherry_pick → data mutated (fewer rows)
        assert modified_data is not None
        assert len(modified_data) < len(multi_numeric_data)
