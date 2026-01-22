"""
Blue Agent Configuration Analysis Tests

測試 Blue Agent 的配置分析功能 (RuleBasedChecker)。
"""

from PIL import Image

from src.agents.blue_agent import BlueAgent, BlueAgentConfig, DetectionMode
from src.data.chart_config import (
    AxisConfig,
    ChartConfig,
    ColorConfig,
    DataDomain,
    ScaleType,
)
from src.data.misleader_types import MisleaderType

# ========== Test RuleBasedChecker ==========


class TestRuleBasedCheckerAxisConfig:
    """Test axis configuration checks."""

    def test_truncated_axis_bar_chart(self):
        """Test detection of truncated axis in bar chart."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=50, max_value=100),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect truncated axis
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) > 0
        assert truncated_issues[0].severity > 0
        assert truncated_issues[0].confidence > 0.8

    def test_no_truncated_axis_bar_chart_starting_at_zero(self):
        """Test that bar chart starting at 0 is not flagged."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=0, max_value=100),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should NOT detect truncated axis
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) == 0

    def test_truncated_axis_allowed_for_stock_line_chart(self):
        """Test that stock line charts are allowed to have non-zero min.

        After Issue #26, truncated axis detection considers context:
        - Stock and temperature line charts: NOT misleading (convention)
        - General line charts: Still misleading (default behavior)
        """
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=50, max_value=100),
            data_domain=DataDomain.STOCK,  # Stock data - truncation is conventional
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should NOT detect truncated axis for stock line chart
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) == 0

    def test_truncated_axis_detected_for_general_line_chart(self):
        """Test that general line charts with non-zero min ARE detected.

        After Issue #26, general line charts still flag truncated axis.
        """
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=50, max_value=100),
            data_domain=DataDomain.GENERAL,  # General data - truncation is misleading
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # SHOULD detect truncated axis for general line chart
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) > 0

    def test_inverted_y_axis(self):
        """Test detection of inverted Y-axis."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(reversed=True),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect inverted axis
        inverted_issues = [
            i for i in issues if i.issue_type == MisleaderType.INVERTED_AXIS
        ]
        assert len(inverted_issues) > 0
        assert inverted_issues[0].severity >= 0.5
        assert "y-axis" in inverted_issues[0].location.lower()

    def test_inverted_x_axis(self):
        """Test detection of inverted X-axis."""
        config = ChartConfig(
            chart_type="line",
            x_axis=AxisConfig(reversed=True),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect inverted axis
        inverted_issues = [
            i for i in issues if i.issue_type == MisleaderType.INVERTED_AXIS
        ]
        assert len(inverted_issues) > 0
        assert "x-axis" in inverted_issues[0].location.lower()

    def test_non_linear_scale_log(self):
        """Test detection of logarithmic scale."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(scale_type=ScaleType.LOG),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect non-linear scale
        scale_issues = [
            i for i in issues if i.issue_type == MisleaderType.NON_LINEAR_SCALE
        ]
        assert len(scale_issues) > 0
        assert "log" in scale_issues[0].description.lower()

    def test_missing_axis_labels(self):
        """Test detection of missing axis labels."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(show_labels=False),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect missing labels
        label_issues = [
            i for i in issues if i.issue_type == MisleaderType.MISSING_AXIS_LABELS
        ]
        assert len(label_issues) > 0


class TestRuleBasedCheckerDualAxis:
    """Test dual axis checks."""

    def test_dual_axis_different_scale_types(self):
        """Test detection of dual axis with different scale types."""
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(scale_type=ScaleType.LINEAR),
            y_axis_secondary=AxisConfig(scale_type=ScaleType.LOG),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect dual axis manipulation
        dual_issues = [
            i for i in issues if i.issue_type == MisleaderType.DUAL_AXIS_MANIPULATION
        ]
        assert len(dual_issues) > 0
        assert "different scale types" in dual_issues[0].description.lower()

    def test_dual_axis_vastly_different_ranges(self):
        """Test detection of dual axis with manipulated ranges."""
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=0, max_value=100),
            y_axis_secondary=AxisConfig(
                min_value=0, max_value=100000
            ),  # 1000x difference
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect dual axis manipulation
        dual_issues = [
            i for i in issues if i.issue_type == MisleaderType.DUAL_AXIS_MANIPULATION
        ]
        assert len(dual_issues) > 0

    def test_no_dual_axis_issue_when_no_secondary(self):
        """Test that single axis charts are not flagged."""
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=0, max_value=100),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should NOT detect dual axis manipulation
        dual_issues = [
            i for i in issues if i.issue_type == MisleaderType.DUAL_AXIS_MANIPULATION
        ]
        assert len(dual_issues) == 0


class TestRuleBasedCheckerAspectRatio:
    """Test aspect ratio checks."""

    def test_extreme_aspect_ratio_very_wide(self):
        """Test detection of very wide aspect ratio."""
        config = ChartConfig(
            chart_type="line",
            aspect_ratio=5.0,  # Very wide
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect aspect ratio distortion
        ratio_issues = [
            i for i in issues if i.issue_type == MisleaderType.ASPECT_RATIO_DISTORTION
        ]
        assert len(ratio_issues) > 0
        assert ratio_issues[0].severity > 0.5

    def test_extreme_aspect_ratio_very_tall(self):
        """Test detection of very tall aspect ratio."""
        config = ChartConfig(
            chart_type="bar",
            aspect_ratio=0.2,  # Very tall
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect aspect ratio distortion
        ratio_issues = [
            i for i in issues if i.issue_type == MisleaderType.ASPECT_RATIO_DISTORTION
        ]
        assert len(ratio_issues) > 0
        assert ratio_issues[0].severity > 0.5

    def test_moderate_aspect_ratio_flagged(self):
        """Test that moderate distortion is flagged with lower severity."""
        config = ChartConfig(
            chart_type="line",
            aspect_ratio=2.7,  # Moderate distortion
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect with moderate severity
        ratio_issues = [
            i for i in issues if i.issue_type == MisleaderType.ASPECT_RATIO_DISTORTION
        ]
        assert len(ratio_issues) > 0
        assert 0.3 <= ratio_issues[0].severity <= 0.7

    def test_normal_aspect_ratio_not_flagged(self):
        """Test that normal aspect ratios are not flagged."""
        config = ChartConfig(
            chart_type="bar",
            aspect_ratio=1.5,  # Normal ratio
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should NOT detect aspect ratio distortion
        ratio_issues = [
            i for i in issues if i.issue_type == MisleaderType.ASPECT_RATIO_DISTORTION
        ]
        assert len(ratio_issues) == 0


class TestRuleBasedChecker3DSettings:
    """Test 3D settings checks."""

    def test_3d_enabled_pie_chart(self):
        """Test detection of 3D in pie chart."""
        config = ChartConfig(
            chart_type="pie",
            use_3d=True,
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect 3D distortion
        three_d_issues = [
            i for i in issues if i.issue_type == MisleaderType.THREE_D_DISTORTION
        ]
        assert len(three_d_issues) > 0
        assert three_d_issues[0].severity >= 0.5

    def test_3d_with_tilt_angle(self):
        """Test that tilt angle increases severity."""
        config = ChartConfig(
            chart_type="bar",
            use_3d=True,
            tilt_angle=30,
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect 3D distortion with higher severity
        three_d_issues = [
            i for i in issues if i.issue_type == MisleaderType.THREE_D_DISTORTION
        ]
        assert len(three_d_issues) > 0
        assert three_d_issues[0].severity >= 0.6

    def test_no_3d_not_flagged(self):
        """Test that 2D charts are not flagged."""
        config = ChartConfig(
            chart_type="bar",
            use_3d=False,
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should NOT detect 3D distortion
        three_d_issues = [
            i for i in issues if i.issue_type == MisleaderType.THREE_D_DISTORTION
        ]
        assert len(three_d_issues) == 0


class TestRuleBasedCheckerColorConfig:
    """Test color configuration checks."""

    def test_rainbow_color_scheme(self):
        """Test detection of rainbow color scheme."""
        config = ChartConfig(
            chart_type="heatmap",
            color=ColorConfig(scheme="rainbow"),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect color manipulation
        color_issues = [
            i for i in issues if i.issue_type == MisleaderType.COLOR_MANIPULATION
        ]
        assert len(color_issues) > 0
        assert "rainbow" in color_issues[0].description.lower()

    def test_red_primary_color(self):
        """Test detection of semantically loaded red color."""
        config = ChartConfig(
            chart_type="bar",
            color=ColorConfig(primary_color="red"),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect color manipulation
        color_issues = [
            i for i in issues if i.issue_type == MisleaderType.COLOR_MANIPULATION
        ]
        assert len(color_issues) > 0
        assert "red" in color_issues[0].description.lower()


class TestRuleBasedCheckerChartTypeFit:
    """Test chart type appropriateness checks."""

    def test_pie_chart_for_time_series(self):
        """Test detection of pie chart used for time series."""
        config = ChartConfig(
            chart_type="pie",
            x_axis=AxisConfig(scale_type=ScaleType.TIME),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect chart type mismatch
        mismatch_issues = [
            i for i in issues if i.issue_type == MisleaderType.CHART_TYPE_MISMATCH
        ]
        assert len(mismatch_issues) > 0
        assert "time-series" in mismatch_issues[0].description.lower()

    def test_line_chart_for_categorical_data(self):
        """Test detection of line chart for categorical data."""
        config = ChartConfig(
            chart_type="line",
            x_axis=AxisConfig(scale_type=ScaleType.CATEGORICAL),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should detect chart type mismatch
        mismatch_issues = [
            i for i in issues if i.issue_type == MisleaderType.CHART_TYPE_MISMATCH
        ]
        assert len(mismatch_issues) > 0
        assert "categorical" in mismatch_issues[0].description.lower()


# ========== Integration Tests ==========


class TestConfigAnalysisIntegration:
    """Integration tests for config analysis."""

    def test_config_analysis_with_multiple_issues(self):
        """Test that multiple issues are detected."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=50, reversed=True),  # Truncated AND inverted
            aspect_ratio=4.0,  # Distorted
            use_3d=True,  # 3D effect
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))

        # Create a dummy image for detection
        dummy_image = Image.new("RGB", (100, 100), color="white")

        # Use CONFIG_AWARE mode
        result = agent.detect(dummy_image, config, mode=DetectionMode.CONFIG_AWARE)

        # Should detect multiple issues
        assert result.is_misleading
        assert len(result.issues) >= 3  # At least truncated, inverted, aspect ratio, 3D

        # Check issue types
        issue_types = {issue.issue_type for issue in result.issues}
        assert MisleaderType.TRUNCATED_AXIS in issue_types
        assert MisleaderType.INVERTED_AXIS in issue_types

    def test_config_analysis_no_issues(self):
        """Test that clean config has no issues."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=0, max_value=100, title="Value"),
            x_axis=AxisConfig(title="Category"),
            aspect_ratio=1.5,
            use_3d=False,
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))

        # Create a dummy image
        dummy_image = Image.new("RGB", (100, 100), color="white")

        # Use CONFIG_AWARE mode
        result = agent.detect(dummy_image, config, mode=DetectionMode.CONFIG_AWARE)

        # Should not detect any issues
        assert len(result.issues) == 0
        assert not result.is_misleading

    def test_rule_checker_can_be_disabled(self):
        """Test that rule checker can be disabled via config."""
        config = ChartConfig(
            chart_type="bar",
            y_axis=AxisConfig(min_value=50),  # Truncated
        )

        agent = BlueAgent(
            BlueAgentConfig(
                enable_vision_analysis=False,
                enable_rule_checker=False,  # Disable rule checker
            )
        )

        # Create a dummy image
        dummy_image = Image.new("RGB", (100, 100), color="white")

        result = agent.detect(dummy_image, config, mode=DetectionMode.CONFIG_AWARE)

        # Should not detect config issues because rule checker is disabled
        assert len(result.issues) == 0


# ========== Edge Cases ==========


class TestConfigAnalysisEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_missing_axis_config(self):
        """Test handling of missing axis config."""
        config = ChartConfig(
            chart_type="bar",
            # No y_axis specified
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should handle gracefully (no crash)
        assert isinstance(issues, list)

    def test_none_values_in_axis(self):
        """Test handling of None values in axis config."""
        config = ChartConfig(
            chart_type="line",
            y_axis=AxisConfig(min_value=None, max_value=None),
        )

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))
        issues = agent.rule_checker.check(config)

        # Should handle None values gracefully
        assert isinstance(issues, list)

    def test_severity_ranges(self):
        """Test that severity is always in valid range."""
        configs = [
            ChartConfig(chart_type="bar", y_axis=AxisConfig(min_value=10)),
            ChartConfig(chart_type="pie", use_3d=True),
            ChartConfig(chart_type="line", aspect_ratio=5.0),
        ]

        agent = BlueAgent(BlueAgentConfig(enable_vision_analysis=False))

        for config in configs:
            issues = agent.rule_checker.check(config)
            for issue in issues:
                assert (
                    0.0 <= issue.severity <= 1.0
                ), f"Invalid severity: {issue.severity}"
                assert (
                    0.0 <= issue.confidence <= 1.0
                ), f"Invalid confidence: {issue.confidence}"
