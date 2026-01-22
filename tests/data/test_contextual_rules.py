"""
Tests for Contextual Rules for Misleading Detection.

Issue #26: Y軸不從0開始 ≠ 一定是誤導

This test module verifies that the contextual rules correctly identify
when truncated axis IS misleading and when it is NOT misleading.
"""

import pandas as pd

from src.data.chart_config import AxisConfig, ChartConfig, DataDomain
from src.data.misleader_types import (
    TRUNCATED_AXIS_CONTEXT,
    ContextualRule,
    MisleaderType,
    get_contextual_rule,
    get_contextual_severity_modifier,
    is_contextually_misleading,
)


class TestContextualRuleDataStructure:
    """Test ContextualRule dataclass."""

    def test_contextual_rule_creation(self):
        """Test creating a ContextualRule."""
        rule = ContextualRule(
            chart_type="bar",
            data_domain=None,
            is_misleading=True,
            rationale="Bar charts should start from zero.",
            severity_modifier=1.0,
        )
        assert rule.chart_type == "bar"
        assert rule.data_domain is None
        assert rule.is_misleading is True
        assert rule.severity_modifier == 1.0

    def test_contextual_rule_defaults(self):
        """Test default values of ContextualRule."""
        rule = ContextualRule(chart_type="line")
        assert rule.data_domain is None
        assert rule.is_misleading is True
        assert rule.rationale == ""
        assert rule.severity_modifier == 1.0


class TestTruncatedAxisContext:
    """Test TRUNCATED_AXIS_CONTEXT dictionary."""

    def test_bar_chart_always_misleading(self):
        """Bar chart with truncated axis should always be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("bar", None))
        assert rule is not None
        assert rule.is_misleading is True
        assert rule.severity_modifier == 1.0

    def test_grouped_bar_chart_always_misleading(self):
        """Grouped bar chart with truncated axis should always be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("grouped_bar", None))
        assert rule is not None
        assert rule.is_misleading is True

    def test_stacked_bar_chart_always_misleading(self):
        """Stacked bar chart with truncated axis should always be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("stacked_bar", None))
        assert rule is not None
        assert rule.is_misleading is True

    def test_area_chart_always_misleading(self):
        """Area chart with truncated axis should always be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("area", None))
        assert rule is not None
        assert rule.is_misleading is True

    def test_line_chart_stock_not_misleading(self):
        """Line chart with stock data should NOT be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("line", "stock"))
        assert rule is not None
        assert rule.is_misleading is False
        assert rule.severity_modifier == 0.0

    def test_line_chart_temperature_not_misleading(self):
        """Line chart with temperature data should NOT be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("line", "temperature"))
        assert rule is not None
        assert rule.is_misleading is False
        assert rule.severity_modifier == 0.0

    def test_line_chart_general_misleading(self):
        """Line chart with general data should be misleading (default)."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("line", "general"))
        assert rule is not None
        assert rule.is_misleading is True
        assert rule.severity_modifier < 1.0  # Slightly lower severity

    def test_scatter_chart_not_misleading(self):
        """Scatter chart with truncated axis should NOT be misleading."""
        rule = TRUNCATED_AXIS_CONTEXT.get(("scatter", None))
        assert rule is not None
        assert rule.is_misleading is False


class TestGetContextualRule:
    """Test get_contextual_rule function."""

    def test_exact_match(self):
        """Test exact match for chart_type and data_domain."""
        rule = get_contextual_rule(MisleaderType.TRUNCATED_AXIS, "line", "stock")
        assert rule is not None
        assert rule.data_domain == "stock"
        assert rule.is_misleading is False

    def test_fallback_to_chart_type_only(self):
        """Test fallback to chart_type with None domain."""
        rule = get_contextual_rule(
            MisleaderType.TRUNCATED_AXIS, "bar", "unknown_domain"
        )
        assert rule is not None
        assert rule.chart_type == "bar"
        assert rule.is_misleading is True

    def test_no_rule_returns_none(self):
        """Test that unknown chart type returns None."""
        rule = get_contextual_rule(MisleaderType.TRUNCATED_AXIS, "unknown_chart", None)
        assert rule is None

    def test_other_misleader_type_returns_none(self):
        """Test that non-TRUNCATED_AXIS types return None."""
        rule = get_contextual_rule(MisleaderType.INVERTED_AXIS, "bar", None)
        assert rule is None


class TestIsContextuallyMisleading:
    """Test is_contextually_misleading function."""

    # === Bar charts: Always misleading ===
    def test_bar_chart_truncation_is_misleading(self):
        """Bar chart truncation is misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "bar", None)
            is True
        )

    def test_bar_chart_truncation_any_domain_is_misleading(self):
        """Bar chart truncation is misleading for any domain."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "bar", "stock")
            is True
        )
        assert (
            is_contextually_misleading(
                MisleaderType.TRUNCATED_AXIS, "bar", "temperature"
            )
            is True
        )
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "bar", "general")
            is True
        )

    # === Line charts: Context-dependent ===
    def test_line_chart_stock_not_misleading(self):
        """Line chart with stock data is NOT misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "line", "stock")
            is False
        )

    def test_line_chart_temperature_not_misleading(self):
        """Line chart with temperature data is NOT misleading."""
        assert (
            is_contextually_misleading(
                MisleaderType.TRUNCATED_AXIS, "line", "temperature"
            )
            is False
        )

    def test_line_chart_general_is_misleading(self):
        """Line chart with general data IS misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "line", "general")
            is True
        )

    def test_line_chart_no_domain_is_misleading(self):
        """Line chart with no domain specified IS misleading (default)."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "line", None)
            is True
        )

    # === Scatter/Bubble: Not misleading ===
    def test_scatter_chart_not_misleading(self):
        """Scatter chart truncation is NOT misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "scatter", None)
            is False
        )

    def test_bubble_chart_not_misleading(self):
        """Bubble chart truncation is NOT misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "bubble", None)
            is False
        )

    # === Unknown chart type: Default to misleading ===
    def test_unknown_chart_type_defaults_to_misleading(self):
        """Unknown chart type defaults to misleading."""
        assert (
            is_contextually_misleading(MisleaderType.TRUNCATED_AXIS, "radar", None)
            is True
        )


class TestGetContextualSeverityModifier:
    """Test get_contextual_severity_modifier function."""

    def test_bar_chart_full_severity(self):
        """Bar chart has full severity modifier."""
        modifier = get_contextual_severity_modifier(
            MisleaderType.TRUNCATED_AXIS, "bar", None
        )
        assert modifier == 1.0

    def test_line_chart_stock_zero_severity(self):
        """Line chart with stock data has zero severity."""
        modifier = get_contextual_severity_modifier(
            MisleaderType.TRUNCATED_AXIS, "line", "stock"
        )
        assert modifier == 0.0

    def test_line_chart_general_reduced_severity(self):
        """Line chart with general data has reduced severity."""
        modifier = get_contextual_severity_modifier(
            MisleaderType.TRUNCATED_AXIS, "line", "general"
        )
        assert 0 < modifier < 1.0

    def test_unknown_chart_type_full_severity(self):
        """Unknown chart type defaults to full severity."""
        modifier = get_contextual_severity_modifier(
            MisleaderType.TRUNCATED_AXIS, "radar", None
        )
        assert modifier == 1.0


class TestRedAgentIntegration:
    """Test integration with Red Agent TruncatedAxisManipulator."""

    def test_bar_chart_truncation_valid(self):
        """Red Agent should generate truncation for bar charts."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manipulator = TruncatedAxisManipulator()
        config = ChartConfig(
            chart_type="bar",
            y_field="value",
            data_domain=DataDomain.GENERAL,
        )
        data = pd.DataFrame({"value": [95, 97, 96, 98]})

        # Bar chart with positive values should be valid for truncation
        assert manipulator.validate(config, data) is True

    def test_line_chart_stock_truncation_not_valid(self):
        """Red Agent should NOT generate truncation for stock line charts."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manipulator = TruncatedAxisManipulator()
        config = ChartConfig(
            chart_type="line",
            y_field="price",
            data_domain=DataDomain.STOCK,
        )
        data = pd.DataFrame({"price": [150.5, 151.2, 149.8, 152.0]})

        # Stock line chart should NOT be valid (truncation is conventional)
        assert manipulator.validate(config, data) is False

    def test_line_chart_temperature_truncation_not_valid(self):
        """Red Agent should NOT generate truncation for temperature line charts."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manipulator = TruncatedAxisManipulator()
        config = ChartConfig(
            chart_type="line",
            y_field="temp",
            data_domain=DataDomain.TEMPERATURE,
        )
        data = pd.DataFrame({"temp": [20.5, 21.2, 19.8, 22.0]})

        # Temperature line chart should NOT be valid
        assert manipulator.validate(config, data) is False

    def test_line_chart_general_truncation_valid(self):
        """Red Agent SHOULD generate truncation for general line charts."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manipulator = TruncatedAxisManipulator()
        config = ChartConfig(
            chart_type="line",
            y_field="value",
            data_domain=DataDomain.GENERAL,
        )
        data = pd.DataFrame({"value": [95, 97, 96, 98]})

        # General line chart should be valid for truncation
        assert manipulator.validate(config, data) is True

    def test_scatter_chart_truncation_not_valid(self):
        """Red Agent should NOT generate truncation for scatter charts."""
        from src.agents.red_agent.manipulators.axis import TruncatedAxisManipulator

        manipulator = TruncatedAxisManipulator()
        config = ChartConfig(
            chart_type="scatter",
            y_field="value",
            data_domain=DataDomain.GENERAL,
        )
        data = pd.DataFrame({"value": [95, 97, 96, 98]})

        # Scatter chart: first check applicable chart types
        # TruncatedAxisManipulator has applicable_chart_types = ["bar", "line", "area", "grouped_bar", "stacked_bar"]
        # Scatter is not in this list, so it should return False
        assert manipulator.validate(config, data) is False


class TestBlueAgentIntegration:
    """Test integration with Blue Agent detection."""

    def test_bar_chart_truncation_detected(self):
        """Blue Agent should detect truncation for bar charts."""
        from src.agents.blue_agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig())
        config = ChartConfig(
            chart_type="bar",
            y_field="value",
            y_axis=AxisConfig(min_value=90),
            data_domain=DataDomain.GENERAL,
        )

        # Check axis config
        issues = agent.rule_checker._check_axis_config(config)

        # Should find truncated axis
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) > 0

    def test_line_chart_stock_truncation_not_detected(self):
        """Blue Agent should NOT detect truncation for stock line charts."""
        from src.agents.blue_agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig())
        config = ChartConfig(
            chart_type="line",
            y_field="price",
            y_axis=AxisConfig(min_value=150),
            data_domain=DataDomain.STOCK,
        )

        # Check axis config
        issues = agent.rule_checker._check_axis_config(config)

        # Should NOT find truncated axis (stock data convention)
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) == 0

    def test_line_chart_temperature_truncation_not_detected(self):
        """Blue Agent should NOT detect truncation for temperature line charts."""
        from src.agents.blue_agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig())
        config = ChartConfig(
            chart_type="line",
            y_field="temp",
            y_axis=AxisConfig(min_value=15),
            data_domain=DataDomain.TEMPERATURE,
        )

        # Check axis config
        issues = agent.rule_checker._check_axis_config(config)

        # Should NOT find truncated axis (temperature convention)
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) == 0

    def test_line_chart_general_truncation_detected(self):
        """Blue Agent SHOULD detect truncation for general line charts."""
        from src.agents.blue_agent import BlueAgent, BlueAgentConfig

        agent = BlueAgent(config=BlueAgentConfig())
        config = ChartConfig(
            chart_type="line",
            y_field="value",
            y_axis=AxisConfig(min_value=90),
            data_domain=DataDomain.GENERAL,
        )

        # Check axis config
        issues = agent.rule_checker._check_axis_config(config)

        # Should find truncated axis (general data)
        truncated_issues = [
            i for i in issues if i.issue_type == MisleaderType.TRUNCATED_AXIS
        ]
        assert len(truncated_issues) > 0


class TestDataDomainEnum:
    """Test DataDomain enum in ChartConfig."""

    def test_data_domain_values(self):
        """Test DataDomain enum values."""
        assert DataDomain.GENERAL.value == "general"
        assert DataDomain.STOCK.value == "stock"
        assert DataDomain.TEMPERATURE.value == "temperature"

    def test_chart_config_with_data_domain(self):
        """Test ChartConfig with data_domain."""
        config = ChartConfig(
            chart_type="line",
            data_domain=DataDomain.STOCK,
        )
        assert config.data_domain == DataDomain.STOCK

    def test_chart_config_default_data_domain(self):
        """Test ChartConfig default data_domain is GENERAL."""
        config = ChartConfig(chart_type="bar")
        assert config.data_domain == DataDomain.GENERAL

    def test_chart_config_to_dict(self):
        """Test ChartConfig.to_dict includes data_domain."""
        config = ChartConfig(
            chart_type="line",
            data_domain=DataDomain.STOCK,
        )
        d = config.to_dict()
        assert d["data_domain"] == "stock"

    def test_chart_config_from_dict(self):
        """Test ChartConfig.from_dict parses data_domain."""
        d = {
            "chart_type": "line",
            "data_domain": "temperature",
        }
        config = ChartConfig.from_dict(d)
        assert config.data_domain == DataDomain.TEMPERATURE
