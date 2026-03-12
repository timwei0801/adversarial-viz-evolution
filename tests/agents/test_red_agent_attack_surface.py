"""
Tests for Issue #39 Part A: Extended AttackSurface and _get_applicable_types()

Verifies that:
1. AttackSurface has all 8 vulnerability categories
2. _analyze_attack_surface() scans all 8 categories
3. _get_applicable_types() covers all 28 MisleaderTypes
"""

import pandas as pd
import pytest

from src.agents.red_agent.agent import AttackSurface, RedAgent, RedAgentConfig, Severity
from src.data.chart_config import ChartConfig, ColorConfig, LegendConfig
from src.data.misleader_types import MisleaderType

# ========== Fixtures ==========


@pytest.fixture
def sample_data():
    """Sample DataFrame for testing."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"],
            "value": [10, 20, 15, 25, 30, 5, 40, 35, 22, 18, 28, 12],
            "group": ["X", "X", "X", "Y", "Y", "Y", "X", "Y", "X", "Y", "X", "Y"],
        }
    )


@pytest.fixture
def bar_chart_config():
    """Bar chart configuration."""
    return ChartConfig(
        chart_type="bar",
        title="Test Bar Chart",
        x_field="category",
        y_field="value",
        color_field="group",
        color=ColorConfig(scheme="default"),
        legend=LegendConfig(show=True),
    )


@pytest.fixture
def line_chart_config():
    """Line chart configuration."""
    return ChartConfig(
        chart_type="line",
        title="Test Line Chart",
        x_field="category",
        y_field="value",
    )


@pytest.fixture
def scatter_chart_config():
    """Scatter chart configuration."""
    return ChartConfig(
        chart_type="scatter",
        title="Test Scatter",
        x_field="category",
        y_field="value",
    )


@pytest.fixture
def pie_chart_config():
    """Pie chart configuration."""
    return ChartConfig(
        chart_type="pie",
        title="Test Pie",
        x_field="category",
        y_field="value",
    )


@pytest.fixture
def red_agent():
    """Red Agent in rule_based mode."""
    config = RedAgentConfig(strategy_mode="rule_based")
    return RedAgent(config=config)


# ========== AttackSurface Structure Tests ==========


class TestAttackSurfaceStructure:
    """Test AttackSurface dataclass has all required fields."""

    def test_has_original_fields(self):
        """Verify original 4 vulnerability categories exist."""
        surface = AttackSurface(
            axis_vulnerabilities=[],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[],
        )
        assert hasattr(surface, "axis_vulnerabilities")
        assert hasattr(surface, "encoding_vulnerabilities")
        assert hasattr(surface, "type_vulnerabilities")
        assert hasattr(surface, "scale_vulnerabilities")

    def test_has_extended_fields(self):
        """Verify Issue #39 extended vulnerability categories exist."""
        surface = AttackSurface(
            axis_vulnerabilities=[],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[],
        )
        assert hasattr(surface, "data_vulnerabilities")
        assert hasattr(surface, "design_vulnerabilities")
        assert hasattr(surface, "cognitive_vulnerabilities")
        assert hasattr(surface, "statistical_vulnerabilities")

    def test_extended_fields_default_empty(self):
        """Extended fields should default to empty lists."""
        surface = AttackSurface(
            axis_vulnerabilities=[{"type": "test"}],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[],
        )
        assert surface.data_vulnerabilities == []
        assert surface.design_vulnerabilities == []
        assert surface.cognitive_vulnerabilities == []
        assert surface.statistical_vulnerabilities == []

    def test_total_vulnerabilities_includes_all(self):
        """total_vulnerabilities should count all 8 categories."""
        surface = AttackSurface(
            axis_vulnerabilities=[{"a": 1}],
            encoding_vulnerabilities=[{"b": 1}],
            type_vulnerabilities=[{"c": 1}],
            scale_vulnerabilities=[{"d": 1}],
            data_vulnerabilities=[{"e": 1}],
            design_vulnerabilities=[{"f": 1}],
            cognitive_vulnerabilities=[{"g": 1}],
            statistical_vulnerabilities=[{"h": 1}],
        )
        assert surface.total_vulnerabilities == 8


# ========== Attack Surface Analysis Tests ==========


class TestAnalyzeAttackSurface:
    """Test _analyze_attack_surface() scans all categories."""

    def test_bar_chart_returns_all_categories(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Bar chart should populate all 8 vulnerability categories."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)

        assert len(surface.axis_vulnerabilities) > 0
        assert len(surface.encoding_vulnerabilities) > 0
        assert len(surface.scale_vulnerabilities) > 0
        # Extended categories
        assert len(surface.data_vulnerabilities) > 0
        assert len(surface.design_vulnerabilities) > 0
        assert len(surface.cognitive_vulnerabilities) > 0
        assert len(surface.statistical_vulnerabilities) > 0

    def test_axis_extended_types_present(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Axis vulnerabilities should include extended types."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        axis_types = {v["type"] for v in surface.axis_vulnerabilities}

        # Original types
        assert "truncated_axis" in axis_types
        assert "inverted_axis" in axis_types
        # Extended types (Issue #39)
        assert "dual_axis_manipulation" in axis_types
        assert "inconsistent_intervals" in axis_types
        assert "missing_axis_labels" in axis_types

    def test_encoding_extended_types_present(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Encoding vulnerabilities should include extended types."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        enc_types = {v["type"] for v in surface.encoding_vulnerabilities}

        assert "3d_distortion" in enc_types
        assert "perspective_distortion" in enc_types

    def test_data_vulnerabilities_populated(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Data vulnerabilities should be populated for bar chart with data."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        data_types = {v["type"] for v in surface.data_vulnerabilities}

        assert "cherry_picking" in data_types
        assert "binning_manipulation" in data_types
        assert "baseline_manipulation" in data_types

    def test_design_vulnerabilities_populated(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Design vulnerabilities should include all 4 types."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        design_types = {v["type"] for v in surface.design_vulnerabilities}

        assert "color_manipulation" in design_types
        assert "misleading_annotation" in design_types
        assert "legend_manipulation" in design_types

    def test_cognitive_vulnerabilities_populated(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Cognitive vulnerabilities should be populated."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        cog_types = {v["type"] for v in surface.cognitive_vulnerabilities}

        assert "context_omission" in cog_types
        assert "framing_bias" in cog_types
        assert "comparison_distortion" in cog_types

    def test_statistical_vulnerabilities_populated(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Statistical vulnerabilities should be populated for bar chart."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        stat_types = {v["type"] for v in surface.statistical_vulnerabilities}

        assert "misrepresentation" in stat_types
        assert "concealed_uncertainty" in stat_types

    def test_scatter_chart_has_correlation_vuln(
        self, red_agent, sample_data, scatter_chart_config
    ):
        """Scatter chart should have correlation_causation vulnerability."""
        surface = red_agent._analyze_attack_surface(sample_data, scatter_chart_config)
        cog_types = {v["type"] for v in surface.cognitive_vulnerabilities}
        assert "correlation_causation" in cog_types

    def test_line_chart_has_cumulative_vuln(
        self, red_agent, sample_data, line_chart_config
    ):
        """Line chart should have cumulative_misuse vulnerability."""
        surface = red_agent._analyze_attack_surface(sample_data, line_chart_config)
        stat_types = {v["type"] for v in surface.statistical_vulnerabilities}
        assert "cumulative_misuse" in stat_types

    def test_pie_chart_has_area_size_vuln(
        self, red_agent, sample_data, pie_chart_config
    ):
        """Pie chart should have area_size_manipulation vulnerability."""
        surface = red_agent._analyze_attack_surface(sample_data, pie_chart_config)
        enc_types = {v["type"] for v in surface.encoding_vulnerabilities}
        assert "area_size_manipulation" in enc_types

    def test_outlier_detection(self, red_agent, bar_chart_config):
        """Data with outliers should have outlier_hiding vulnerability."""
        data_with_outliers = pd.DataFrame(
            {
                "category": list("ABCDEFGHIJ"),
                "value": [10, 12, 11, 13, 12, 11, 10, 13, 12, 100],  # 100 is outlier
            }
        )
        surface = red_agent._analyze_attack_surface(
            data_with_outliers, bar_chart_config
        )
        data_types = {v["type"] for v in surface.data_vulnerabilities}
        assert "outlier_hiding" in data_types


# ========== _get_applicable_types() Coverage Tests ==========


class TestGetApplicableTypes:
    """Test that _get_applicable_types() covers all 28 MisleaderTypes."""

    def test_bar_chart_coverage(self, red_agent, sample_data, bar_chart_config):
        """Bar chart should return many applicable types."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")

        # Should include types from all categories
        applicable_values = {t.value for t in applicable}
        assert len(applicable) >= 15, (
            f"Bar chart should have at least 15 applicable types, "
            f"got {len(applicable)}: {applicable_values}"
        )

    def test_axis_types_covered(self, red_agent, sample_data, bar_chart_config):
        """All 6 axis manipulation types should be potentially coverable."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        # These should be applicable for a bar chart
        assert MisleaderType.TRUNCATED_AXIS in applicable_set
        assert MisleaderType.INVERTED_AXIS in applicable_set
        assert MisleaderType.DUAL_AXIS_MANIPULATION in applicable_set
        assert MisleaderType.INCONSISTENT_INTERVALS in applicable_set
        assert MisleaderType.MISSING_AXIS_LABELS in applicable_set

    def test_visual_types_covered(self, red_agent, sample_data, bar_chart_config):
        """Visual distortion types should be covered."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        assert MisleaderType.ASPECT_RATIO_DISTORTION in applicable_set
        assert MisleaderType.THREE_D_DISTORTION in applicable_set
        assert MisleaderType.PERSPECTIVE_DISTORTION in applicable_set

    def test_data_types_covered(self, red_agent, sample_data, bar_chart_config):
        """Data manipulation types should be covered."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        assert MisleaderType.CHERRY_PICKING in applicable_set
        assert MisleaderType.BINNING_MANIPULATION in applicable_set
        assert MisleaderType.BASELINE_MANIPULATION in applicable_set

    def test_design_types_covered(self, red_agent, sample_data, bar_chart_config):
        """Design deception types should be covered."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        assert MisleaderType.COLOR_MANIPULATION in applicable_set
        assert MisleaderType.MISLEADING_ANNOTATION in applicable_set
        assert MisleaderType.LEGEND_MANIPULATION in applicable_set

    def test_cognitive_types_covered(self, red_agent, sample_data, bar_chart_config):
        """Cognitive exploitation types should be covered."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        assert MisleaderType.CONTEXT_OMISSION in applicable_set
        assert MisleaderType.FRAMING_BIAS in applicable_set
        assert MisleaderType.COMPARISON_DISTORTION in applicable_set

    def test_statistical_types_covered(self, red_agent, sample_data, bar_chart_config):
        """Statistical deception types should be covered."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")
        applicable_set = set(applicable)

        assert MisleaderType.MISREPRESENTATION in applicable_set
        assert MisleaderType.CONCEALED_UNCERTAINTY in applicable_set

    def test_no_duplicates(self, red_agent, sample_data, bar_chart_config):
        """Applicable types list should have no duplicates."""
        surface = red_agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")

        assert len(applicable) == len(set(applicable)), "Duplicate types found"

    def test_allowed_types_filter(self, sample_data, bar_chart_config):
        """allowed_types should filter the applicable list."""
        config = RedAgentConfig(
            strategy_mode="rule_based",
            allowed_misleader_types=["truncated_axis", "color_manipulation"],
        )
        agent = RedAgent(config=config)
        surface = agent._analyze_attack_surface(sample_data, bar_chart_config)
        selector = agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")

        assert all(
            t.value in ["truncated_axis", "color_manipulation"] for t in applicable
        )

    def test_bubble_chart_has_bubble_scaling(self, red_agent, sample_data):
        """Bubble chart should include BUBBLE_SIZE_SCALING."""
        bubble_config = ChartConfig(
            chart_type="bubble",
            x_field="category",
            y_field="value",
        )
        surface = red_agent._analyze_attack_surface(sample_data, bubble_config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bubble")

        assert MisleaderType.BUBBLE_SIZE_SCALING in set(applicable)

    def test_comprehensive_coverage_count(
        self, red_agent, sample_data, bar_chart_config
    ):
        """Comprehensive test: bar chart with rich data should cover most types."""
        # Create data with outliers and groups for maximum coverage
        rich_data = pd.DataFrame(
            {
                "category": list("ABCDEFGHIJKL"),
                "value": [10, 20, 15, 25, 30, 5, 40, 35, 22, 18, 28, 100],
                "group": ["X", "X", "X", "Y", "Y", "Y", "X", "Y", "X", "Y", "X", "Y"],
            }
        )
        config = ChartConfig(
            chart_type="bar",
            title="Rich Chart",
            x_field="category",
            y_field="value",
            color_field="group",
            color=ColorConfig(scheme="default"),
            legend=LegendConfig(show=True),
        )
        surface = red_agent._analyze_attack_surface(rich_data, config)
        selector = red_agent.strategy_selector
        applicable = selector._get_applicable_types(surface, "bar")

        # Should cover most of the 28 types
        assert len(applicable) >= 18, (
            f"Rich bar chart should have at least 18 applicable types, "
            f"got {len(applicable)}"
        )


# ========== Backward Compatibility Tests ==========


class TestBackwardCompatibility:
    """Ensure old code still works with extended AttackSurface."""

    def test_generate_misleading_chart_still_works(
        self, red_agent, sample_data, bar_chart_config
    ):
        """generate_misleading_chart should still work with extended surface."""
        result = red_agent.generate_misleading_chart(
            data=sample_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )
        assert result is not None
        assert result.config is not None
        assert result.misleader_type is not None

    def test_bandit_mode_works_with_extended_surface(
        self, sample_data, bar_chart_config
    ):
        """Bandit mode should work with the extended attack surface."""
        config = RedAgentConfig(strategy_mode="bandit")
        agent = RedAgent(config=config)
        result = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )
        assert result is not None
        assert result.misleader_type is not None
