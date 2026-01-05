"""
Tests for Red Agent LLM Strategy Module

Tests the LLM-driven strategy selection for Issue #6:
- LLMStrategySelector
- StrategyCombinator
- StrategyPerformanceTracker
"""

from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from src.agents.red_agent.llm_strategy import (
    AttackSurfaceAnalysis,
    LLMStrategySelector,
    StrategyCombinator,
    StrategyPerformance,
    StrategyPerformanceTracker,
    StrategyRecommendation,
)
from src.data.chart_config import AxisConfig, ChartConfig
from src.data.misleader_types import MisleaderType

# ===== Fixtures =====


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
def mock_llm_client():
    """Mock LLM client for testing."""
    client = MagicMock()
    client.generate_json = AsyncMock()
    client.generate = AsyncMock()
    return client


@pytest.fixture
def attack_surface():
    """Sample attack surface analysis."""
    return AttackSurfaceAnalysis(
        chart_type="bar",
        data_characteristics={"n_rows": 5, "y_min": 85, "y_max": 95},
        axis_vulnerabilities=[
            {"type": "truncated_axis", "severity_potential": 0.8, "reason": "test"}
        ],
        visual_vulnerabilities=[
            {"type": "aspect_ratio", "severity_potential": 0.5, "reason": "test"}
        ],
        design_vulnerabilities=[
            {"type": "color", "severity_potential": 0.4, "reason": "test"}
        ],
        recommended_attacks=["truncated_axis", "color_manipulation"],
        vulnerability_score=0.7,
        analysis_reasoning="Test analysis",
    )


# ===== AttackSurfaceAnalysis Tests =====


class TestAttackSurfaceAnalysis:
    """Tests for AttackSurfaceAnalysis data structure."""

    def test_to_dict(self, attack_surface):
        """Should convert to dictionary correctly."""
        result = attack_surface.to_dict()

        assert result["chart_type"] == "bar"
        assert result["vulnerability_score"] == 0.7
        assert len(result["axis_vulnerabilities"]) == 1
        assert len(result["recommended_attacks"]) == 2


# ===== StrategyPerformance Tests =====


class TestStrategyPerformance:
    """Tests for StrategyPerformance tracking."""

    def test_initial_state(self):
        """New performance tracker should have zero stats."""
        perf = StrategyPerformance(strategy_type=MisleaderType.TRUNCATED_AXIS)

        assert perf.attempts == 0
        assert perf.successes == 0
        assert perf.failures == 0
        assert perf.success_rate == 0.0
        assert perf.avg_severity == 0.0

    def test_success_rate_calculation(self):
        """Should calculate success rate correctly."""
        perf = StrategyPerformance(strategy_type=MisleaderType.TRUNCATED_AXIS)
        perf.attempts = 10
        perf.successes = 7
        perf.failures = 3

        assert perf.success_rate == 0.7

    def test_avg_severity_calculation(self):
        """Should calculate average severity correctly."""
        perf = StrategyPerformance(strategy_type=MisleaderType.TRUNCATED_AXIS)
        perf.attempts = 4
        perf.total_severity = 2.0  # Average of 0.5

        assert perf.avg_severity == 0.5


# ===== StrategyCombinator Tests =====


class TestStrategyCombinator:
    """Tests for StrategyCombinator."""

    def test_get_synergistic_strategies(self):
        """Should return strategies that work well together."""
        synergies = StrategyCombinator.get_synergistic_strategies(
            MisleaderType.TRUNCATED_AXIS,
            [
                MisleaderType.COLOR_MANIPULATION,
                MisleaderType.FRAMING_BIAS,
                MisleaderType.INVERTED_AXIS,
            ],
        )

        assert MisleaderType.COLOR_MANIPULATION in synergies
        assert MisleaderType.FRAMING_BIAS in synergies
        # INVERTED_AXIS is not in synergy matrix for TRUNCATED_AXIS
        assert MisleaderType.INVERTED_AXIS not in synergies

    def test_validate_combination_valid(self):
        """Should validate non-conflicting combinations."""
        valid = StrategyCombinator.validate_combination(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        )
        assert valid is True

    def test_validate_combination_invalid(self):
        """Should reject conflicting combinations."""
        # TRUNCATED_AXIS and INVERTED_AXIS conflict
        invalid = StrategyCombinator.validate_combination(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.INVERTED_AXIS]
        )
        assert invalid is False

    def test_calculate_combined_severity(self):
        """Should calculate combined severity with diminishing returns."""
        strategies = [
            (MisleaderType.TRUNCATED_AXIS, 0.6),
            (MisleaderType.COLOR_MANIPULATION, 0.4),
        ]

        severity = StrategyCombinator.calculate_combined_severity(strategies)

        # First strategy contributes full, second contributes half
        # 0.6 * 1.0 + 0.4 * 0.5 = 0.8
        assert severity == pytest.approx(0.8, rel=0.1)

    def test_calculate_combined_severity_capped(self):
        """Combined severity should be capped at 1.0."""
        strategies = [
            (MisleaderType.TRUNCATED_AXIS, 0.9),
            (MisleaderType.COLOR_MANIPULATION, 0.8),
            (MisleaderType.FRAMING_BIAS, 0.7),
        ]

        severity = StrategyCombinator.calculate_combined_severity(strategies)

        assert severity <= 1.0

    def test_recommend_combination(self):
        """Should recommend valid strategy combinations."""
        recommendations = StrategyCombinator.recommend_combination(
            primary=MisleaderType.TRUNCATED_AXIS,
            target_severity=0.7,
            chart_type="bar",
        )

        assert len(recommendations) >= 1
        assert recommendations[0][0] == MisleaderType.TRUNCATED_AXIS


# ===== StrategyPerformanceTracker Tests =====


class TestStrategyPerformanceTracker:
    """Tests for StrategyPerformanceTracker."""

    def test_record_outcome(self):
        """Should record strategy outcomes."""
        tracker = StrategyPerformanceTracker()

        tracker.record(
            strategy=MisleaderType.TRUNCATED_AXIS,
            severity=0.5,
            detected=False,
            detection_confidence=0.3,
            chart_type="bar",
            curriculum_level=1,
        )

        assert len(tracker.history) == 1
        assert MisleaderType.TRUNCATED_AXIS in tracker.strategy_stats
        assert tracker.strategy_stats[MisleaderType.TRUNCATED_AXIS].attempts == 1
        assert tracker.strategy_stats[MisleaderType.TRUNCATED_AXIS].successes == 1

    def test_record_detected_failure(self):
        """Should track detected outcomes as failures."""
        tracker = StrategyPerformanceTracker()

        tracker.record(
            strategy=MisleaderType.TRUNCATED_AXIS,
            severity=0.8,
            detected=True,
            detection_confidence=0.9,
            chart_type="bar",
            curriculum_level=1,
        )

        assert tracker.strategy_stats[MisleaderType.TRUNCATED_AXIS].failures == 1
        assert tracker.strategy_stats[MisleaderType.TRUNCATED_AXIS].successes == 0

    def test_get_best_strategies(self):
        """Should return strategies sorted by success rate."""
        tracker = StrategyPerformanceTracker()

        # Add successful strategy
        for _ in range(10):
            tracker.record(
                strategy=MisleaderType.COLOR_MANIPULATION,
                severity=0.3,
                detected=False,
                detection_confidence=0.2,
                chart_type="bar",
                curriculum_level=1,
            )

        # Add less successful strategy
        for i in range(10):
            tracker.record(
                strategy=MisleaderType.TRUNCATED_AXIS,
                severity=0.6,
                detected=i < 5,  # 50% detection rate
                detection_confidence=0.5,
                chart_type="bar",
                curriculum_level=1,
            )

        best = tracker.get_best_strategies(min_attempts=5)

        # COLOR_MANIPULATION should be first (100% success)
        assert best[0][0] == MisleaderType.COLOR_MANIPULATION
        assert best[0][1] == 1.0

    def test_export_report(self):
        """Should export comprehensive report."""
        tracker = StrategyPerformanceTracker()

        # Add some data
        tracker.record(
            strategy=MisleaderType.TRUNCATED_AXIS,
            severity=0.5,
            detected=False,
            detection_confidence=0.3,
            chart_type="bar",
            curriculum_level=1,
        )

        report = tracker.export_report()

        assert "total_attempts" in report
        assert "overall_success_rate" in report
        assert "strategy_breakdown" in report
        assert report["total_attempts"] == 1


# ===== LLMStrategySelector Tests =====


class TestLLMStrategySelector:
    """Tests for LLMStrategySelector."""

    def test_initialization(self, mock_llm_client):
        """Should initialize with LLM client."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        assert selector.llm == mock_llm_client
        assert selector.track_performance is True
        assert len(selector.performance_history) > 0

    @pytest.mark.asyncio
    async def test_analyze_attack_surface_success(
        self, mock_llm_client, bar_chart_config, sample_bar_data
    ):
        """Should analyze attack surface using LLM."""
        mock_llm_client.generate_json.return_value = {
            "axis_vulnerabilities": [
                {"type": "truncated_axis", "severity_potential": 0.8, "reason": "test"}
            ],
            "visual_vulnerabilities": [],
            "design_vulnerabilities": [],
            "recommended_attacks": ["truncated_axis"],
            "vulnerability_score": 0.7,
            "analysis_reasoning": "Test reasoning",
        }

        selector = LLMStrategySelector(llm_client=mock_llm_client)
        result = await selector.analyze_attack_surface(
            bar_chart_config, sample_bar_data
        )

        assert isinstance(result, AttackSurfaceAnalysis)
        assert result.chart_type == "bar"
        assert result.vulnerability_score == 0.7
        assert len(result.axis_vulnerabilities) == 1

    @pytest.mark.asyncio
    async def test_analyze_attack_surface_fallback(
        self, mock_llm_client, bar_chart_config, sample_bar_data
    ):
        """Should use fallback when LLM fails."""
        mock_llm_client.generate_json.side_effect = Exception("LLM error")

        selector = LLMStrategySelector(llm_client=mock_llm_client)
        result = await selector.analyze_attack_surface(
            bar_chart_config, sample_bar_data
        )

        # Should still return a valid analysis
        assert isinstance(result, AttackSurfaceAnalysis)
        assert "fallback" in result.analysis_reasoning.lower()

    @pytest.mark.asyncio
    async def test_select_strategy_success(self, mock_llm_client, attack_surface):
        """Should select strategy using LLM."""
        mock_llm_client.generate_json.return_value = {
            "primary_strategy": "truncated_axis",
            "secondary_strategies": ["color_manipulation"],
            "recommended_severity": 0.6,
            "combination_rationale": "Works well together",
            "expected_deception_level": "moderate",
            "detection_evasion_tips": ["Keep it subtle"],
            "confidence": 0.8,
        }

        selector = LLMStrategySelector(llm_client=mock_llm_client)
        result = await selector.select_strategy(
            attack_surface=attack_surface,
            target_severity=0.5,
            curriculum_level=1,
        )

        assert isinstance(result, StrategyRecommendation)
        assert result.primary_strategy == MisleaderType.TRUNCATED_AXIS
        assert result.severity == 0.6
        assert result.confidence == 0.8

    @pytest.mark.asyncio
    async def test_select_strategy_fallback(self, mock_llm_client, attack_surface):
        """Should use fallback when LLM fails."""
        mock_llm_client.generate_json.side_effect = Exception("LLM error")

        selector = LLMStrategySelector(llm_client=mock_llm_client)
        result = await selector.select_strategy(
            attack_surface=attack_surface,
            target_severity=0.5,
            curriculum_level=1,
        )

        # Should still return a valid recommendation
        assert isinstance(result, StrategyRecommendation)
        assert result.combination_rationale == "Fallback selection"

    def test_record_outcome(self, mock_llm_client):
        """Should record strategy outcomes."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        selector.record_outcome(
            strategy_type=MisleaderType.TRUNCATED_AXIS,
            severity=0.5,
            detected=False,
            detection_confidence=0.3,
        )

        perf = selector.performance_history[MisleaderType.TRUNCATED_AXIS]
        assert perf.attempts == 1
        assert perf.successes == 1

    def test_get_performance_summary(self, mock_llm_client):
        """Should return performance summary."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        # Add some outcomes
        for _ in range(5):
            selector.record_outcome(
                strategy_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.5,
                detected=False,
                detection_confidence=0.3,
            )

        summary = selector.get_performance_summary()

        assert MisleaderType.TRUNCATED_AXIS.value in summary
        assert summary[MisleaderType.TRUNCATED_AXIS.value]["success_rate"] == 1.0

    @pytest.mark.asyncio
    async def test_generate_creative_strategy(
        self, mock_llm_client, bar_chart_config, sample_bar_data
    ):
        """Should generate creative multi-layered strategy."""
        mock_llm_client.generate_json.return_value = {
            "primary_manipulation": {
                "type": "TRUNCATED_AXIS",
                "parameters": {},
                "visual_effect": "Exaggerates differences",
            },
            "secondary_effects": [
                {"type": "COLOR_MANIPULATION", "subtle_application": "test"}
            ],
            "framing_strategy": {"title_bias": "positive"},
            "cognitive_exploits": ["anchoring"],
            "overall_narrative": "Multi-layered deception",
        }

        selector = LLMStrategySelector(llm_client=mock_llm_client)
        result = await selector.generate_creative_strategy(
            config=bar_chart_config,
            data=sample_bar_data,
            intended_message="Sales are growing",
            target_severity=0.6,
        )

        assert "primary_manipulation" in result
        assert "secondary_effects" in result
        assert "framing_strategy" in result


# ===== Helper Method Tests =====


class TestLLMStrategySelectorHelpers:
    """Tests for LLMStrategySelector helper methods."""

    def test_compute_data_stats(
        self, mock_llm_client, sample_bar_data, bar_chart_config
    ):
        """Should compute data statistics."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)
        stats = selector._compute_data_stats(sample_bar_data, bar_chart_config)

        assert stats["n_rows"] == 5
        assert "value_stats" in stats
        assert stats["value_stats"]["min"] == 85
        assert stats["value_stats"]["max"] == 95

    def test_get_severity_description(self, mock_llm_client):
        """Should return appropriate severity descriptions."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        assert "subtle" in selector._get_severity_description(0.2).lower()
        assert "moderate" in selector._get_severity_description(0.5).lower()
        assert "high" in selector._get_severity_description(0.7).lower()
        assert "extreme" in selector._get_severity_description(0.9).lower()

    def test_parse_misleader_type(self, mock_llm_client):
        """Should parse various misleader type formats."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        # Test different formats
        assert (
            selector._parse_misleader_type("truncated_axis")
            == MisleaderType.TRUNCATED_AXIS
        )
        assert (
            selector._parse_misleader_type("TRUNCATED_AXIS")
            == MisleaderType.TRUNCATED_AXIS
        )
        assert (
            selector._parse_misleader_type("Truncated Axis")
            == MisleaderType.TRUNCATED_AXIS
        )

    def test_analyze_data_trend(
        self, mock_llm_client, sample_line_data, line_chart_config
    ):
        """Should analyze data trends correctly."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        trend = selector._analyze_data_trend(sample_line_data, line_chart_config)

        # Data is increasing (100 -> 140)
        assert trend == "increasing"

    def test_analyze_data_trend_stable(self, mock_llm_client, bar_chart_config):
        """Should identify stable trends."""
        selector = LLMStrategySelector(llm_client=mock_llm_client)

        stable_data = pd.DataFrame(
            {"category": ["A", "B", "C", "D"], "value": [100, 100, 100, 100]}
        )

        trend = selector._analyze_data_trend(stable_data, bar_chart_config)

        assert trend == "stable"
