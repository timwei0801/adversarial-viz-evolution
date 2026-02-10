"""
Tests for Red Agent LLM Integration (Issue #27)

Tests the integration between:
- RedAgent with strategy_mode="llm_enhanced"
- LLMEnhancedSelector
- LLMStrategySelector
- Performance tracking feedback loop

Includes:
- Unit tests with mocked LLM (always run)
- Integration tests with real Ollama service (requires @pytest.mark.integration)
"""

from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from src.agents.red_agent.agent import (
    LLMEnhancedSelector,
    MisleadingStrategy,
    RedAgent,
    RedAgentConfig,
    Severity,
)
from src.data.chart_config import AxisConfig, ChartConfig
from src.data.misleader_types import MisleaderType

# ===== Ollama Integration Helpers =====


def _is_ollama_available() -> bool:
    """Check if Ollama service is running locally."""
    try:
        import httpx

        resp = httpx.get("http://localhost:11434/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def _has_model(model_name: str) -> bool:
    """Check if a specific model is available in Ollama."""
    try:
        import httpx

        resp = httpx.get("http://localhost:11434/api/tags", timeout=5)
        if resp.status_code != 200:
            return False
        models = [m["name"] for m in resp.json().get("models", [])]
        base_name = model_name.split(":")[0]
        return any(m == model_name or m.startswith(f"{base_name}:") for m in models)
    except Exception:
        return False


OLLAMA_AVAILABLE = _is_ollama_available()
OLLAMA_MODEL = "qwen3:14b"
MODEL_AVAILABLE = OLLAMA_AVAILABLE and _has_model(OLLAMA_MODEL)

ollama_required = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason=f"Ollama not running or model {OLLAMA_MODEL} not available",
)


# ===== Fixtures =====


@pytest.fixture
def mock_llm_client():
    """Mock LLM client with generate_json support."""
    client = MagicMock()
    client.generate_json = AsyncMock()
    client.generate = AsyncMock()
    return client


@pytest.fixture
def sample_bar_data():
    """Sample bar chart data."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"],
            "value": [85, 90, 92, 88, 95],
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
def mock_llm_attack_surface_response():
    """Mock LLM response for attack surface analysis."""
    return {
        "axis_vulnerabilities": [
            {
                "type": "truncated_axis",
                "severity_potential": 0.8,
                "reason": "Y-axis starts above 0, can exaggerate differences",
            }
        ],
        "visual_vulnerabilities": [
            {
                "type": "color_manipulation",
                "severity_potential": 0.5,
                "reason": "Color scheme can bias interpretation",
            }
        ],
        "design_vulnerabilities": [],
        "recommended_attacks": ["truncated_axis", "color_manipulation"],
        "vulnerability_score": 0.75,
        "analysis_reasoning": "Bar chart with close values is vulnerable to axis truncation",
    }


@pytest.fixture
def mock_llm_strategy_response():
    """Mock LLM response for strategy selection."""
    return {
        "primary_strategy": "truncated_axis",
        "secondary_strategies": ["color_manipulation"],
        "recommended_severity": 0.6,
        "combination_rationale": "Truncated axis exaggerates differences while color manipulation draws attention to specific bars",
        "expected_deception_level": "moderate",
        "detection_evasion_tips": [
            "Keep truncation subtle",
            "Use warm colors for target bars",
        ],
        "confidence": 0.85,
    }


@pytest.fixture
def mock_detection_result():
    """Mock Blue Agent detection result."""
    result = MagicMock()
    result.is_misleading = True
    result.confidence = 0.8
    return result


# ===== RedAgent with LLM Enhanced Mode =====


class TestRedAgentLLMEnhancedInit:
    """Tests for RedAgent initialization in llm_enhanced mode."""

    def test_init_with_llm_client(self, mock_llm_client):
        """Should initialize in llm_enhanced mode with LLM client."""
        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        assert isinstance(agent.strategy_selector, LLMEnhancedSelector)
        assert agent.llm_client is mock_llm_client

    def test_init_without_llm_client_falls_back(self):
        """Should fall back to rule_based when no LLM client provided."""
        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config)

        # Should fall back to RuleBasedSelector
        assert not isinstance(agent.strategy_selector, LLMEnhancedSelector)

    def test_init_rule_based_unaffected(self):
        """Rule-based mode should still work as before."""
        config = RedAgentConfig(strategy_mode="rule_based")
        agent = RedAgent(config=config)

        assert not isinstance(agent.strategy_selector, LLMEnhancedSelector)

    def test_init_preserves_config(self, mock_llm_client):
        """Should preserve all config settings."""
        config = RedAgentConfig(
            strategy_mode="llm_enhanced",
            llm_strategy_temperature=0.5,
            use_llm_creativity=True,
            severity_range=(0.2, 0.8),
        )
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        assert agent.config.llm_strategy_temperature == 0.5
        assert agent.config.use_llm_creativity is True
        assert agent.config.severity_range == (0.2, 0.8)


# ===== LLMEnhancedSelector =====


class TestLLMEnhancedSelector:
    """Tests for LLMEnhancedSelector."""

    def test_initialization(self, mock_llm_client):
        """Should initialize with LLM client and LLMStrategySelector."""
        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        assert selector.llm_client is mock_llm_client
        assert selector._llm_selector is not None
        assert selector._llm_selector.llm is mock_llm_client

    @pytest.mark.asyncio
    async def test_async_llm_selection_success(
        self,
        mock_llm_client,
        bar_chart_config,
        sample_bar_data,
        mock_llm_attack_surface_response,
        mock_llm_strategy_response,
    ):
        """Should perform async LLM selection successfully."""
        # Setup mock to return different responses for each call
        mock_llm_client.generate_json.side_effect = [
            mock_llm_attack_surface_response,
            mock_llm_strategy_response,
        ]

        selector = LLMEnhancedSelector(llm_client=mock_llm_client)
        result = await selector._async_llm_selection(
            config=bar_chart_config,
            data=sample_bar_data,
            target_severity=0.6,
        )

        assert result is not None
        assert isinstance(result, MisleadingStrategy)
        assert result.misleader_type == MisleaderType.TRUNCATED_AXIS
        assert result.severity == 0.6
        assert result.details["selection_method"] == "llm_enhanced"
        assert result.details["confidence"] == 0.85
        assert result.details["vulnerability_score"] == 0.75

    @pytest.mark.asyncio
    async def test_async_llm_selection_includes_secondary(
        self,
        mock_llm_client,
        bar_chart_config,
        sample_bar_data,
        mock_llm_attack_surface_response,
        mock_llm_strategy_response,
    ):
        """Should include secondary strategies in parameters."""
        mock_llm_client.generate_json.side_effect = [
            mock_llm_attack_surface_response,
            mock_llm_strategy_response,
        ]

        selector = LLMEnhancedSelector(llm_client=mock_llm_client)
        result = await selector._async_llm_selection(
            config=bar_chart_config,
            data=sample_bar_data,
            target_severity=0.6,
        )

        assert "secondary_strategies" in result.parameters
        assert "color_manipulation" in result.parameters["secondary_strategies"]

    def test_select_falls_back_on_llm_failure(
        self,
        mock_llm_client,
        sample_bar_data,
        bar_chart_config,
    ):
        """Should still return a valid strategy when LLM fails.

        LLMStrategySelector has its own internal fallback mechanism,
        so even when the LLM call fails, it returns a fallback result
        wrapped as llm_enhanced. This is correct behavior - the system
        is robust even when LLM is unavailable.
        """
        mock_llm_client.generate_json.side_effect = Exception("LLM unavailable")

        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        from src.agents.red_agent.agent import AttackSurface

        attack_surface = AttackSurface(
            axis_vulnerabilities=[{"type": "truncated_axis", "field": "value"}],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[
                {"type": "aspect_ratio", "current_ratio": 1.5, "can_distort": True}
            ],
        )

        result = selector.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
            data=sample_bar_data,
            config=bar_chart_config,
        )

        # Should still return a valid strategy
        assert isinstance(result, MisleadingStrategy)
        # LLMStrategySelector's internal fallback still wraps as llm_enhanced
        # but with low confidence indicating fallback was used
        assert result.details["confidence"] <= 0.5

    def test_select_without_data_uses_rule_based(self, mock_llm_client):
        """Should use rule-based when data/config not provided."""
        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        from src.agents.red_agent.agent import AttackSurface

        attack_surface = AttackSurface(
            axis_vulnerabilities=[{"type": "truncated_axis", "field": "value"}],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[
                {"type": "aspect_ratio", "current_ratio": 1.5, "can_distort": True}
            ],
        )

        result = selector.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )

        assert isinstance(result, MisleadingStrategy)
        # LLM was not called since no data/config provided
        mock_llm_client.generate_json.assert_not_called()

    def test_record_outcome(self, mock_llm_client):
        """Should forward outcome recording to LLMStrategySelector."""
        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        selector.record_outcome(
            strategy_type=MisleaderType.TRUNCATED_AXIS,
            severity=0.5,
            detected=False,
            detection_confidence=0.3,
        )

        perf = selector._llm_selector.performance_history[MisleaderType.TRUNCATED_AXIS]
        assert perf.attempts == 1
        assert perf.successes == 1

    def test_record_outcome_detected(self, mock_llm_client):
        """Should track detected outcomes as failures."""
        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        selector.record_outcome(
            strategy_type=MisleaderType.TRUNCATED_AXIS,
            severity=0.7,
            detected=True,
            detection_confidence=0.9,
        )

        perf = selector._llm_selector.performance_history[MisleaderType.TRUNCATED_AXIS]
        assert perf.attempts == 1
        assert perf.failures == 1
        assert perf.successes == 0

    def test_get_performance_summary(self, mock_llm_client):
        """Should return performance summary."""
        selector = LLMEnhancedSelector(llm_client=mock_llm_client)

        # Record some outcomes
        for _ in range(5):
            selector.record_outcome(
                strategy_type=MisleaderType.TRUNCATED_AXIS,
                severity=0.5,
                detected=False,
                detection_confidence=0.2,
            )

        summary = selector.get_performance_summary()
        assert MisleaderType.TRUNCATED_AXIS.value in summary
        assert summary[MisleaderType.TRUNCATED_AXIS.value]["success_rate"] == 1.0


# ===== End-to-End Integration =====


class TestRedAgentLLMEndToEnd:
    """End-to-end tests for Red Agent in llm_enhanced mode."""

    def test_generate_misleading_chart_with_llm(
        self,
        mock_llm_client,
        sample_bar_data,
        bar_chart_config,
        mock_llm_attack_surface_response,
        mock_llm_strategy_response,
    ):
        """Should generate a misleading chart using LLM-selected strategy."""
        mock_llm_client.generate_json.side_effect = [
            mock_llm_attack_surface_response,
            mock_llm_strategy_response,
        ]

        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        result = agent.generate_misleading_chart(
            data=sample_bar_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )

        assert result is not None
        assert result.misleader_type == MisleaderType.TRUNCATED_AXIS
        assert "selection_method" in result.manipulation_details
        assert result.manipulation_details["selection_method"] == "llm_enhanced"

    def test_generate_misleading_chart_llm_fallback(
        self,
        mock_llm_client,
        sample_bar_data,
        bar_chart_config,
    ):
        """Should still generate a chart when LLM fails.

        LLMStrategySelector has internal fallback, so even when LLM
        calls fail, it returns a valid (low-confidence) strategy.
        """
        mock_llm_client.generate_json.side_effect = Exception("Connection timeout")

        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        # Should not raise
        result = agent.generate_misleading_chart(
            data=sample_bar_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )

        assert result is not None
        # Fallback used - low confidence indicates degraded operation
        assert result.manipulation_details.get("confidence", 1.0) <= 0.5

    def test_update_records_performance(
        self,
        mock_llm_client,
        sample_bar_data,
        bar_chart_config,
        mock_llm_attack_surface_response,
        mock_llm_strategy_response,
        mock_detection_result,
    ):
        """Should record strategy performance when update is called."""
        mock_llm_client.generate_json.side_effect = [
            mock_llm_attack_surface_response,
            mock_llm_strategy_response,
        ]

        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        # Generate a chart (sets _last_strategy_type)
        agent.generate_misleading_chart(
            data=sample_bar_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )

        # Update with detection feedback
        agent.update(reward=-1.0, feedback=mock_detection_result)

        # Check that performance was recorded
        selector = agent.strategy_selector
        assert isinstance(selector, LLMEnhancedSelector)
        perf = selector._llm_selector.performance_history[MisleaderType.TRUNCATED_AXIS]
        assert perf.attempts == 1
        assert perf.failures == 1  # Detected

    def test_update_records_success(
        self,
        mock_llm_client,
        sample_bar_data,
        bar_chart_config,
        mock_llm_attack_surface_response,
        mock_llm_strategy_response,
    ):
        """Should record successful deception in performance tracker."""
        mock_llm_client.generate_json.side_effect = [
            mock_llm_attack_surface_response,
            mock_llm_strategy_response,
        ]

        config = RedAgentConfig(strategy_mode="llm_enhanced")
        agent = RedAgent(config=config, llm_client=mock_llm_client)

        # Generate a chart
        agent.generate_misleading_chart(
            data=sample_bar_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )

        # Update with success (Blue failed to detect)
        success_feedback = MagicMock()
        success_feedback.is_misleading = False
        success_feedback.confidence = 0.2
        agent.update(reward=1.0, feedback=success_feedback)

        selector = agent.strategy_selector
        assert isinstance(selector, LLMEnhancedSelector)
        perf = selector._llm_selector.performance_history[MisleaderType.TRUNCATED_AXIS]
        assert perf.attempts == 1
        assert perf.successes == 1  # Not detected


# ===== Rule-Based Backward Compatibility =====


class TestRuleBasedBackwardCompatibility:
    """Ensure rule-based mode still works with updated signatures."""

    def test_rule_based_ignores_extra_params(self, sample_bar_data, bar_chart_config):
        """Rule-based selector should work with new optional params."""
        config = RedAgentConfig(strategy_mode="rule_based")
        agent = RedAgent(config=config)

        result = agent.generate_misleading_chart(
            data=sample_bar_data,
            original_chart=bar_chart_config,
            target_severity=Severity.MODERATE,
        )

        assert result is not None

    def test_rule_based_update_no_perf_tracking(self):
        """Rule-based update should not try to record LLM performance."""
        config = RedAgentConfig(strategy_mode="rule_based")
        agent = RedAgent(config=config)

        feedback = MagicMock()
        feedback.is_misleading = True
        feedback.confidence = 0.9

        # Should not raise even though there's no LLM selector
        agent.update(reward=-1.0, feedback=feedback)


# ===== Ollama Integration Tests (Real LLM) =====


@pytest.fixture
def ollama_client():
    """Create a real OllamaClient pointing to qwen2.5:14b."""
    from src.llm.ollama_client import OllamaClient

    return OllamaClient(text_model=OLLAMA_MODEL)


@pytest.fixture
def integration_bar_data():
    """Bar chart data for integration tests."""
    return pd.DataFrame(
        {
            "category": ["Q1", "Q2", "Q3", "Q4"],
            "revenue": [120, 135, 128, 142],
        }
    )


@pytest.fixture
def integration_bar_config():
    """Bar chart config for integration tests."""
    return ChartConfig(
        chart_type="bar",
        title="Quarterly Revenue",
        x_field="category",
        y_field="revenue",
        x_axis=AxisConfig(field="category"),
        y_axis=AxisConfig(field="revenue", min_value=0),
    )


@pytest.mark.integration
class TestOllamaLLMStrategySelector:
    """Integration tests: LLMStrategySelector with real Ollama (qwen2.5:14b)."""

    @ollama_required
    @pytest.mark.asyncio
    async def test_analyze_attack_surface_returns_valid_result(
        self,
        ollama_client,
        integration_bar_config,
        integration_bar_data,
    ):
        """analyze_attack_surface() should call LLM and return AttackSurfaceAnalysis."""
        from src.agents.red_agent.llm_strategy import (
            AttackSurfaceAnalysis,
            LLMStrategySelector,
        )

        selector = LLMStrategySelector(
            llm_client=ollama_client,
            temperature=0.3,
        )

        result = await selector.analyze_attack_surface(
            config=integration_bar_config,
            data=integration_bar_data,
        )

        # Verify type
        assert isinstance(result, AttackSurfaceAnalysis)

        # Verify structure has expected fields populated
        assert result.chart_type == "bar"
        assert isinstance(result.vulnerability_score, float)
        assert 0.0 <= result.vulnerability_score <= 1.0
        assert isinstance(result.axis_vulnerabilities, list)
        assert isinstance(result.visual_vulnerabilities, list)
        assert isinstance(result.design_vulnerabilities, list)
        assert isinstance(result.recommended_attacks, list)
        assert isinstance(result.analysis_reasoning, str)

    @ollama_required
    @pytest.mark.asyncio
    async def test_recommend_strategy_returns_valid_result(
        self,
        ollama_client,
        integration_bar_config,
        integration_bar_data,
    ):
        """recommend_strategy() should call LLM and return StrategyRecommendation."""
        from src.agents.red_agent.llm_strategy import (
            LLMStrategySelector,
            StrategyRecommendation,
        )

        selector = LLMStrategySelector(
            llm_client=ollama_client,
            temperature=0.3,
        )

        # First get attack surface (real LLM call)
        attack_surface = await selector.analyze_attack_surface(
            config=integration_bar_config,
            data=integration_bar_data,
        )

        # Then get strategy recommendation (real LLM call)
        recommendation = await selector.select_strategy(
            attack_surface=attack_surface,
            target_severity=0.6,
            curriculum_level=1,
        )

        # Verify type
        assert isinstance(recommendation, StrategyRecommendation)

        # Verify primary strategy is a valid MisleaderType
        assert isinstance(recommendation.primary_strategy, MisleaderType)

        # Verify severity is reasonable
        assert isinstance(recommendation.severity, float)
        assert 0.0 <= recommendation.severity <= 1.0

        # Verify confidence
        assert isinstance(recommendation.confidence, float)
        assert 0.0 <= recommendation.confidence <= 1.0

        # Verify secondary strategies are valid
        assert isinstance(recommendation.secondary_strategies, list)
        for s in recommendation.secondary_strategies:
            assert isinstance(s, MisleaderType)

        # Verify deception level
        assert recommendation.expected_deception_level in (
            "subtle",
            "moderate",
            "obvious",
        )


@pytest.mark.integration
class TestOllamaRedAgentEndToEnd:
    """Integration tests: Full RedAgent flow with real Ollama."""

    @ollama_required
    def test_full_llm_enhanced_strategy_selection(
        self,
        ollama_client,
        integration_bar_data,
        integration_bar_config,
    ):
        """Complete full strategy selection in llm_enhanced mode."""
        config = RedAgentConfig(
            strategy_mode="llm_enhanced",
            llm_strategy_temperature=0.3,
        )
        agent = RedAgent(config=config, llm_client=ollama_client)

        assert isinstance(agent.strategy_selector, LLMEnhancedSelector)

        result = agent.generate_misleading_chart(
            data=integration_bar_data,
            original_chart=integration_bar_config,
            target_severity=Severity.MODERATE,
        )

        # Should get a valid MisleadingChart
        assert result is not None
        assert isinstance(result.misleader_type, MisleaderType)
        assert result.manipulation_details.get("selection_method") == "llm_enhanced"

        # Confidence should be > 0.3 (not a low-confidence fallback)
        assert result.manipulation_details.get("confidence", 0) > 0.3
