"""
Unit tests for per-type severity clamping (修9).

Verifies that _clamp_severity_for_type correctly constrains severity
to the [min_severity, max_severity] range from MISLEADER_TAXONOMY.

Key test cases from the spec:
- INVERTED_AXIS (min=0.5): input 0.3 should clamp to 0.5
- MISSING_AXIS_LABELS (max=0.5): input 0.9 should clamp to 0.5
"""

import pytest

from src.agents.red_agent.agent import RedAgent, RuleBasedSelector
from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType

# ========== _clamp_severity_for_type on RuleBasedSelector ==========


class TestClampSeverityForType:
    """Test RuleBasedSelector._clamp_severity_for_type (also used by Bandit)."""

    def test_inverted_axis_clamps_below_min(self):
        """INVERTED_AXIS min=0.5: input 0.3 should become 0.5."""
        result = RuleBasedSelector._clamp_severity_for_type(
            0.3, MisleaderType.INVERTED_AXIS
        )
        assert result == pytest.approx(0.5)

    def test_missing_axis_labels_clamps_above_max(self):
        """MISSING_AXIS_LABELS max=0.5: input 0.9 should become 0.5."""
        result = RuleBasedSelector._clamp_severity_for_type(
            0.9, MisleaderType.MISSING_AXIS_LABELS
        )
        assert result == pytest.approx(0.5)

    def test_truncated_axis_within_range_unchanged(self):
        """TRUNCATED_AXIS [0.2, 0.9]: input 0.6 should be unchanged."""
        result = RuleBasedSelector._clamp_severity_for_type(
            0.6, MisleaderType.TRUNCATED_AXIS
        )
        assert result == pytest.approx(0.6)

    def test_clamps_at_min(self):
        """Any type with min > 0: zero severity should clamp to min."""
        for mtype, metadata in MISLEADER_TAXONOMY.items():
            clamped = RuleBasedSelector._clamp_severity_for_type(0.0, mtype)
            assert (
                clamped >= metadata.min_severity
            ), f"{mtype.value}: expected clamped >= {metadata.min_severity}, got {clamped}"

    def test_clamps_at_max(self):
        """Any type with max < 1.0: max severity should clamp to max."""
        for mtype, metadata in MISLEADER_TAXONOMY.items():
            clamped = RuleBasedSelector._clamp_severity_for_type(1.0, mtype)
            assert (
                clamped <= metadata.max_severity
            ), f"{mtype.value}: expected clamped <= {metadata.max_severity}, got {clamped}"

    def test_unknown_type_passes_through(self):
        """Severity should pass through unchanged when type not in taxonomy."""
        # Simulate a type not in taxonomy by patching the locally imported module
        from unittest.mock import patch

        with patch("src.data.misleader_types.MISLEADER_TAXONOMY", {}):
            result = RuleBasedSelector._clamp_severity_for_type(
                0.3, MisleaderType.INVERTED_AXIS
            )
        # With empty taxonomy, should return original value
        assert result == pytest.approx(0.3)

    def test_exact_min_boundary(self):
        """Exactly at min should be accepted without change."""
        result = RuleBasedSelector._clamp_severity_for_type(
            0.5, MisleaderType.INVERTED_AXIS
        )
        assert result == pytest.approx(0.5)

    def test_exact_max_boundary(self):
        """Exactly at max should be accepted without change."""
        result = RuleBasedSelector._clamp_severity_for_type(
            0.5, MisleaderType.MISSING_AXIS_LABELS
        )
        assert result == pytest.approx(0.5)


# ========== RedAgent._clamp_severity_for_type mirrors RuleBasedSelector ==========


class TestRedAgentClampSeverity:
    def test_redagent_has_clamp_method(self):
        assert hasattr(RedAgent, "_clamp_severity_for_type")

    def test_redagent_clamp_inverted_axis(self):
        result = RedAgent._clamp_severity_for_type(0.3, MisleaderType.INVERTED_AXIS)
        assert result == pytest.approx(0.5)

    def test_redagent_clamp_missing_axis_labels(self):
        result = RedAgent._clamp_severity_for_type(
            0.9, MisleaderType.MISSING_AXIS_LABELS
        )
        assert result == pytest.approx(0.5)


# ========== BanditStrategySelector applies clamping ==========


class TestBanditSelectorClamping:
    """Test that BanditStrategySelector uses _clamp_severity_for_type."""

    def test_bandit_inherits_clamp_method(self):
        from src.agents.red_agent.bandit_selector import BanditStrategySelector

        # BanditStrategySelector extends RuleBasedSelector, so it inherits _clamp
        assert hasattr(BanditStrategySelector, "_clamp_severity_for_type")
        result = BanditStrategySelector._clamp_severity_for_type(
            0.3, MisleaderType.INVERTED_AXIS
        )
        assert result == pytest.approx(0.5)


# ========== Strategy selection applies clamping end-to-end ==========


class TestStrategySeverityClamped:
    """Integration test: selected strategies have severity within metadata range."""

    def _make_data(self):
        import numpy as np
        import pandas as pd

        np.random.seed(0)
        return pd.DataFrame(
            {
                "category": list("ABCDE") * 20,
                "value": np.random.uniform(50, 150, 100),
            }
        )

    def test_rule_based_strategy_severity_in_range(self):
        """Every strategy selected by RuleBasedSelector should respect taxonomy range."""
        import random

        from src.agents.red_agent.agent import AttackSurface, Severity
        from src.data.chart_config import ChartConfig

        random.seed(42)
        data = self._make_data()
        config = ChartConfig(chart_type="bar")
        config.y_field = "value"
        config.x_field = "category"

        selector = RuleBasedSelector()

        for _ in range(30):
            attack_surface = AttackSurface(
                axis_vulnerabilities=[
                    {"type": "inverted_axis", "applicable": True, "fields": ["y"]},
                    {"type": "missing_axis_labels", "applicable": True},
                    {
                        "type": "truncated_axis",
                        "field": "value",
                        "original_min": 0,
                        "data_min": 50,
                        "data_max": 150,
                        "potential_exaggeration": 3.0,
                    },
                ],
                encoding_vulnerabilities=[],
                type_vulnerabilities=[],
                scale_vulnerabilities=[],
            )
            strategy = selector.select(
                attack_surface=attack_surface,
                target_severity=Severity.SUBTLE,
                chart_type="bar",
                data=data,
                config=config,
            )
            mtype = strategy.misleader_type
            metadata = MISLEADER_TAXONOMY.get(mtype)
            if metadata:
                assert (
                    strategy.severity >= metadata.min_severity
                ), f"{mtype.value}: severity {strategy.severity:.3f} < min {metadata.min_severity}"
                assert (
                    strategy.severity <= metadata.max_severity
                ), f"{mtype.value}: severity {strategy.severity:.3f} > max {metadata.max_severity}"
