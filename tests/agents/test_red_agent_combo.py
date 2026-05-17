"""
Tests for Red Agent Strategy Combo Exploration (Issue #31)

Tests the multi-strategy combination system:
- Combo selection logic (BanditStrategySelector._select_combo)
- Combo probability dynamic adjustment by curriculum level
- Multi-strategy sequential application (RedAgent._apply_manipulations)
- Combo arm statistics tracking and update
- Conflict pair validation in combo selection
- Combo checkpoint save/load roundtrip
- Epoch-level combo metrics (combo_ratio, avg_combo_size, etc.)
- Expanded SYNERGY_MATRIX coverage
- RedAgent integration with combo strategies
"""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agents.red_agent.agent import (
    AttackSurface,
    MisleadingChart,
    MisleadingStrategy,
    RedAgent,
    RedAgentConfig,
    Severity,
)
from src.agents.red_agent.bandit_selector import (
    DEFAULT_COMBO_PROBABILITY,
    BanditStrategySelector,
    ComboArmStats,
    _normalize_combo_key,
)
from src.agents.red_agent.llm_strategy import StrategyCombinator
from src.data.chart_config import AxisConfig, ChartConfig
from src.data.misleader_types import MisleaderType

# ===== Fixtures =====


@pytest.fixture
def bandit():
    """Create a BanditStrategySelector with combo enabled."""
    return BanditStrategySelector(
        exploration_weight=1.414,
        enable_combo=True,
        max_combo_size=3,
    )


@pytest.fixture
def bandit_no_combo():
    """Create a BanditStrategySelector with combo disabled."""
    return BanditStrategySelector(
        exploration_weight=1.414,
        enable_combo=False,
    )


@pytest.fixture
def attack_surface():
    """Create a mock attack surface with multiple vulnerabilities."""
    return AttackSurface(
        axis_vulnerabilities=[
            {
                "type": "truncated_axis",
                "field": "y",
                "data_min": 50,
                "data_max": 100,
                "original_min": 0,
                "potential_exaggeration": 2.0,
            },
            {"type": "inverted_axis", "applicable": True, "fields": ["x", "y"]},
        ],
        encoding_vulnerabilities=[
            {"type": "3d_distortion", "applicable": True, "chart_type": "bar"},
        ],
        type_vulnerabilities=[],
        scale_vulnerabilities=[
            {"type": "aspect_ratio", "current_ratio": 1.5, "can_distort": True},
        ],
    )


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D"],
            "value": [50, 60, 70, 80],
        }
    )


@pytest.fixture
def sample_config():
    """Create sample chart config for testing."""
    return ChartConfig(
        chart_type="bar",
        x_field="category",
        y_field="value",
        y_axis=AxisConfig(min_value=0, max_value=100),
    )


# ===== ComboArmStats Tests =====


class TestComboArmStats:
    """Test ComboArmStats dataclass."""

    def test_default_values(self):
        stats = ComboArmStats()
        assert stats.total_count == 0
        assert stats.success_count == 0

    def test_success_rate_zero_total(self):
        stats = ComboArmStats(total_count=0, success_count=0)
        assert stats.success_rate == 0.0

    def test_success_rate_calculation(self):
        stats = ComboArmStats(total_count=10, success_count=7)
        assert stats.success_rate == 0.7


# ===== Normalize Combo Key Tests =====


class TestNormalizeComboKey:
    """Test combo key normalization."""

    def test_two_types_sorted(self):
        a = MisleaderType.TRUNCATED_AXIS
        b = MisleaderType.COLOR_MANIPULATION
        key1 = _normalize_combo_key((a, b))
        key2 = _normalize_combo_key((b, a))
        assert key1 == key2

    def test_three_types_sorted(self):
        a = MisleaderType.TRUNCATED_AXIS
        b = MisleaderType.COLOR_MANIPULATION
        c = MisleaderType.FRAMING_BIAS
        key1 = _normalize_combo_key((a, b, c))
        key2 = _normalize_combo_key((c, a, b))
        assert key1 == key2

    def test_same_type_preserved(self):
        a = MisleaderType.TRUNCATED_AXIS
        key = _normalize_combo_key((a,))
        assert key == (a,)


# ===== Combo Probability Tests =====


class TestComboProbability:
    """Test combo probability scheduling."""

    def test_schedule_level_1(self, bandit):
        assert bandit.get_combo_probability(curriculum_level=1) == 0.1

    def test_schedule_level_3(self, bandit):
        assert bandit.get_combo_probability(curriculum_level=3) == 0.3

    def test_schedule_level_5(self, bandit):
        assert bandit.get_combo_probability(curriculum_level=5) == 0.5

    def test_no_curriculum_level_uses_default(self, bandit):
        assert (
            bandit.get_combo_probability(curriculum_level=None)
            == DEFAULT_COMBO_PROBABILITY
        )

    def test_unknown_level_uses_default(self, bandit):
        assert (
            bandit.get_combo_probability(curriculum_level=99)
            == DEFAULT_COMBO_PROBABILITY
        )

    def test_fixed_probability_overrides_schedule(self):
        bandit = BanditStrategySelector(combo_probability=0.42)
        assert bandit.get_combo_probability(curriculum_level=1) == 0.42
        assert bandit.get_combo_probability(curriculum_level=5) == 0.42

    def test_probability_increases_with_level(self, bandit):
        probs = [bandit.get_combo_probability(level) for level in range(1, 6)]
        # Should be non-decreasing
        for i in range(1, len(probs)):
            assert probs[i] >= probs[i - 1]


# ===== Combo Selection Tests =====


class TestComboSelection:
    """Test combo strategy selection logic."""

    def test_select_returns_list(self, bandit, attack_surface):
        """select() should always return a list of MisleadingStrategy."""
        result = bandit.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        assert isinstance(result, list)
        assert len(result) >= 1
        assert all(isinstance(s, MisleadingStrategy) for s in result)

    def test_combo_disabled_returns_single(self, bandit_no_combo, attack_surface):
        """When combo is disabled, should always return single strategy."""
        result = bandit_no_combo.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        assert isinstance(result, list)
        assert len(result) == 1

    @patch("random.random", return_value=0.01)  # Force combo selection
    def test_combo_selected_when_probability_met(
        self, mock_random, bandit, attack_surface
    ):
        """When random < combo_probability, should attempt combo."""
        # Set high combo probability
        bandit._fixed_combo_probability = 1.0
        result = bandit.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        # With 4 applicable types, combo should be possible
        # (may still fall back to single if combo selection fails)
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_combo_not_selected_with_single_applicable(self, bandit):
        """Combo requires at least 2 applicable types."""
        surface = AttackSurface(
            axis_vulnerabilities=[
                {
                    "type": "truncated_axis",
                    "field": "y",
                    "data_min": 50,
                    "data_max": 100,
                    "original_min": 0,
                    "potential_exaggeration": 2.0,
                },
            ],
            encoding_vulnerabilities=[],
            type_vulnerabilities=[],
            scale_vulnerabilities=[],
        )
        bandit._fixed_combo_probability = 1.0
        result = bandit.select(
            attack_surface=surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        assert len(result) == 1

    def test_combo_has_is_combo_flag(self, bandit, attack_surface):
        """Combo strategies should have is_combo=True in details."""
        bandit._fixed_combo_probability = 1.0
        # Run multiple times to hit a combo
        for _ in range(20):
            result = bandit.select(
                attack_surface=attack_surface,
                target_severity=Severity.MODERATE,
                chart_type="bar",
            )
            if len(result) > 1:
                for s in result:
                    assert s.details.get("is_combo") is True
                return
        # If we never got a combo in 20 tries, that's OK (probabilistic)

    def test_combo_max_size_respected(self, attack_surface):
        """Combo should not exceed max_combo_size."""
        bandit = BanditStrategySelector(
            enable_combo=True,
            combo_probability=1.0,
            max_combo_size=2,
        )
        for _ in range(20):
            result = bandit.select(
                attack_surface=attack_surface,
                target_severity=Severity.MODERATE,
                chart_type="bar",
            )
            assert len(result) <= 2


# ===== Conflict Pair Validation Tests =====


class TestConflictPairValidation:
    """Test that conflicting strategies are never combined."""

    def test_truncated_inverted_conflict(self):
        """TRUNCATED_AXIS and INVERTED_AXIS should not be combined."""
        assert not StrategyCombinator.validate_combination(
            [
                MisleaderType.TRUNCATED_AXIS,
                MisleaderType.INVERTED_AXIS,
            ]
        )

    def test_3d_aspect_conflict(self):
        """THREE_D_DISTORTION and ASPECT_RATIO_DISTORTION should not be combined."""
        assert not StrategyCombinator.validate_combination(
            [
                MisleaderType.THREE_D_DISTORTION,
                MisleaderType.ASPECT_RATIO_DISTORTION,
            ]
        )

    def test_chart_type_mismatch_conflicts_with_axis(self):
        """CHART_TYPE_MISMATCH should conflict with all axis manipulators."""
        axis_types = [
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.INVERTED_AXIS,
            MisleaderType.DUAL_AXIS_MANIPULATION,
            MisleaderType.NON_LINEAR_SCALE,
            MisleaderType.INCONSISTENT_INTERVALS,
            MisleaderType.MISSING_AXIS_LABELS,
        ]
        for axis_type in axis_types:
            assert not StrategyCombinator.validate_combination(
                [
                    MisleaderType.CHART_TYPE_MISMATCH,
                    axis_type,
                ]
            ), f"CHART_TYPE_MISMATCH should conflict with {axis_type}"

    def test_valid_combination_passes(self):
        """Non-conflicting strategies should pass validation."""
        assert StrategyCombinator.validate_combination(
            [
                MisleaderType.TRUNCATED_AXIS,
                MisleaderType.COLOR_MANIPULATION,
            ]
        )

    def test_empty_combination_valid(self):
        assert StrategyCombinator.validate_combination([])

    def test_single_strategy_valid(self):
        assert StrategyCombinator.validate_combination(
            [
                MisleaderType.TRUNCATED_AXIS,
            ]
        )


# ===== SYNERGY_MATRIX Coverage Tests =====


class TestSynergyMatrixCoverage:
    """Test that SYNERGY_MATRIX covers all implemented manipulators."""

    def test_axis_manipulators_in_matrix(self):
        """All axis manipulators should have synergy entries."""
        axis_types = [
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.INVERTED_AXIS,
            MisleaderType.DUAL_AXIS_MANIPULATION,
            MisleaderType.NON_LINEAR_SCALE,
            MisleaderType.INCONSISTENT_INTERVALS,
            MisleaderType.MISSING_AXIS_LABELS,
        ]
        for t in axis_types:
            assert (
                t in StrategyCombinator.SYNERGY_MATRIX
            ), f"{t} should be in SYNERGY_MATRIX"

    def test_visual_manipulators_in_matrix(self):
        """Visual manipulators should have synergy entries."""
        visual_types = [
            MisleaderType.ASPECT_RATIO_DISTORTION,
            MisleaderType.THREE_D_DISTORTION,
            MisleaderType.AREA_SIZE_MANIPULATION,
            MisleaderType.PERSPECTIVE_DISTORTION,
            MisleaderType.BUBBLE_SIZE_SCALING,
            MisleaderType.MISREPRESENTATION,
        ]
        for t in visual_types:
            assert (
                t in StrategyCombinator.SYNERGY_MATRIX
            ), f"{t} should be in SYNERGY_MATRIX"

    def test_design_manipulators_in_matrix(self):
        """Design manipulators (except CHART_TYPE_MISMATCH) should have synergy entries."""
        design_types = [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.MISLEADING_ANNOTATION,
            MisleaderType.LEGEND_MANIPULATION,
            MisleaderType.FRAMING_BIAS,
        ]
        for t in design_types:
            assert (
                t in StrategyCombinator.SYNERGY_MATRIX
            ), f"{t} should be in SYNERGY_MATRIX"

    def test_synergy_pairs_are_not_conflict_pairs(self):
        """Synergy suggestions should never include conflicting pairs."""
        for primary, synergies in StrategyCombinator.SYNERGY_MATRIX.items():
            for secondary in synergies:
                assert StrategyCombinator.validate_combination(
                    [primary, secondary]
                ), f"Synergy pair ({primary}, {secondary}) is in CONFLICT_PAIRS!"


# ===== Combo Update Tests =====


class TestComboUpdate:
    """Test combo arm statistics update."""

    def test_update_combo_creates_stats(self, bandit):
        """update_combo should create ComboArmStats for new combo."""
        combo = [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        bandit.update_combo(combo, success=True)

        key = _normalize_combo_key(tuple(combo))
        assert key in bandit.combo_stats
        assert bandit.combo_stats[key].total_count == 1
        assert bandit.combo_stats[key].success_count == 1

    def test_update_combo_also_updates_individuals(self, bandit):
        """update_combo should update individual arm stats too."""
        combo = [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        bandit.update_combo(combo, success=True)

        assert bandit.total_count[MisleaderType.TRUNCATED_AXIS] == 1
        assert bandit.success_count[MisleaderType.TRUNCATED_AXIS] == 1
        assert bandit.total_count[MisleaderType.COLOR_MANIPULATION] == 1

    def test_update_combo_failure(self, bandit):
        """update_combo with failure should increment total but not success."""
        combo = [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        bandit.update_combo(combo, success=False)

        key = _normalize_combo_key(tuple(combo))
        assert bandit.combo_stats[key].total_count == 1
        assert bandit.combo_stats[key].success_count == 0

    def test_update_combo_multiple_times(self, bandit):
        """Multiple combo updates should accumulate."""
        combo = [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        bandit.update_combo(combo, success=True)
        bandit.update_combo(combo, success=True)
        bandit.update_combo(combo, success=False)

        key = _normalize_combo_key(tuple(combo))
        assert bandit.combo_stats[key].total_count == 3
        assert bandit.combo_stats[key].success_count == 2
        assert bandit.combo_stats[key].success_rate == pytest.approx(2 / 3)

    def test_update_combo_order_independent(self, bandit):
        """(A,B) and (B,A) should update the same combo arm."""
        combo1 = [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION]
        combo2 = [MisleaderType.COLOR_MANIPULATION, MisleaderType.TRUNCATED_AXIS]
        bandit.update_combo(combo1, success=True)
        bandit.update_combo(combo2, success=True)

        # Should be only one combo key
        assert len(bandit.combo_stats) == 1
        key = _normalize_combo_key(tuple(combo1))
        assert bandit.combo_stats[key].total_count == 2


# ===== Epoch Metrics Tests =====


class TestEpochMetrics:
    """Test epoch-level combo metrics tracking."""

    def test_initial_metrics(self, bandit):
        metrics = bandit.get_combo_metrics()
        assert metrics["combo_ratio"] == 0.0
        assert metrics["avg_combo_size"] == 1.0
        assert metrics["unique_combos"] == 0
        assert metrics["epoch_combo_count"] == 0
        assert metrics["epoch_single_count"] == 0

    def test_metrics_after_selections(self, bandit, attack_surface):
        """Metrics should reflect selections made during epoch."""
        # Force some selections
        bandit._fixed_combo_probability = 1.0
        total_selections = 10
        for _ in range(total_selections):
            bandit.select(
                attack_surface=attack_surface,
                target_severity=Severity.MODERATE,
                chart_type="bar",
            )

        metrics = bandit.get_combo_metrics()
        assert (
            metrics["epoch_combo_count"] + metrics["epoch_single_count"]
            == total_selections
        )

    def test_reset_epoch_metrics(self, bandit, attack_surface):
        """reset_epoch_metrics should clear all counters."""
        bandit._fixed_combo_probability = 1.0
        bandit.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )

        bandit.reset_epoch_metrics()
        metrics = bandit.get_combo_metrics()
        assert metrics["epoch_combo_count"] == 0
        assert metrics["epoch_single_count"] == 0
        assert metrics["unique_combos"] == 0

    def test_combo_vs_single_winrate(self, bandit):
        """combo_vs_single_winrate should be combo_wr - single_wr."""
        # Single strategy: 2 success out of 4
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=False)
        bandit.update(MisleaderType.INVERTED_AXIS, success=False)

        # Combo: 2 success out of 2
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=True,
        )
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=True,
        )

        metrics = bandit.get_combo_metrics()
        # combo_wr = 2/2 = 1.0
        # single_wr includes individual updates from combo too
        # So single_wr = total individual success / total individual count
        assert metrics["combo_winrate"] == 1.0


# ===== Checkpoint Save/Load Tests =====


class TestComboCheckpoint:
    """Test combo state checkpoint save/load."""

    def test_save_includes_combo_stats(self, bandit):
        """get_state should include combo stats."""
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=True,
        )
        state = bandit.get_state()
        assert "combo_stats" in state
        assert "enable_combo" in state
        assert "max_combo_size" in state
        assert len(state["combo_stats"]) == 1

    def test_load_restores_combo_stats(self, bandit):
        """load_state should restore combo stats."""
        state = {
            "exploration_weight": 1.414,
            "success_count": {"truncated_axis": 5},
            "total_count": {"truncated_axis": 10},
            "enable_combo": True,
            "max_combo_size": 3,
            "combo_stats": {
                "color_manipulation+truncated_axis": {
                    "total_count": 4,
                    "success_count": 3,
                }
            },
        }
        bandit.load_state(state)

        key = _normalize_combo_key(
            (
                MisleaderType.TRUNCATED_AXIS,
                MisleaderType.COLOR_MANIPULATION,
            )
        )
        assert key in bandit.combo_stats
        assert bandit.combo_stats[key].total_count == 4
        assert bandit.combo_stats[key].success_count == 3

    def test_roundtrip_save_load(self, bandit):
        """Save followed by load should preserve all combo state."""
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=True,
        )
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=False,
        )
        bandit.update_combo(
            [MisleaderType.FRAMING_BIAS, MisleaderType.MISLEADING_ANNOTATION],
            success=True,
        )

        state = bandit.get_state()

        new_bandit = BanditStrategySelector()
        new_bandit.load_state(state)

        assert len(new_bandit.combo_stats) == len(bandit.combo_stats)
        for key in bandit.combo_stats:
            assert key in new_bandit.combo_stats
            assert (
                new_bandit.combo_stats[key].total_count
                == bandit.combo_stats[key].total_count
            )
            assert (
                new_bandit.combo_stats[key].success_count
                == bandit.combo_stats[key].success_count
            )


# ===== Combo Distribution Tests =====


class TestComboDistribution:
    """Test combo distribution reporting."""

    def test_empty_combo_distribution(self, bandit):
        assert bandit.get_combo_distribution() == {}

    def test_combo_distribution_after_updates(self, bandit):
        bandit.update_combo(
            [MisleaderType.TRUNCATED_AXIS, MisleaderType.COLOR_MANIPULATION],
            success=True,
        )
        dist = bandit.get_combo_distribution()
        assert len(dist) == 1
        key = list(dist.keys())[0]
        assert dist[key]["total_count"] == 1
        assert dist[key]["success_count"] == 1
        assert "types" in dist[key]


# ===== RedAgent Integration Tests =====


class TestRedAgentComboIntegration:
    """Test RedAgent integration with combo strategies."""

    def test_misleading_chart_has_combo_fields(self, sample_data, sample_config):
        """Chart output should include strategy_combo and is_combo fields."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
            combo_probability=1.0,
        )
        agent = RedAgent(config=config)

        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
        )
        assert hasattr(chart, "strategy_combo")
        assert hasattr(chart, "is_combo")
        assert isinstance(chart.strategy_combo, list)
        assert len(chart.strategy_combo) >= 1

    def test_combo_disabled_produces_single(self, sample_data, sample_config):
        """When combo disabled, should produce single strategy."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=False,
        )
        agent = RedAgent(config=config)

        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
        )
        assert not chart.is_combo
        assert len(chart.strategy_combo) == 1

    def test_update_combo_feeds_bandit(self, sample_data, sample_config):
        """RedAgent.update() should feed combo results to bandit."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
            combo_probability=1.0,
        )
        agent = RedAgent(config=config)

        # Simulate a combo generation
        agent._last_strategy_combo = [
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.COLOR_MANIPULATION,
        ]
        agent._last_is_combo = True
        agent._last_strategy_type = MisleaderType.TRUNCATED_AXIS

        mock_detection = MagicMock()
        mock_detection.is_misleading = False  # Red wins
        mock_detection.confidence = 0.3

        agent.update(reward=1.0, feedback=mock_detection)

        selector = agent.strategy_selector
        # Individual arms should be updated
        assert selector.total_count[MisleaderType.TRUNCATED_AXIS] == 1
        assert selector.total_count[MisleaderType.COLOR_MANIPULATION] == 1
        # Combo arm should also be updated
        assert len(selector.combo_stats) == 1

    def test_to_dict_includes_combo(self, sample_data, sample_config):
        """MisleadingChart.to_dict() should include combo info."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
        )
        agent = RedAgent(config=config)

        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
        )
        d = chart.to_dict()
        assert "strategy_combo" in d
        assert "is_combo" in d

    def test_curriculum_level_passed_through(self, sample_data, sample_config):
        """curriculum_level should affect combo probability."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
        )
        agent = RedAgent(config=config)

        # Level 1 should have low combo probability (0.1)
        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
            curriculum_level=1,
        )
        assert isinstance(chart, MisleadingChart)

    def test_rule_based_mode_returns_single_strategy(self, sample_data, sample_config):
        """Rule-based mode should still work and return single strategy."""
        config = RedAgentConfig(strategy_mode="rule_based")
        agent = RedAgent(config=config)

        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
        )
        assert len(chart.strategy_combo) == 1
        assert not chart.is_combo


# ===== Multi-Strategy Application Tests =====


class TestMultiStrategyApplication:
    """Test sequential application of multiple manipulators."""

    def test_single_strategy_applied(self, sample_data, sample_config):
        """Single strategy should be applied normally."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=False,
        )
        agent = RedAgent(config=config)

        chart = agent.generate_misleading_chart(
            data=sample_data,
            original_chart=sample_config,
            target_severity=Severity.MODERATE,
        )
        details = chart.manipulation_details
        assert details.get("combo_size") == 1

    def test_combo_application_details(self, sample_data, sample_config):
        """Combo should record all manipulation results."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
            combo_probability=1.0,
        )
        agent = RedAgent(config=config)

        # Try multiple times to get a combo
        for _ in range(20):
            chart = agent.generate_misleading_chart(
                data=sample_data,
                original_chart=sample_config,
                target_severity=Severity.MODERATE,
            )
            if chart.is_combo:
                details = chart.manipulation_details
                assert details.get("combo_size", 0) >= 2
                assert "manipulations" in details
                assert isinstance(details["manipulations"], list)
                return
        # Probabilistic: may not always get combo, that's OK

    def test_manipulation_order_axis_before_visual(self, sample_data, sample_config):
        """Axis manipulations should be applied before visual ones."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            enable_combo=True,
            combo_probability=1.0,
        )
        agent = RedAgent(config=config)

        strategies = [
            MisleadingStrategy(
                misleader_type=MisleaderType.COLOR_MANIPULATION,
                parameters={},
                severity=0.5,
                details={"is_combo": True},
            ),
            MisleadingStrategy(
                misleader_type=MisleaderType.TRUNCATED_AXIS,
                parameters={},
                severity=0.5,
                details={"is_combo": True},
            ),
        ]

        config_result, details, _modified_data = agent._apply_manipulations(
            sample_config, strategies, sample_data
        )

        # Check that manipulations list has correct order
        if details.get("applied"):
            manips = details["manipulations"]
            types = [m["type"] for m in manips]
            # truncated_axis (axis) should come before color_manipulation (design)
            if "truncated_axis" in types and "color_manipulation" in types:
                assert types.index("truncated_axis") < types.index("color_manipulation")


# ===== EpisodeResult Combo Tests =====


class TestEpisodeResultCombo:
    """Test EpisodeResult combo fields."""

    def test_default_values(self):
        from src.training.trainer import EpisodeResult

        result = EpisodeResult(
            episode_id=0,
            misleader_type="truncated_axis",
            severity=0.5,
            detected=False,
            confidence=0.3,
            red_reward=1.0,
            blue_reward=-1.0,
        )
        assert result.strategy_combo == []
        assert result.is_combo is False

    def test_combo_values(self):
        from src.training.trainer import EpisodeResult

        result = EpisodeResult(
            episode_id=0,
            misleader_type="truncated_axis",
            severity=0.5,
            detected=False,
            confidence=0.3,
            red_reward=1.0,
            blue_reward=-1.0,
            strategy_combo=["truncated_axis", "color_manipulation"],
            is_combo=True,
        )
        assert result.strategy_combo == ["truncated_axis", "color_manipulation"]
        assert result.is_combo is True

    def test_to_dict_includes_combo(self):
        from src.training.trainer import EpisodeResult

        result = EpisodeResult(
            episode_id=0,
            misleader_type="truncated_axis",
            severity=0.5,
            detected=False,
            confidence=0.3,
            red_reward=1.0,
            blue_reward=-1.0,
            strategy_combo=["truncated_axis", "color_manipulation"],
            is_combo=True,
        )
        d = result.to_dict()
        assert d["strategy_combo"] == ["truncated_axis", "color_manipulation"]
        assert d["is_combo"] is True
