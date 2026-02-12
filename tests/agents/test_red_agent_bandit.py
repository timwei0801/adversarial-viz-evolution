"""
Tests for Red Agent Bandit Strategy Selector (Issue #29)

Tests the BanditStrategySelector (UCB1 algorithm):
- UCB1 score calculation correctness
- Exploration behavior (untried strategies prioritized)
- Exploitation behavior (high-reward strategies preferred)
- Update logic (success/failure tracking)
- State serialization (checkpoint save/load)
- Integration with RedAgent in bandit mode
"""

import math
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.agents.red_agent.agent import AttackSurface, RedAgent, RedAgentConfig, Severity
from src.agents.red_agent.bandit_selector import (
    BanditStrategySelector,
    PolicyNetworkSelector,
)
from src.data.chart_config import AxisConfig, ChartConfig
from src.data.misleader_types import MisleaderType

# ===== Fixtures =====


@pytest.fixture
def bandit():
    """Create a BanditStrategySelector with default settings."""
    return BanditStrategySelector(exploration_weight=1.414)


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


# ===== UCB1 Score Calculation Tests =====


class TestUCB1ScoreCalculation:
    """Test UCB1 score calculation correctness."""

    def test_untried_strategy_returns_infinity(self, bandit):
        """Untried strategies should return infinity (explore first)."""
        score = bandit._ucb_score(MisleaderType.TRUNCATED_AXIS, total_n=10)
        assert score == float("inf")

    def test_ucb_score_formula(self, bandit):
        """UCB1 score should match the formula: mean + c*sqrt(ln(N)/n)."""
        strategy = MisleaderType.TRUNCATED_AXIS
        bandit.success_count[strategy] = 3
        bandit.total_count[strategy] = 5

        total_n = 20
        expected_mean = 3 / 5  # 0.6
        expected_exploration = 1.414 * math.sqrt(math.log(total_n) / 5)
        expected_score = expected_mean + expected_exploration

        actual_score = bandit._ucb_score(strategy, total_n)
        assert abs(actual_score - expected_score) < 1e-10

    def test_zero_success_rate_still_has_exploration_bonus(self, bandit):
        """Strategy with 0% success rate still gets exploration bonus."""
        strategy = MisleaderType.INVERTED_AXIS
        bandit.success_count[strategy] = 0
        bandit.total_count[strategy] = 3

        score = bandit._ucb_score(strategy, total_n=10)
        # mean = 0, but exploration > 0
        assert score > 0

    def test_perfect_success_rate_has_high_score(self, bandit):
        """Strategy with 100% success rate should have high score."""
        strategy = MisleaderType.TRUNCATED_AXIS
        bandit.success_count[strategy] = 10
        bandit.total_count[strategy] = 10

        score = bandit._ucb_score(strategy, total_n=20)
        # mean = 1.0 + exploration bonus
        assert score > 1.0

    def test_custom_exploration_weight(self):
        """Different exploration weights should change scores."""
        low_explore = BanditStrategySelector(exploration_weight=0.5)
        high_explore = BanditStrategySelector(exploration_weight=2.0)

        strategy = MisleaderType.TRUNCATED_AXIS
        for b in [low_explore, high_explore]:
            b.success_count[strategy] = 5
            b.total_count[strategy] = 10

        score_low = low_explore._ucb_score(strategy, total_n=20)
        score_high = high_explore._ucb_score(strategy, total_n=20)

        # Higher exploration weight → higher score
        assert score_high > score_low


# ===== Exploration Behavior Tests =====


class TestExplorationBehavior:
    """Test that UCB1 properly explores untried strategies."""

    def test_untried_strategy_selected_first(self, bandit, attack_surface):
        """Untried strategies should be selected over tried ones."""
        # Mark some as tried
        bandit.success_count[MisleaderType.TRUNCATED_AXIS] = 5
        bandit.total_count[MisleaderType.TRUNCATED_AXIS] = 10
        bandit.success_count[MisleaderType.INVERTED_AXIS] = 3
        bandit.total_count[MisleaderType.INVERTED_AXIS] = 10

        # Only TRUNCATED_AXIS and INVERTED_AXIS are tried
        # ASPECT_RATIO_DISTORTION and THREE_D_DISTORTION are untried
        strategies = bandit.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        # select() now returns a list; primary strategy is first
        assert isinstance(strategies, list)
        assert strategies[0].misleader_type in [
            MisleaderType.ASPECT_RATIO_DISTORTION,
            MisleaderType.THREE_D_DISTORTION,
        ]

    def test_all_tried_selects_best_ucb(self, bandit):
        """When all strategies are tried, should select best UCB score."""
        types = [MisleaderType.TRUNCATED_AXIS, MisleaderType.INVERTED_AXIS]

        # TRUNCATED_AXIS: high success rate
        bandit.success_count[MisleaderType.TRUNCATED_AXIS] = 8
        bandit.total_count[MisleaderType.TRUNCATED_AXIS] = 10
        # INVERTED_AXIS: low success rate, many tries
        bandit.success_count[MisleaderType.INVERTED_AXIS] = 1
        bandit.total_count[MisleaderType.INVERTED_AXIS] = 10

        selected = bandit._ucb1_select(types)
        assert selected == MisleaderType.TRUNCATED_AXIS


# ===== Update Logic Tests =====


class TestUpdateLogic:
    """Test that update() correctly tracks success/failure."""

    def test_success_updates_counts(self, bandit):
        """Successful strategy should increment both counts."""
        strategy = MisleaderType.TRUNCATED_AXIS
        bandit.update(strategy, success=True)

        assert bandit.total_count[strategy] == 1
        assert bandit.success_count[strategy] == 1

    def test_failure_updates_total_only(self, bandit):
        """Failed strategy should only increment total count."""
        strategy = MisleaderType.TRUNCATED_AXIS
        bandit.update(strategy, success=False)

        assert bandit.total_count[strategy] == 1
        assert bandit.success_count.get(strategy, 0) == 0

    def test_multiple_updates(self, bandit):
        """Multiple updates should correctly track cumulative stats."""
        strategy = MisleaderType.TRUNCATED_AXIS

        # 3 successes, 2 failures
        for _ in range(3):
            bandit.update(strategy, success=True)
        for _ in range(2):
            bandit.update(strategy, success=False)

        assert bandit.total_count[strategy] == 5
        assert bandit.success_count[strategy] == 3

    def test_independent_strategy_tracking(self, bandit):
        """Different strategies should be tracked independently."""
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.INVERTED_AXIS, success=False)

        assert bandit.total_count[MisleaderType.TRUNCATED_AXIS] == 2
        assert bandit.success_count[MisleaderType.TRUNCATED_AXIS] == 2
        assert bandit.total_count[MisleaderType.INVERTED_AXIS] == 1
        assert bandit.success_count.get(MisleaderType.INVERTED_AXIS, 0) == 0


# ===== Strategy Distribution Tests =====


class TestStrategyDistribution:
    """Test strategy distribution reporting."""

    def test_empty_distribution(self, bandit):
        """Empty bandit should return empty distribution."""
        dist = bandit.get_strategy_distribution()
        assert dist == {}

    def test_distribution_after_updates(self, bandit):
        """Distribution should reflect update history."""
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=False)
        bandit.update(MisleaderType.INVERTED_AXIS, success=True)

        dist = bandit.get_strategy_distribution()
        assert "truncated_axis" in dist
        assert dist["truncated_axis"]["total_count"] == 2
        assert dist["truncated_axis"]["success_count"] == 1
        assert dist["truncated_axis"]["success_rate"] == 0.5

        assert "inverted_axis" in dist
        assert dist["inverted_axis"]["success_rate"] == 1.0


# ===== Checkpoint Save/Load Tests =====


class TestCheckpointSaveLoad:
    """Test state serialization and deserialization."""

    def test_save_state(self, bandit):
        """get_state should return serializable dictionary."""
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.INVERTED_AXIS, success=False)

        state = bandit.get_state()
        assert "exploration_weight" in state
        assert "success_count" in state
        assert "total_count" in state
        # Keys should be string values (serializable)
        assert "truncated_axis" in state["total_count"]

    def test_load_state(self, bandit):
        """load_state should restore bandit to saved state."""
        state = {
            "exploration_weight": 2.0,
            "success_count": {"truncated_axis": 5, "inverted_axis": 3},
            "total_count": {"truncated_axis": 10, "inverted_axis": 8},
        }

        bandit.load_state(state)

        assert bandit.exploration_weight == 2.0
        assert bandit.success_count[MisleaderType.TRUNCATED_AXIS] == 5
        assert bandit.total_count[MisleaderType.INVERTED_AXIS] == 8

    def test_roundtrip_save_load(self, bandit):
        """Save followed by load should reproduce exact state."""
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=True)
        bandit.update(MisleaderType.TRUNCATED_AXIS, success=False)
        bandit.update(MisleaderType.INVERTED_AXIS, success=True)

        state = bandit.get_state()

        new_bandit = BanditStrategySelector()
        new_bandit.load_state(state)

        assert new_bandit.success_count == bandit.success_count
        assert new_bandit.total_count == bandit.total_count
        assert new_bandit.exploration_weight == bandit.exploration_weight


# ===== RedAgent Integration Tests =====


class TestRedAgentBanditIntegration:
    """Test BanditStrategySelector integration with RedAgent."""

    def test_init_bandit_mode(self):
        """Verify RedAgent initializes with BanditStrategySelector in bandit mode."""
        config = RedAgentConfig(strategy_mode="bandit")
        agent = RedAgent(config=config)
        assert isinstance(agent.strategy_selector, BanditStrategySelector)

    def test_bandit_mode_with_custom_exploration(self):
        """Custom exploration weight should be passed through."""
        config = RedAgentConfig(
            strategy_mode="bandit",
            bandit_exploration_weight=2.0,
        )
        agent = RedAgent(config=config)
        assert agent.strategy_selector.exploration_weight == 2.0

    def test_update_feeds_bandit(self, sample_data, sample_config):
        """RedAgent.update() should feed results to BanditStrategySelector."""
        config = RedAgentConfig(strategy_mode="bandit")
        agent = RedAgent(config=config)

        # Simulate a generation to set _last_strategy_type
        agent._last_strategy_type = MisleaderType.TRUNCATED_AXIS
        agent._last_severity = 0.6

        # Simulate detection result
        mock_detection = MagicMock()
        mock_detection.is_misleading = False  # Blue missed → Red wins
        mock_detection.confidence = 0.3

        agent.update(reward=1.0, feedback=mock_detection)

        # Bandit should have recorded a success
        selector = agent.strategy_selector
        assert selector.total_count[MisleaderType.TRUNCATED_AXIS] == 1
        assert selector.success_count[MisleaderType.TRUNCATED_AXIS] == 1

    def test_update_detected_feeds_failure(self):
        """When Blue detects, bandit should record failure."""
        config = RedAgentConfig(strategy_mode="bandit")
        agent = RedAgent(config=config)

        agent._last_strategy_type = MisleaderType.TRUNCATED_AXIS
        agent._last_severity = 0.6

        mock_detection = MagicMock()
        mock_detection.is_misleading = True  # Blue detected → Red loses
        mock_detection.confidence = 0.9

        agent.update(reward=-0.5, feedback=mock_detection)

        selector = agent.strategy_selector
        assert selector.total_count[MisleaderType.TRUNCATED_AXIS] == 1
        assert selector.success_count.get(MisleaderType.TRUNCATED_AXIS, 0) == 0

    def test_checkpoint_roundtrip(self, tmp_path):
        """Verify checkpoint save/load preserves bandit state."""
        config = RedAgentConfig(strategy_mode="bandit")
        agent = RedAgent(config=config)

        # Add some bandit history
        agent._last_strategy_type = MisleaderType.TRUNCATED_AXIS
        mock_det = MagicMock()
        mock_det.is_misleading = False
        mock_det.confidence = 0.3
        agent.update(reward=1.0, feedback=mock_det)

        # Save checkpoint
        checkpoint_path = tmp_path / "test_checkpoint"
        agent.save_checkpoint(checkpoint_path)

        # Create new agent and load
        new_agent = RedAgent(config=RedAgentConfig(strategy_mode="bandit"))
        new_agent.load_checkpoint(checkpoint_path)

        # Verify bandit state restored
        assert (
            new_agent.strategy_selector.total_count[MisleaderType.TRUNCATED_AXIS] == 1
        )

    def test_rule_based_mode_unaffected(self):
        """Rule-based mode should still work as before."""
        config = RedAgentConfig(strategy_mode="rule_based")
        agent = RedAgent(config=config)
        # Should NOT be a BanditStrategySelector
        assert not isinstance(agent.strategy_selector, BanditStrategySelector)


# ===== PolicyNetworkSelector Tests =====


class TestPolicyNetworkSelector:
    """Test PolicyNetworkSelector placeholder."""

    def test_init(self):
        """Verify initialization completes without error."""
        selector = PolicyNetworkSelector()
        assert selector._policy_network is None

    def test_select_falls_back_to_rule_based(self):
        """Without policy network, should fall back to rule-based."""
        selector = PolicyNetworkSelector()
        attack_surface = AttackSurface(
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
            scale_vulnerabilities=[
                {"type": "aspect_ratio", "current_ratio": 1.5, "can_distort": True},
            ],
        )
        strategy = selector.select(
            attack_surface=attack_surface,
            target_severity=Severity.MODERATE,
            chart_type="bar",
        )
        assert strategy is not None

    def test_update_is_noop(self):
        """update() should be a no-op placeholder."""
        selector = PolicyNetworkSelector()
        # Should not raise
        selector.update(MisleaderType.TRUNCATED_AXIS, success=True)

    def test_get_state_returns_empty(self):
        """get_state() should return empty dict."""
        selector = PolicyNetworkSelector()
        assert selector.get_state() == {}
