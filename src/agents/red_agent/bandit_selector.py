"""
UCB1 Multi-Armed Bandit Strategy Selector for Red Agent.

Replaces uniform random strategy selection with UCB1 algorithm,
allowing Red Agent to learn which misleading strategies are most
effective against the Blue Agent.

Each MisleaderType is treated as an arm, with reward = whether
the strategy successfully deceived the Blue Agent.
"""

import random
from math import log, sqrt
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

from .agent import AttackSurface, MisleadingStrategy, RuleBasedSelector, Severity


class BanditStrategySelector(RuleBasedSelector):
    """UCB1-based strategy selection for Red Agent.

    Uses the Upper Confidence Bound (UCB1) algorithm to balance
    exploration (trying new strategies) and exploitation (using
    strategies known to be effective).

    UCB1 score = mean_reward + c * sqrt(ln(N) / n_i)

    where:
        mean_reward = success_count[i] / total_count[i]
        c = exploration_weight (default sqrt(2) ≈ 1.414)
        N = total pulls across all arms
        n_i = pulls for arm i
    """

    def __init__(
        self,
        exploration_weight: float = 1.414,
        **kwargs,
    ):
        """Initialize BanditStrategySelector.

        Args:
            exploration_weight: UCB1 exploration parameter (default sqrt(2)).
                Higher values encourage more exploration.
            **kwargs: Passed to RuleBasedSelector.
        """
        super().__init__(**kwargs)
        self.exploration_weight = exploration_weight
        self.success_count: Dict[MisleaderType, int] = {}
        self.total_count: Dict[MisleaderType, int] = {}

        logger.info(
            f"BanditStrategySelector initialized with "
            f"exploration_weight={exploration_weight}"
        )

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
    ) -> MisleadingStrategy:
        """Select strategy using UCB1 algorithm.

        Args:
            attack_surface: Chart vulnerability analysis.
            target_severity: Target severity level.
            chart_type: Type of chart being manipulated.
            data: Chart data (optional).
            config: Chart config (optional).

        Returns:
            Selected MisleadingStrategy.
        """
        applicable_types = self._get_applicable_types(attack_surface, chart_type)

        if not applicable_types:
            return self._get_fallback_strategy(target_severity)

        # Select using UCB1
        selected_type = self._ucb1_select(applicable_types)

        # Generate parameters based on severity
        parameters = self._generate_parameters(selected_type, target_severity)

        return MisleadingStrategy(
            misleader_type=selected_type,
            parameters=parameters,
            severity=self._severity_to_float(target_severity),
            details={
                "selection_method": "bandit_ucb1",
                "ucb_score": self._ucb_score(
                    selected_type,
                    sum(self.total_count.get(t, 0) for t in applicable_types),
                ),
            },
        )

    def _ucb1_select(self, applicable_types: List[MisleaderType]) -> MisleaderType:
        """Select a strategy type using UCB1.

        Untried strategies are prioritized. Among tried strategies,
        the one with the highest UCB1 score is selected.

        Args:
            applicable_types: List of applicable MisleaderTypes.

        Returns:
            Selected MisleaderType.
        """
        # Prioritize untried strategies (exploration)
        untried = [t for t in applicable_types if self.total_count.get(t, 0) == 0]
        if untried:
            selected = random.choice(untried)
            logger.debug(f"Bandit exploring untried strategy: {selected.value}")
            return selected

        # UCB1: argmax(mean_reward + c * sqrt(ln(N) / n_i))
        total_n = sum(self.total_count[t] for t in applicable_types)
        best = max(
            applicable_types,
            key=lambda t: self._ucb_score(t, total_n),
        )
        logger.debug(
            f"Bandit selected {best.value} with UCB score "
            f"{self._ucb_score(best, total_n):.4f}"
        )
        return best

    def _ucb_score(self, strategy_type: MisleaderType, total_n: int) -> float:
        """Calculate UCB1 score for a strategy type.

        Args:
            strategy_type: The strategy to score.
            total_n: Total number of pulls across all arms.

        Returns:
            UCB1 score (float). Returns infinity for untried strategies.
        """
        n = self.total_count.get(strategy_type, 0)
        if n == 0:
            return float("inf")

        mean_reward = self.success_count.get(strategy_type, 0) / n
        exploration = self.exploration_weight * sqrt(log(total_n) / n)
        return mean_reward + exploration

    def update(self, strategy_type: MisleaderType, success: bool) -> None:
        """Update arm statistics after an episode.

        Args:
            strategy_type: The strategy that was used.
            success: Whether the strategy successfully deceived Blue Agent.
        """
        self.total_count[strategy_type] = self.total_count.get(strategy_type, 0) + 1
        if success:
            self.success_count[strategy_type] = (
                self.success_count.get(strategy_type, 0) + 1
            )

        n = self.total_count[strategy_type]
        s = self.success_count.get(strategy_type, 0)
        logger.debug(
            f"Bandit updated {strategy_type.value}: " f"success_rate={s}/{n}={s/n:.2f}"
        )

    def get_strategy_distribution(self) -> Dict[str, Dict[str, Any]]:
        """Get the current strategy success distribution.

        Returns:
            Dictionary mapping strategy names to their statistics.
        """
        distribution = {}
        for strategy_type in set(
            list(self.total_count.keys()) + list(self.success_count.keys())
        ):
            n = self.total_count.get(strategy_type, 0)
            s = self.success_count.get(strategy_type, 0)
            total_n = sum(self.total_count.values()) if self.total_count else 0
            distribution[strategy_type.value] = {
                "total_count": n,
                "success_count": s,
                "success_rate": s / n if n > 0 else 0.0,
                "ucb_score": (
                    self._ucb_score(strategy_type, total_n)
                    if total_n > 0
                    else float("inf")
                ),
            }
        return distribution

    def get_state(self) -> Dict[str, Any]:
        """Get serializable state for checkpointing.

        Returns:
            Dictionary containing bandit state.
        """
        return {
            "exploration_weight": self.exploration_weight,
            "success_count": {k.value: v for k, v in self.success_count.items()},
            "total_count": {k.value: v for k, v in self.total_count.items()},
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint.

        Args:
            state: Dictionary containing bandit state.
        """
        self.exploration_weight = state.get(
            "exploration_weight", self.exploration_weight
        )
        self.success_count = {
            MisleaderType(k): v for k, v in state.get("success_count", {}).items()
        }
        self.total_count = {
            MisleaderType(k): v for k, v in state.get("total_count", {}).items()
        }
        logger.info(f"Loaded bandit state: {len(self.total_count)} strategies tracked")


class PolicyNetworkSelector(RuleBasedSelector):
    """Placeholder for future RL policy network-based strategy selection.

    Shares the same select() / update() interface as BanditStrategySelector,
    allowing seamless swapping between selection strategies.

    This class defines the input/output format for a neural network-based
    policy that would replace the bandit approach with learned representations.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._policy_network = None  # Will be a neural network
        logger.info(
            "PolicyNetworkSelector initialized (placeholder - not yet implemented)"
        )

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
    ) -> MisleadingStrategy:
        """Select strategy using policy network.

        Input format (for future implementation):
            - attack_surface features (vulnerability counts per category)
            - chart_type one-hot encoding
            - target_severity float
            - historical performance features

        Output format:
            - MisleaderType selection (categorical)
            - severity parameter (continuous)
        """
        # Fall back to rule-based until implemented
        return super().select(attack_surface, target_severity, chart_type)

    def update(self, strategy_type: MisleaderType, success: bool) -> None:
        """Update policy network based on episode outcome.

        Input format (for future implementation):
            - state: (attack_surface, chart_type, severity)
            - action: strategy_type
            - reward: success (bool → float)

        This would use policy gradient or actor-critic updates.
        """
        pass  # Placeholder for future RL implementation

    def get_state(self) -> Dict[str, Any]:
        """Get serializable state for checkpointing."""
        return {}

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        pass
