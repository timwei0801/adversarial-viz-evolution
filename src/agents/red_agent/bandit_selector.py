"""
UCB1 Multi-Armed Bandit Strategy Selector for Red Agent.

Replaces uniform random strategy selection with UCB1 algorithm,
allowing Red Agent to learn which misleading strategies are most
effective against the Blue Agent.

Each MisleaderType is treated as an arm, with reward = whether
the strategy successfully deceived the Blue Agent.

Extended in Issue #31 to support strategy combination exploration:
- Combo arms: tuples of 2-3 MisleaderTypes tracked alongside singles
- Dynamic combo_probability based on curriculum level
- Integration with StrategyCombinator for synergy-aware selection

exp6sysopt changes (修10, 修11):
- ucb_use_pseudocount: smoothed UCB scoring to prevent first-success lock-in
- combo_global_search: joint UCB over all combos instead of primary→partner
"""

import itertools
import random
from dataclasses import dataclass, field
from math import log, sqrt
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

from .agent import AttackSurface, MisleadingStrategy, RuleBasedSelector, Severity

# ========== Combo Probability Schedule ==========

# Maps curriculum level -> combo probability
# Lower levels focus on single strategies; higher levels explore combos
COMBO_PROBABILITY_SCHEDULE: Dict[int, float] = {
    1: 0.1,
    2: 0.1,
    3: 0.3,
    4: 0.3,
    5: 0.5,
}

DEFAULT_COMBO_PROBABILITY = 0.2  # Fallback when curriculum level is not set


@dataclass
class BanditSelectorConfig:
    """Configuration for BanditStrategySelector.

    All new flags default to False so that exp5/5b/5c/5d/5d2/5e
    behaviour is fully preserved when no explicit config is provided.
    """

    # exp6sysopt 修10: pseudocount smoothing prevents first-success lock-in.
    # False (default) preserves exp5/5b/5c/5d/5d2/5e behaviour.
    ucb_use_pseudocount: bool = False

    # exp6sysopt 修11: combo selection searches all combos jointly.
    # False (default) preserves exp5/5b/5c/5d/5d2/5e behaviour.
    combo_global_search: bool = False


@dataclass
class ComboArmStats:
    """Statistics for a combo arm in the bandit."""

    total_count: int = 0
    success_count: int = 0

    @property
    def success_rate(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.success_count / self.total_count


class BanditStrategySelector(RuleBasedSelector):
    """UCB1-based strategy selection for Red Agent.

    Uses the Upper Confidence Bound (UCB1) algorithm to balance
    exploration (trying new strategies) and exploitation (using
    strategies known to be effective).

    Supports both single strategies and multi-strategy combos
    (2-3 strategies applied together). Combo selection uses
    StrategyCombinator's SYNERGY_MATRIX to find effective pairings
    and CONFLICT_PAIRS to avoid invalid combinations.

    UCB1 score = mean_reward + c * sqrt(ln(N) / n_i)

    where:
        mean_reward = success_count[i] / total_count[i]
        c = exploration_weight (default sqrt(2) ~ 1.414)
        N = total pulls across all arms
        n_i = pulls for arm i
    """

    def __init__(
        self,
        exploration_weight: float = 1.414,
        enable_combo: bool = True,
        combo_probability: Optional[float] = None,
        max_combo_size: int = 3,
        bandit_config: Optional[BanditSelectorConfig] = None,
        **kwargs,
    ):
        """Initialize BanditStrategySelector.

        Args:
            exploration_weight: UCB1 exploration parameter (default sqrt(2)).
                Higher values encourage more exploration.
            enable_combo: Whether to enable combo strategy selection.
            combo_probability: Fixed combo probability (overrides schedule).
                If None, uses COMBO_PROBABILITY_SCHEDULE based on curriculum level.
            max_combo_size: Maximum number of strategies in a combo (2 or 3).
            bandit_config: exp6sysopt config flags (ucb_use_pseudocount,
                combo_global_search). Defaults to BanditSelectorConfig() which
                preserves original exp5/5b/5c/5d/5d2/5e behaviour.
            **kwargs: Passed to RuleBasedSelector.
        """
        super().__init__(**kwargs)
        self.exploration_weight = exploration_weight

        # exp6sysopt: store config flags (default = backwards-compat mode)
        self.bandit_config: BanditSelectorConfig = (
            bandit_config if bandit_config is not None else BanditSelectorConfig()
        )

        # Single strategy stats (existing)
        self.success_count: Dict[MisleaderType, int] = {}
        self.total_count: Dict[MisleaderType, int] = {}

        # Combo strategy stats (Issue #31)
        self.enable_combo = enable_combo
        self._fixed_combo_probability = combo_probability
        self.max_combo_size = min(max_combo_size, 3)
        self.combo_stats: Dict[Tuple[MisleaderType, ...], ComboArmStats] = {}

        # Tracking for epoch-level metrics
        self._epoch_combo_count: int = 0
        self._epoch_single_count: int = 0
        self._epoch_combo_sizes: List[int] = []
        self._epoch_seen_combos: set = set()

        logger.info(
            f"BanditStrategySelector initialized with "
            f"exploration_weight={exploration_weight}, "
            f"enable_combo={enable_combo}, "
            f"ucb_use_pseudocount={self.bandit_config.ucb_use_pseudocount}, "
            f"combo_global_search={self.bandit_config.combo_global_search}"
        )

    def get_combo_probability(self, curriculum_level: Optional[int] = None) -> float:
        """Get combo probability for the given curriculum level.

        Args:
            curriculum_level: Current curriculum level (1-5).

        Returns:
            Probability of selecting a combo strategy.
        """
        if self._fixed_combo_probability is not None:
            return self._fixed_combo_probability
        if curriculum_level is not None:
            return COMBO_PROBABILITY_SCHEDULE.get(
                curriculum_level, DEFAULT_COMBO_PROBABILITY
            )
        return DEFAULT_COMBO_PROBABILITY

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
        curriculum_level: Optional[int] = None,
    ) -> List[MisleadingStrategy]:
        """Select strategy (single or combo) using UCB1 algorithm.

        Args:
            attack_surface: Chart vulnerability analysis.
            target_severity: Target severity level.
            chart_type: Type of chart being manipulated.
            data: Chart data (optional).
            config: Chart config (optional).
            curriculum_level: Current curriculum level (optional).

        Returns:
            List of MisleadingStrategy (1 for single, 2-3 for combo).
        """
        applicable_types = self._get_applicable_types(attack_surface, chart_type)

        if not applicable_types:
            return [self._get_fallback_strategy(target_severity)]

        # Decide: single or combo?
        combo_prob = self.get_combo_probability(curriculum_level)
        use_combo = (
            self.enable_combo
            and len(applicable_types) >= 2
            and random.random() < combo_prob
        )

        if use_combo:
            strategies = self._select_combo(
                applicable_types, target_severity, chart_type
            )
            if strategies:
                self._epoch_combo_count += 1
                self._epoch_combo_sizes.append(len(strategies))
                combo_key = tuple(s.misleader_type for s in strategies)
                self._epoch_seen_combos.add(combo_key)
                return strategies

        # Single strategy selection (fallback or intended)
        selected_type = self._ucb1_select(applicable_types)
        parameters = self._generate_parameters(selected_type, target_severity)
        # 修9: clamp severity to the type-specific metadata range
        severity = self._clamp_severity_for_type(
            self._severity_to_float(target_severity), selected_type
        )
        strategy = MisleadingStrategy(
            misleader_type=selected_type,
            parameters=parameters,
            severity=severity,
            details={
                "selection_method": "bandit_ucb1",
                "is_combo": False,
                "ucb_score": self._ucb_score(
                    selected_type,
                    sum(self.total_count.get(t, 0) for t in applicable_types),
                ),
            },
        )
        self._epoch_single_count += 1
        self._epoch_combo_sizes.append(1)
        return [strategy]

    def _select_combo(
        self,
        applicable_types: List[MisleaderType],
        target_severity: Severity,
        chart_type: str,
    ) -> Optional[List[MisleadingStrategy]]:
        """Select a combo of 2-3 strategies using synergy matrix and UCB1.

        When bandit_config.combo_global_search is True (修11), searches all
        valid combos jointly via UCB rather than the primary→partner flow.

        Args:
            applicable_types: Available MisleaderTypes.
            target_severity: Target severity level.
            chart_type: Type of chart.

        Returns:
            List of MisleadingStrategy for the combo, or None if no valid combo.
        """
        from .llm_strategy import StrategyCombinator

        if self.bandit_config.combo_global_search:
            # 修11: global combo search — evaluate all valid pairs jointly
            combo_types = self._ucb_select_full_combo(
                applicable_types, combo_size=2
            )
            if combo_types is None:
                return None
            combo = list(combo_types)
        else:
            # Original primary→partner flow (backward-compat)
            # Step 1: Select primary strategy via UCB1
            primary_type = self._ucb1_select(applicable_types)

            # Step 2: Find synergistic partners
            synergistic = StrategyCombinator.get_synergistic_strategies(
                primary_type, applicable_types
            )

            if not synergistic:
                # No synergistic partners found; fall back to random compatible partner
                candidates = [t for t in applicable_types if t != primary_type]
                # Filter out conflict pairs
                candidates = [
                    t
                    for t in candidates
                    if StrategyCombinator.validate_combination([primary_type, t])
                ]
                if not candidates:
                    return None
                synergistic = candidates

            # Step 3: Select secondary from synergistic using UCB1 on combo arms
            secondary_type = self._ucb_select_combo_partner(primary_type, synergistic)

            combo = [primary_type, secondary_type]

        # Step 4: Optionally add a third strategy (only if max_combo_size >= 3)
        if self.max_combo_size >= 3 and random.random() < 0.3:
            tertiary_candidates = [
                t
                for t in applicable_types
                if t not in combo
                and StrategyCombinator.validate_combination(combo + [t])
            ]
            if tertiary_candidates:
                # Pick third by synergy with either primary or secondary
                third_synergies = set()
                for member in combo:
                    third_synergies.update(
                        StrategyCombinator.get_synergistic_strategies(
                            member, tertiary_candidates
                        )
                    )
                if third_synergies:
                    combo.append(random.choice(list(third_synergies)))
                else:
                    combo.append(random.choice(tertiary_candidates))

        # Step 5: Calculate severities using diminishing returns
        severity_float = self._severity_to_float(target_severity)
        strategy_severities = StrategyCombinator.calculate_combined_severity(
            [(t, severity_float) for t in combo]
        )

        # Build MisleadingStrategy list with individual severities
        strategies = []
        for i, strategy_type in enumerate(combo):
            # Diminishing severity for secondary/tertiary
            individual_severity = severity_float * (1.0 / (i + 1))
            individual_severity = min(individual_severity, severity_float)
            # 修9: clamp to per-type metadata range
            individual_severity = self._clamp_severity_for_type(
                individual_severity, strategy_type
            )

            parameters = self._generate_parameters(strategy_type, target_severity)
            strategies.append(
                MisleadingStrategy(
                    misleader_type=strategy_type,
                    parameters=parameters,
                    severity=individual_severity,
                    details={
                        "selection_method": "bandit_combo",
                        "is_combo": True,
                        "combo_position": i,
                        "combo_size": len(combo),
                        "combo_types": [t.value for t in combo],
                        "combined_severity": strategy_severities,
                    },
                )
            )

        logger.debug(
            f"Bandit selected combo: {[t.value for t in combo]} "
            f"(combined_severity={strategy_severities:.3f})"
        )
        return strategies

    def _ucb_select_combo_partner(
        self,
        primary: MisleaderType,
        candidates: List[MisleaderType],
    ) -> MisleaderType:
        """Select a combo partner using UCB1 over combo arms.

        This is the original primary→partner selection (used when
        bandit_config.combo_global_search is False). Kept for backward-compat.

        Args:
            primary: The primary strategy type.
            candidates: Available partner types.

        Returns:
            Selected partner MisleaderType.
        """
        # Check for untried combos first
        untried = []
        for candidate in candidates:
            combo_key = _normalize_combo_key((primary, candidate))
            if combo_key not in self.combo_stats:
                untried.append(candidate)

        if untried:
            selected = random.choice(untried)
            logger.debug(
                f"Bandit exploring untried combo: "
                f"{primary.value} + {selected.value}"
            )
            return selected

        # UCB1 over combo arms (scoped to combos containing primary)
        total_n = sum(
            stats.total_count
            for key, stats in self.combo_stats.items()
            if primary in key
        )
        if total_n == 0:
            return random.choice(candidates)

        use_pseudocount = self.bandit_config.ucb_use_pseudocount

        def combo_ucb_score(candidate: MisleaderType) -> float:
            combo_key = _normalize_combo_key((primary, candidate))
            stats = self.combo_stats.get(combo_key)
            if use_pseudocount:
                # 修10: pseudocount smoothing — no infinite scores
                raw_n = stats.total_count if stats is not None else 0
                raw_success = stats.success_count if stats is not None else 0
                n = raw_n + 2
                success = raw_success + 1
                mean = success / n
                exploration = self.exploration_weight * sqrt(
                    log(max(total_n + 1, 1)) / n
                )
            else:
                # Original logic (backward-compat)
                if stats is None or stats.total_count == 0:
                    return float("inf")
                mean = stats.success_rate
                exploration = self.exploration_weight * sqrt(
                    log(total_n) / stats.total_count
                )
            return mean + exploration

        best = max(candidates, key=combo_ucb_score)
        return best

    def _ucb_select_full_combo(
        self,
        applicable_types: List[MisleaderType],
        combo_size: int = 2,
    ) -> Optional[Tuple[MisleaderType, ...]]:
        """Select a combo by scoring ALL valid combos jointly via UCB1 (修11).

        Unlike the primary→partner approach, this evaluates every valid
        combination of ``combo_size`` types from ``applicable_types`` and
        picks the one with the highest UCB score. This removes the bias
        toward the UCB-best primary arm and allows exploration of combos
        that do not include the currently-dominant single strategy.

        Args:
            applicable_types: Available MisleaderTypes.
            combo_size: Number of types in each combo (2 or 3).

        Returns:
            A tuple of MisleaderTypes for the chosen combo, or None if no
            valid combos exist.
        """
        from .llm_strategy import StrategyCombinator

        # Generate all valid combos of the requested size
        valid_combos: List[Tuple[MisleaderType, ...]] = []
        for raw_combo in itertools.combinations(applicable_types, combo_size):
            if StrategyCombinator.validate_combination(list(raw_combo)):
                valid_combos.append(_normalize_combo_key(raw_combo))

        if not valid_combos:
            return None

        # Compute total trials across all combo arms for UCB denominator
        total_n = sum(
            stats.total_count for stats in self.combo_stats.values()
        )

        use_pseudocount = self.bandit_config.ucb_use_pseudocount

        if use_pseudocount:
            # Relaxed exploration: only force-explore when total_n is very low
            num_arms = len(valid_combos)
            untried = [c for c in valid_combos if c not in self.combo_stats]
            if total_n < num_arms * 2 and untried:
                chosen = random.choice(untried)
                logger.debug(
                    f"Bandit (global, pseudocount) exploring untried combo: "
                    f"{[t.value for t in chosen]}"
                )
                return chosen

            def score_combo(combo: Tuple[MisleaderType, ...]) -> float:
                stats = self.combo_stats.get(combo)
                raw_n = stats.total_count if stats is not None else 0
                raw_success = stats.success_count if stats is not None else 0
                n = raw_n + 2
                success = raw_success + 1
                mean = success / n
                exploration = self.exploration_weight * sqrt(
                    log(max(total_n + 1, 1)) / n
                )
                return mean + exploration

        else:
            # Original untried-first logic
            untried = [c for c in valid_combos if c not in self.combo_stats]
            if untried:
                chosen = random.choice(untried)
                logger.debug(
                    f"Bandit (global) exploring untried combo: "
                    f"{[t.value for t in chosen]}"
                )
                return chosen

            if total_n == 0:
                return random.choice(valid_combos)

            def score_combo(combo: Tuple[MisleaderType, ...]) -> float:
                stats = self.combo_stats.get(combo)
                if stats is None or stats.total_count == 0:
                    return float("inf")
                mean = stats.success_rate
                exploration = self.exploration_weight * sqrt(
                    log(total_n) / stats.total_count
                )
                return mean + exploration

        best = max(valid_combos, key=score_combo)
        logger.debug(
            f"Bandit (global) selected combo: {[t.value for t in best]}"
        )
        return best

    def _ucb1_select(self, applicable_types: List[MisleaderType]) -> MisleaderType:
        """Select a strategy type using UCB1.

        When bandit_config.ucb_use_pseudocount is False (default):
          Untried strategies are prioritised (return inf). Among tried
          strategies, the one with the highest UCB1 score is selected.

        When bandit_config.ucb_use_pseudocount is True (修10):
          Only force-explore when total_n < num_arms * 2. Once everyone
          has been tried at least twice, fall through to UCB scoring
          which still favours under-explored arms via the exploration term.
          This prevents the first-success arm from locking in.

        Args:
            applicable_types: List of applicable MisleaderTypes.

        Returns:
            Selected MisleaderType.
        """
        if self.bandit_config.ucb_use_pseudocount:
            # 修10: relaxed untried-priority logic
            num_arms = len(applicable_types)
            total_n = sum(self.total_count.get(t, 0) for t in applicable_types)
            if total_n < num_arms * 2:
                untried = [
                    t for t in applicable_types if self.total_count.get(t, 0) == 0
                ]
                if untried:
                    selected = random.choice(untried)
                    logger.debug(
                        f"Bandit (pseudocount) exploring untried strategy: "
                        f"{selected.value}"
                    )
                    return selected
            # Fall through to UCB scoring (pseudocount keeps scores finite)
            best = max(
                applicable_types,
                key=lambda t: self._ucb_score(t, total_n),
            )
            logger.debug(
                f"Bandit (pseudocount) selected {best.value} with UCB score "
                f"{self._ucb_score(best, total_n):.4f}"
            )
            return best

        # Original logic (backward-compat, ucb_use_pseudocount=False)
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

        When bandit_config.ucb_use_pseudocount is False (default):
            Returns float('inf') for untried arms (n=0). This is the
            original exp5/5b/5c/5d/5d2/5e behaviour.

        When bandit_config.ucb_use_pseudocount is True (修10):
            Applies pseudocount smoothing: n += 2, success += 1.
            This prevents first-success lock-in because:
            - An arm with 0 trials gets (1/2) + exploration term (finite).
            - An arm with 1 success in 1 trial gets (2/3) + exploration,
              which is better than (1/2) but not inf — other arms can compete.

        Args:
            strategy_type: The strategy to score.
            total_n: Total number of pulls across all arms.

        Returns:
            UCB1 score (float).
        """
        if self.bandit_config.ucb_use_pseudocount:
            raw_n = self.total_count.get(strategy_type, 0)
            raw_success = self.success_count.get(strategy_type, 0)
            n = raw_n + 2
            success = raw_success + 1
            mean_reward = success / n
            exploration = self.exploration_weight * sqrt(
                log(max(total_n + 1, 1)) / n
            )
            return mean_reward + exploration

        # Original logic (backward-compat)
        n = self.total_count.get(strategy_type, 0)
        if n == 0:
            return float("inf")

        mean_reward = self.success_count.get(strategy_type, 0) / n
        exploration = self.exploration_weight * sqrt(log(total_n) / n)
        return mean_reward + exploration

    def update(self, strategy_type: MisleaderType, success: bool) -> None:
        """Update single-arm statistics after an episode.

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

    def update_combo(self, strategy_types: List[MisleaderType], success: bool) -> None:
        """Update combo arm statistics after a combo episode.

        Updates both individual arms and the combo arm.

        Args:
            strategy_types: The strategies used in the combo.
            success: Whether the combo successfully deceived Blue Agent.
        """
        # Update individual arms
        for strategy_type in strategy_types:
            self.update(strategy_type, success)

        # Update combo arm
        if len(strategy_types) >= 2:
            combo_key = _normalize_combo_key(tuple(strategy_types))
            if combo_key not in self.combo_stats:
                self.combo_stats[combo_key] = ComboArmStats()

            self.combo_stats[combo_key].total_count += 1
            if success:
                self.combo_stats[combo_key].success_count += 1

            stats = self.combo_stats[combo_key]
            logger.debug(
                f"Bandit updated combo {[t.value for t in combo_key]}: "
                f"success_rate="
                f"{stats.success_count}/{stats.total_count}="
                f"{stats.success_rate:.2f}"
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

    def get_combo_distribution(self) -> Dict[str, Dict[str, Any]]:
        """Get combo strategy success distribution.

        Returns:
            Dictionary mapping combo key strings to their statistics.
        """
        distribution = {}
        for combo_key, stats in self.combo_stats.items():
            key_str = "+".join(t.value for t in combo_key)
            distribution[key_str] = {
                "total_count": stats.total_count,
                "success_count": stats.success_count,
                "success_rate": stats.success_rate,
                "types": [t.value for t in combo_key],
            }
        return distribution

    def get_combo_metrics(self) -> Dict[str, Any]:
        """Get epoch-level combo metrics for wandb logging.

        Returns:
            Dictionary of combo metrics for the current epoch.
        """
        total = self._epoch_combo_count + self._epoch_single_count
        combo_ratio = self._epoch_combo_count / total if total > 0 else 0.0
        avg_size = (
            sum(self._epoch_combo_sizes) / len(self._epoch_combo_sizes)
            if self._epoch_combo_sizes
            else 1.0
        )

        # Compute combo vs single win rates from all-time stats
        combo_wins = sum(s.success_count for s in self.combo_stats.values())
        combo_total = sum(s.total_count for s in self.combo_stats.values())
        combo_wr = combo_wins / combo_total if combo_total > 0 else 0.0

        single_total = sum(self.total_count.values())
        single_wins = sum(self.success_count.values())
        single_wr = single_wins / single_total if single_total > 0 else 0.0

        # Top 3 combos by success rate
        sorted_combos = sorted(
            self.combo_stats.items(),
            key=lambda x: (x[1].success_rate, x[1].total_count),
            reverse=True,
        )
        top3 = ["+".join(t.value for t in key) for key, _ in sorted_combos[:3]]

        return {
            "combo_ratio": combo_ratio,
            "avg_combo_size": avg_size,
            "unique_combos": len(self._epoch_seen_combos),
            "unique_combos_all_time": len(self.combo_stats),
            "combo_vs_single_winrate": combo_wr - single_wr,
            "combo_winrate": combo_wr,
            "single_winrate": single_wr,
            "top3_combos": top3,
            "epoch_combo_count": self._epoch_combo_count,
            "epoch_single_count": self._epoch_single_count,
        }

    def reset_epoch_metrics(self) -> None:
        """Reset per-epoch combo tracking counters."""
        self._epoch_combo_count = 0
        self._epoch_single_count = 0
        self._epoch_combo_sizes = []
        self._epoch_seen_combos = set()

    def get_state(self) -> Dict[str, Any]:
        """Get serializable state for checkpointing.

        Returns:
            Dictionary containing bandit state.
        """
        # Serialize combo_stats
        combo_state = {}
        for combo_key, stats in self.combo_stats.items():
            key_str = "+".join(t.value for t in combo_key)
            combo_state[key_str] = {
                "total_count": stats.total_count,
                "success_count": stats.success_count,
            }

        return {
            "exploration_weight": self.exploration_weight,
            "success_count": {k.value: v for k, v in self.success_count.items()},
            "total_count": {k.value: v for k, v in self.total_count.items()},
            "enable_combo": self.enable_combo,
            "max_combo_size": self.max_combo_size,
            "combo_stats": combo_state,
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

        # Load combo state
        self.enable_combo = state.get("enable_combo", self.enable_combo)
        self.max_combo_size = state.get("max_combo_size", self.max_combo_size)

        combo_state = state.get("combo_stats", {})
        self.combo_stats = {}
        for key_str, stats_dict in combo_state.items():
            types = tuple(MisleaderType(t) for t in key_str.split("+"))
            self.combo_stats[types] = ComboArmStats(
                total_count=stats_dict["total_count"],
                success_count=stats_dict["success_count"],
            )

        logger.info(
            f"Loaded bandit state: {len(self.total_count)} strategies, "
            f"{len(self.combo_stats)} combos tracked"
        )


def _normalize_combo_key(
    types: Tuple[MisleaderType, ...],
) -> Tuple[MisleaderType, ...]:
    """Normalize a combo key by sorting the types.

    This ensures (A, B) and (B, A) are treated as the same combo.

    Args:
        types: Tuple of MisleaderTypes.

    Returns:
        Sorted tuple of MisleaderTypes.
    """
    return tuple(sorted(types, key=lambda t: t.value))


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
            - reward: success (bool -> float)

        This would use policy gradient or actor-critic updates.
        """
        pass  # Placeholder for future RL implementation

    def get_state(self) -> Dict[str, Any]:
        """Get serializable state for checkpointing."""
        return {}

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load state from checkpoint."""
        pass
