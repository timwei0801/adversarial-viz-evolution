"""
Curriculum Learning Scheduler

Implements progressive difficulty scheduling for adversarial training.

Issue #13: 實作課程學習排程器

Features:
- Progressive difficulty levels (1-5)
- Adaptive advancement based on Blue Agent accuracy
- Regression mechanism when performance drops
- Detailed progress tracking
- Target accuracy per level
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

from ..data.misleader_types import (
    CURRICULUM_ORDER,
    MISLEADER_TAXONOMY,
    MisleaderType,
    get_curriculum_level,
)


class LevelTransition(Enum):
    """Type of level transition."""

    ADVANCE = "advance"  # Move to harder level
    REGRESS = "regress"  # Move back to easier level
    STAY = "stay"  # Stay at current level


@dataclass
class LevelProgress:
    """Track progress at a specific curriculum level."""

    level: int
    epochs_spent: int = 0
    total_episodes: int = 0
    accuracy_history: List[float] = field(default_factory=list)
    best_accuracy: float = 0.0
    times_visited: int = 1
    first_entered: Optional[str] = None
    last_exited: Optional[str] = None

    def record_epoch(self, accuracy: float) -> None:
        """Record an epoch at this level."""
        self.epochs_spent += 1
        self.accuracy_history.append(accuracy)
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy

    def get_recent_accuracy(self, window: int = 5) -> float:
        """Get average accuracy over recent epochs."""
        if not self.accuracy_history:
            return 0.0
        recent = self.accuracy_history[-window:]
        return sum(recent) / len(recent)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "level": self.level,
            "epochs_spent": self.epochs_spent,
            "total_episodes": self.total_episodes,
            "accuracy_history": self.accuracy_history,
            "best_accuracy": self.best_accuracy,
            "times_visited": self.times_visited,
            "first_entered": self.first_entered,
            "last_exited": self.last_exited,
            "recent_accuracy": self.get_recent_accuracy(),
        }


@dataclass
class CurriculumConfig:
    """Configuration for curriculum learning."""

    # Level progression
    num_levels: int = 5
    epochs_per_level: int = 20

    # Difficulty scaling
    initial_severity: float = 0.3
    max_severity: float = 0.9
    severity_increment: float = 0.15

    # Advancement thresholds (Blue accuracy needed to advance)
    # Level 1 -> 2: Need 90% accuracy (easy misleaders)
    # Level 2 -> 3: Need 80% accuracy
    # Level 3 -> 4: Need 70% accuracy
    # Level 4 -> 5: Need 60% accuracy
    level_thresholds: Dict[int, float] = field(
        default_factory=lambda: {1: 0.90, 2: 0.80, 3: 0.70, 4: 0.60, 5: 0.50}
    )

    # Regression thresholds (if accuracy drops below, regress)
    # More lenient than advancement thresholds
    regression_thresholds: Dict[int, float] = field(
        default_factory=lambda: {1: 0.0, 2: 0.50, 3: 0.45, 4: 0.40, 5: 0.35}
    )

    # Minimum epochs before any level transition
    min_epochs_per_level: int = 5
    min_epochs_before_regression: int = 3

    # Window size for calculating average performance
    performance_window: int = 5

    # Consecutive epochs needed for transition
    advance_patience: int = (
        5  # Issue #41: 3→5 to prevent premature curriculum advancement
    )
    regress_patience: int = 2  # Need 2 consecutive bad epochs to regress

    # Legacy compatibility
    unlock_threshold: float = 0.7  # Default threshold (used if level not in thresholds)

    # Randomization
    include_lower_levels: bool = True  # Include easier types after unlocking harder
    lower_level_ratio: float = 0.3  # Ratio of easier types to include

    # Issue #49 Phase 1: Dynamic advancement based on Red win rate
    use_dynamic_advancement: bool = True
    dynamic_advance_window: int = 10  # Look at recent N epochs
    dynamic_advance_min_red_wr: float = 0.15  # Red win rate avg > 15%
    dynamic_advance_require_trend: bool = True  # Require upward trend


class CurriculumScheduler:
    """
    Curriculum Learning Scheduler.

    Manages progressive difficulty in adversarial training:
    - Starts with easy-to-detect misleading techniques
    - Gradually introduces harder techniques as Blue Agent improves
    - Maintains mix of difficulties for robust learning
    """

    def __init__(self, config: Optional[CurriculumConfig] = None):
        """
        Initialize the curriculum scheduler.

        Args:
            config: Curriculum configuration
        """
        self.config = config or CurriculumConfig()

        # Track current state
        self.current_level = 1
        self.epochs_at_current_level = 0
        self.total_epochs = 0

        # Level history for tracking transitions
        self.level_history: List[Dict[str, Any]] = []
        self.transition_history: List[Dict[str, Any]] = []

        # Progress tracking per level
        self.level_progress: Dict[int, LevelProgress] = {
            i: LevelProgress(level=i) for i in range(1, self.config.num_levels + 1)
        }
        self.level_progress[1].first_entered = datetime.now().isoformat()

        # Consecutive counters for patience-based transitions
        self._advance_counter = 0
        self._regress_counter = 0

        # Issue #49 Phase 1: Red win rate history for dynamic advancement
        self._red_wr_history: List[float] = []

        # Build level mappings
        self._build_level_mappings()

        logger.info(
            f"CurriculumScheduler initialized with {self.config.num_levels} levels"
        )

    def _build_level_mappings(self) -> None:
        """Build mappings of misleader types to curriculum levels."""
        self.level_to_misleaders: Dict[int, List[MisleaderType]] = {
            i: [] for i in range(1, self.config.num_levels + 1)
        }

        for misleader_type in CURRICULUM_ORDER:
            level = get_curriculum_level(misleader_type)
            if level <= self.config.num_levels:
                self.level_to_misleaders[level].append(misleader_type)

    def get_current_level(self, epoch: int) -> int:
        """
        Get the curriculum level for a given epoch.

        Args:
            epoch: Current training epoch

        Returns:
            Curriculum level (1-5)
        """
        # Simple epoch-based progression
        level = min((epoch // self.config.epochs_per_level) + 1, self.config.num_levels)
        return level

    def get_allowed_misleaders(
        self, level: Optional[int] = None
    ) -> List[MisleaderType]:
        """
        Get the list of allowed misleader types for the current level.

        Args:
            level: Override level (uses current level if None)

        Returns:
            List of allowed MisleaderType values
        """
        if level is None:
            level = self.current_level

        allowed = []

        # Add current level types
        if level in self.level_to_misleaders:
            allowed.extend(self.level_to_misleaders[level])

        # Optionally include lower level types
        if self.config.include_lower_levels:
            for lower_level in range(1, level):
                if lower_level in self.level_to_misleaders:
                    allowed.extend(self.level_to_misleaders[lower_level])

        return allowed

    def get_target_severity(self, level: Optional[int] = None) -> float:
        """
        Get the target severity for the current level.

        Args:
            level: Override level (uses current level if None)

        Returns:
            Target severity value (0.0 - 1.0)
        """
        if level is None:
            level = self.current_level

        severity = min(
            self.config.initial_severity + (level - 1) * self.config.severity_increment,
            self.config.max_severity,
        )
        return severity

    def get_advance_threshold(self, level: Optional[int] = None) -> float:
        """Get the accuracy threshold needed to advance from a level."""
        if level is None:
            level = self.current_level
        return self.config.level_thresholds.get(level, self.config.unlock_threshold)

    def get_regress_threshold(self, level: Optional[int] = None) -> float:
        """Get the accuracy threshold below which regression occurs."""
        if level is None:
            level = self.current_level
        return self.config.regression_thresholds.get(level, 0.0)

    def should_advance(self, blue_accuracy: float, epochs_at_level: int) -> bool:
        """
        Check if curriculum should advance to next level.

        Args:
            blue_accuracy: Current Blue Agent accuracy
            epochs_at_level: Number of epochs spent at current level

        Returns:
            True if should advance to next level
        """
        if self.current_level >= self.config.num_levels:
            return False

        if epochs_at_level < self.config.min_epochs_per_level:
            return False

        threshold = self.get_advance_threshold()
        return blue_accuracy >= threshold

    def should_regress(self, blue_accuracy: float, epochs_at_level: int) -> bool:
        """
        Check if curriculum should regress to previous level.

        Regression happens when:
        1. We're not at level 1 (can't go lower)
        2. We've spent enough epochs to judge (min_epochs_before_regression)
        3. Performance is below regression threshold

        Args:
            blue_accuracy: Current Blue Agent accuracy
            epochs_at_level: Number of epochs spent at current level

        Returns:
            True if should regress to previous level
        """
        if self.current_level <= 1:
            return False

        if epochs_at_level < self.config.min_epochs_before_regression:
            return False

        threshold = self.get_regress_threshold()
        return blue_accuracy < threshold

    def update(
        self,
        blue_accuracy: float,
        num_episodes: int = 0,
        red_win_rate: float = 0.0,
    ) -> LevelTransition:
        """
        Update curriculum state based on current performance.

        This is the main method to call after each epoch.

        Args:
            blue_accuracy: Blue Agent accuracy this epoch
            num_episodes: Number of episodes in this epoch
            red_win_rate: Red Agent win rate this epoch (Issue #49)

        Returns:
            LevelTransition indicating what happened
        """
        self.total_epochs += 1
        self.epochs_at_current_level += 1

        # Record progress at current level
        progress = self.level_progress[self.current_level]
        progress.record_epoch(blue_accuracy)
        progress.total_episodes += num_episodes

        # Issue #49 Phase 1: dynamic advancement based on Red win rate
        if self.config.use_dynamic_advancement:
            return self._dynamic_update(red_win_rate)

        return self._fixed_update(blue_accuracy)

    def _fixed_update(self, blue_accuracy: float) -> LevelTransition:
        """Original fixed-threshold advancement logic."""
        # Check thresholds
        advance_threshold = self.get_advance_threshold()
        regress_threshold = self.get_regress_threshold()

        # Update consecutive counters
        if blue_accuracy >= advance_threshold:
            self._advance_counter += 1
            self._regress_counter = 0
        elif blue_accuracy < regress_threshold:
            self._regress_counter += 1
            self._advance_counter = 0
        else:
            # In the middle - reset both counters
            self._advance_counter = 0
            self._regress_counter = 0

        # Determine transition
        transition = LevelTransition.STAY

        if (
            self._advance_counter >= self.config.advance_patience
            and self.should_advance(blue_accuracy, self.epochs_at_current_level)
        ):
            self.advance_level()
            transition = LevelTransition.ADVANCE
        elif (
            self._regress_counter >= self.config.regress_patience
            and self.should_regress(blue_accuracy, self.epochs_at_current_level)
        ):
            self.regress_level()
            transition = LevelTransition.REGRESS

        return transition

    def _dynamic_update(self, red_win_rate: float) -> LevelTransition:
        """Dynamic advancement based on Red win rate trend (Issue #49 Phase 1).

        Instead of requiring Blue accuracy >= 0.90 (which is unreachable in
        adversarial settings), advancement is triggered when Red demonstrates
        sustained attack capability — indicating the current level is
        sufficiently mastered by both sides.
        """
        self._red_wr_history.append(red_win_rate)

        window = self.config.dynamic_advance_window
        if len(self._red_wr_history) < window:
            return LevelTransition.STAY

        recent = self._red_wr_history[-window:]
        avg_wr = sum(recent) / len(recent)

        # Upward trend: second half average > first half average
        half = window // 2
        first_half = sum(recent[:half]) / half
        second_half = sum(recent[half:]) / (window - half)
        trending_up = second_half > first_half

        # Advancement condition
        should_advance = avg_wr > self.config.dynamic_advance_min_red_wr
        if self.config.dynamic_advance_require_trend:
            should_advance = should_advance and trending_up

        if should_advance:
            self._advance_counter += 1
        else:
            self._advance_counter = 0

        # In dynamic mode, no regression — Red win rate being high means
        # the game is active, not that Blue is failing
        self._regress_counter = 0

        if (
            self._advance_counter >= self.config.advance_patience
            and self.epochs_at_current_level >= self.config.min_epochs_per_level
        ):
            self.advance_level()
            self._red_wr_history.clear()  # Reset history after advancement
            return LevelTransition.ADVANCE

        return LevelTransition.STAY

    def advance_level(self) -> int:
        """Advance to the next curriculum level."""
        if self.current_level < self.config.num_levels:
            old_level = self.current_level
            now = datetime.now().isoformat()

            # Mark exit from current level
            self.level_progress[old_level].last_exited = now

            # Advance
            self.current_level += 1
            self.epochs_at_current_level = 0
            self._advance_counter = 0
            self._regress_counter = 0

            # Mark entry to new level
            new_progress = self.level_progress[self.current_level]
            if new_progress.first_entered is None:
                new_progress.first_entered = now
            new_progress.times_visited += 1

            # Record transition
            transition_record = {
                "type": LevelTransition.ADVANCE.value,
                "from_level": old_level,
                "to_level": self.current_level,
                "timestamp": now,
                "epochs_at_old_level": self.level_progress[old_level].epochs_spent,
                "accuracy_at_transition": (
                    self.level_progress[old_level].accuracy_history[-1]
                    if self.level_progress[old_level].accuracy_history
                    else 0.0
                ),
            }
            self.transition_history.append(transition_record)

            # Legacy history format
            self.level_history.append(
                {
                    "new_level": self.current_level,
                    "allowed_misleaders": [
                        m.value for m in self.get_allowed_misleaders()
                    ],
                    "target_severity": self.get_target_severity(),
                }
            )

            logger.info(
                f"Curriculum ADVANCED: Level {old_level} -> {self.current_level}"
            )

        return self.current_level

    def regress_level(self) -> int:
        """Regress to the previous curriculum level."""
        if self.current_level > 1:
            old_level = self.current_level
            now = datetime.now().isoformat()

            # Mark exit from current level
            self.level_progress[old_level].last_exited = now

            # Regress
            self.current_level -= 1
            self.epochs_at_current_level = 0
            self._advance_counter = 0
            self._regress_counter = 0

            # Mark re-entry to previous level
            new_progress = self.level_progress[self.current_level]
            new_progress.times_visited += 1

            # Record transition
            transition_record = {
                "type": LevelTransition.REGRESS.value,
                "from_level": old_level,
                "to_level": self.current_level,
                "timestamp": now,
                "epochs_at_old_level": self.level_progress[old_level].epochs_spent,
                "accuracy_at_transition": (
                    self.level_progress[old_level].accuracy_history[-1]
                    if self.level_progress[old_level].accuracy_history
                    else 0.0
                ),
            }
            self.transition_history.append(transition_record)

            logger.warning(
                f"Curriculum REGRESSED: Level {old_level} -> {self.current_level}"
            )

        return self.current_level

    def get_sampling_weights(
        self, level: Optional[int] = None
    ) -> Dict[MisleaderType, float]:
        """
        Get sampling weights for misleader types.

        Higher levels should have higher weights, but lower levels
        are still included with reduced weight.

        Args:
            level: Override level (uses current level if None)

        Returns:
            Dictionary mapping MisleaderType to sampling weight
        """
        if level is None:
            level = self.current_level

        weights = {}
        allowed = self.get_allowed_misleaders(level)

        for misleader_type in allowed:
            misleader_level = get_curriculum_level(misleader_type)

            if misleader_level == level:
                # Current level: full weight
                weights[misleader_type] = 1.0
            elif misleader_level < level:
                # Lower levels: reduced weight
                weight_reduction = (level - misleader_level) * 0.2
                weights[misleader_type] = max(
                    self.config.lower_level_ratio - weight_reduction, 0.1
                )

        # Normalize weights
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}

        return weights

    def get_level_info(self, level: Optional[int] = None) -> Dict[str, Any]:
        """
        Get information about a curriculum level.

        Args:
            level: Level to get info for (uses current if None)

        Returns:
            Dictionary with level information
        """
        if level is None:
            level = self.current_level

        allowed = self.get_allowed_misleaders(level)

        return {
            "level": level,
            "target_severity": self.get_target_severity(level),
            "num_misleader_types": len(allowed),
            "misleader_types": [m.value for m in allowed],
            "avg_detection_difficulty": (
                sum(MISLEADER_TAXONOMY[m].detection_difficulty for m in allowed)
                / len(allowed)
                if allowed
                else 0
            ),
        }

    def get_curriculum_summary(self) -> Dict[str, Any]:
        """Get a summary of the entire curriculum."""
        return {
            "current_level": self.current_level,
            "num_levels": self.config.num_levels,
            "total_epochs": self.total_epochs,
            "epochs_at_current_level": self.epochs_at_current_level,
            "levels": [
                self.get_level_info(i) for i in range(1, self.config.num_levels + 1)
            ],
            "level_progress": {
                level: progress.to_dict()
                for level, progress in self.level_progress.items()
            },
            "transition_history": self.transition_history,
            "history": self.level_history,
        }

    def get_progress_report(self) -> str:
        """Get a human-readable progress report."""
        lines = [
            "=" * 50,
            "CURRICULUM PROGRESS REPORT",
            "=" * 50,
            f"Current Level: {self.current_level} / {self.config.num_levels}",
            f"Total Epochs: {self.total_epochs}",
            f"Epochs at Current Level: {self.epochs_at_current_level}",
            "",
            "Level Progress:",
        ]

        for level in range(1, self.config.num_levels + 1):
            progress = self.level_progress[level]
            status = ">>> CURRENT <<<" if level == self.current_level else ""
            threshold = self.get_advance_threshold(level)

            lines.append(
                f"  Level {level}: "
                f"{progress.epochs_spent} epochs, "
                f"best={progress.best_accuracy:.1%}, "
                f"recent={progress.get_recent_accuracy():.1%}, "
                f"target={threshold:.0%} "
                f"{status}"
            )

        lines.append("")
        lines.append(f"Total Transitions: {len(self.transition_history)}")

        advances = sum(
            1
            for t in self.transition_history
            if t["type"] == LevelTransition.ADVANCE.value
        )
        regresses = sum(
            1
            for t in self.transition_history
            if t["type"] == LevelTransition.REGRESS.value
        )
        lines.append(f"  - Advances: {advances}")
        lines.append(f"  - Regressions: {regresses}")
        lines.append("=" * 50)

        return "\n".join(lines)


class AdaptiveCurriculumScheduler(CurriculumScheduler):
    """
    Adaptive Curriculum Scheduler.

    Adjusts difficulty based on agent performance rather than fixed epochs.
    Uses a more sophisticated algorithm that:
    - Considers recent performance trends
    - Allows dynamic level jumps (not just +1/-1)
    - Balances exploration (new levels) vs exploitation (mastered levels)
    """

    def __init__(self, config: Optional[CurriculumConfig] = None):
        super().__init__(config)

        # Performance tracking
        self.performance_history: List[float] = []
        self.window_size = self.config.performance_window

        # Adaptive-specific settings
        self.exploration_bonus = 0.1  # Bonus to try higher levels
        self.stability_threshold = 0.05  # Variance threshold for stable performance

    def update_performance(self, blue_accuracy: float) -> None:
        """Update performance history."""
        self.performance_history.append(blue_accuracy)

    def get_performance_stats(self) -> Dict[str, float]:
        """Get statistics about recent performance."""
        if len(self.performance_history) < 2:
            return {"mean": 0.0, "std": 0.0, "trend": 0.0}

        recent = self.performance_history[-self.window_size :]
        mean = sum(recent) / len(recent)

        # Standard deviation
        variance = sum((x - mean) ** 2 for x in recent) / len(recent)
        std = variance**0.5

        # Trend (slope of recent performance)
        if len(recent) >= 3:
            # Simple linear regression slope
            n = len(recent)
            x_mean = (n - 1) / 2
            y_mean = mean
            numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(recent))
            denominator = sum((i - x_mean) ** 2 for i in range(n))
            trend = numerator / denominator if denominator > 0 else 0.0
        else:
            trend = 0.0

        return {"mean": mean, "std": std, "trend": trend}

    def get_adaptive_level(self) -> int:
        """
        Get curriculum level based on recent performance.

        Uses a more nuanced approach:
        - Maps performance to expected level
        - Considers performance stability
        - Applies exploration bonus for trying harder levels

        Returns:
            Adaptive curriculum level
        """
        if len(self.performance_history) < self.window_size:
            return self.current_level

        stats = self.get_performance_stats()
        avg_performance = stats["mean"]
        std = stats["std"]
        trend = stats["trend"]

        # Base level from performance thresholds
        base_level = 1
        for level in range(1, self.config.num_levels + 1):
            threshold = self.get_advance_threshold(level)
            if avg_performance >= threshold:
                base_level = level + 1

        base_level = min(base_level, self.config.num_levels)

        # Adjust based on stability and trend
        if std < self.stability_threshold and trend > 0:
            # Stable and improving - try harder level
            suggested_level = min(base_level + 1, self.config.num_levels)
        elif std > self.stability_threshold * 2 or trend < -0.05:
            # Unstable or declining - stay or go easier
            suggested_level = max(base_level - 1, 1)
        else:
            suggested_level = base_level

        return suggested_level

    def get_current_level(self, epoch: int) -> int:
        """Override to use adaptive level when enough data is available."""
        if len(self.performance_history) >= self.window_size:
            return self.get_adaptive_level()
        return super().get_current_level(epoch)

    def update(
        self,
        blue_accuracy: float,
        num_episodes: int = 0,
        red_win_rate: float = 0.0,
    ) -> LevelTransition:
        """
        Override update to use adaptive logic.

        The adaptive scheduler can make larger jumps than just +1/-1.
        If dynamic advancement is enabled, delegates to _dynamic_update.
        """
        # First, update performance history
        self.update_performance(blue_accuracy)

        # Call parent update for basic tracking
        self.total_epochs += 1
        self.epochs_at_current_level += 1

        # Record progress at current level
        progress = self.level_progress[self.current_level]
        progress.record_epoch(blue_accuracy)
        progress.total_episodes += num_episodes

        # Issue #49 Phase 1: dynamic advancement takes precedence
        if self.config.use_dynamic_advancement:
            return self._dynamic_update(red_win_rate)

        # Get adaptive level recommendation
        if len(self.performance_history) >= self.window_size:
            recommended_level = self.get_adaptive_level()

            if recommended_level > self.current_level:
                # Can only advance by 1 at a time for safety
                if self.should_advance(blue_accuracy, self.epochs_at_current_level):
                    self.advance_level()
                    return LevelTransition.ADVANCE
            elif recommended_level < self.current_level:
                # Can regress by more than 1 if needed
                if self.should_regress(blue_accuracy, self.epochs_at_current_level):
                    self.regress_level()
                    return LevelTransition.REGRESS

        return LevelTransition.STAY

    def get_curriculum_summary(self) -> Dict[str, Any]:
        """Override to include adaptive-specific information."""
        summary = super().get_curriculum_summary()

        # Add adaptive-specific stats
        if len(self.performance_history) >= self.window_size:
            stats = self.get_performance_stats()
            summary["adaptive_stats"] = {
                "performance_mean": stats["mean"],
                "performance_std": stats["std"],
                "performance_trend": stats["trend"],
                "recommended_level": self.get_adaptive_level(),
            }

        return summary


# ---------------------------------------------------------------------------
# v15 Phase 6 — Fixed-Mix Curriculum (master spec §2.Q3 + §11)
# ---------------------------------------------------------------------------


class FixedMixCurriculum:
    """Stateless fixed-mix curriculum (master spec §2.Q3).

    In v14b's dynamic curriculum, advancement was gated on Red win rate.
    Under v15 dual-GRPO, Blue is being trained concurrently and suppresses
    Red's win rate, so the dynamic threshold never fires and the curriculum
    stays stuck at L1.  The fixed-mix curriculum side-steps that by drawing
    each prompt's difficulty IID from a fixed Categorical(p_l1, p_l2, p_l3)
    distribution, producing a well-defined training distribution that does
    not depend on the evolving win-rate signal.

    The class is intentionally stateless across epochs:
      * No history of past samples is kept.
      * Each ``sample_levels`` call is a fresh IID draw.
      * Diagnostics (``level_distribution``) operate on caller-supplied lists.

    The trainer chooses between dynamic and fixed-mix at construction time
    via ``TrainerConfig.curriculum_use_fixed_mix``.  Dynamic mode is left
    untouched (this class does NOT replace ``CurriculumScheduler``).
    """

    def __init__(
        self,
        mix_l1: float,
        mix_l2: float,
        mix_l3: float,
        *,
        rng: Optional[np.random.RandomState] = None,
    ):
        """Construct a fixed-mix curriculum.

        Args:
            mix_l1: Probability of drawing L1 (easy).  Must be in [0, 1].
            mix_l2: Probability of drawing L2 (medium).  Must be in [0, 1].
            mix_l3: Probability of drawing L3 (hard).  Must be in [0, 1].
            rng: Optional seeded RandomState for deterministic sampling.
                When ``None`` a fresh module-level RandomState is created
                so default usage is non-deterministic (matches numpy default).

        Raises:
            ValueError: if any weight is negative or NaN, or if the three
                weights do not sum to 1.0 within 1e-6 tolerance.
        """
        for name, val in (("mix_l1", mix_l1), ("mix_l2", mix_l2), ("mix_l3", mix_l3)):
            if not np.isfinite(val):
                raise ValueError(
                    f"FixedMixCurriculum: {name}={val!r} is not a finite number"
                )
            if val < 0.0:
                raise ValueError(
                    f"FixedMixCurriculum: {name}={val} is negative; "
                    f"weights must be in [0, 1]"
                )

        total = float(mix_l1) + float(mix_l2) + float(mix_l3)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"FixedMixCurriculum: mix weights must sum to 1.0 "
                f"(within 1e-6 tolerance); got "
                f"mix_l1={mix_l1}, mix_l2={mix_l2}, mix_l3={mix_l3}, "
                f"sum={total}"
            )

        self.mix_l1 = float(mix_l1)
        self.mix_l2 = float(mix_l2)
        self.mix_l3 = float(mix_l3)
        # Cache the (levels, probs) pair so np.random.choice has identical
        # inputs every call — important for the reproducibility test.
        self._levels = np.array([1, 2, 3], dtype=np.int64)
        self._probs = np.array(
            [self.mix_l1, self.mix_l2, self.mix_l3], dtype=np.float64
        )
        # Normalise away tiny floating-point residue so np.random.choice
        # does not raise on a sum like 1.0 + 1e-17.
        self._probs = self._probs / self._probs.sum()
        self._rng = rng if rng is not None else np.random.RandomState()

        logger.debug(
            f"FixedMixCurriculum initialised: "
            f"L1={self.mix_l1:.3f}, L2={self.mix_l2:.3f}, L3={self.mix_l3:.3f}"
        )

    def sample_levels(self, n: int) -> List[int]:
        """Sample ``n`` curriculum levels IID from the fixed mix.

        Args:
            n: Number of samples to draw.  Must be >= 0.

        Returns:
            A list of length ``n`` containing values from {1, 2, 3}.
            With a seeded ``rng`` the output is fully deterministic.

        Raises:
            ValueError: if ``n`` is negative.
        """
        if n < 0:
            raise ValueError(
                f"FixedMixCurriculum.sample_levels: n={n} must be non-negative"
            )
        if n == 0:
            return []
        samples = self._rng.choice(self._levels, size=n, p=self._probs)
        return [int(x) for x in samples]

    @staticmethod
    def level_distribution(samples: List[int]) -> Dict[int, float]:
        """Compute empirical proportions of L1/L2/L3 in a sample list.

        Returns a dict with keys 1, 2, 3 always present (zero for absent
        levels) so downstream metrics don't need to handle missing keys.
        Unknown levels in ``samples`` are silently ignored — this matches
        the contract that callers only ever pass output of ``sample_levels``.
        """
        if not samples:
            return {1: 0.0, 2: 0.0, 3: 0.0}
        n = len(samples)
        counts = {1: 0, 2: 0, 3: 0}
        for lvl in samples:
            if lvl in counts:
                counts[lvl] += 1
        return {k: v / n for k, v in counts.items()}
