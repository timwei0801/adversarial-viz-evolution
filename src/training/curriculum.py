"""
Curriculum Learning Scheduler

Implements progressive difficulty scheduling for adversarial training.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..data.misleader_types import (
    CURRICULUM_ORDER,
    MISLEADER_TAXONOMY,
    MisleaderType,
    get_curriculum_level,
)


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

    # Unlocking
    unlock_threshold: float = 0.7  # Blue accuracy needed to advance
    min_epochs_per_level: int = 5

    # Randomization
    include_lower_levels: bool = True  # Include easier types after unlocking harder
    lower_level_ratio: float = 0.3  # Ratio of easier types to include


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
        self.level_history: List[Dict[str, Any]] = []

        # Build level mappings
        self._build_level_mappings()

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

        return blue_accuracy >= self.config.unlock_threshold

    def advance_level(self) -> int:
        """Advance to the next curriculum level."""
        if self.current_level < self.config.num_levels:
            self.current_level += 1

            self.level_history.append(
                {
                    "new_level": self.current_level,
                    "allowed_misleaders": [
                        m.value for m in self.get_allowed_misleaders()
                    ],
                    "target_severity": self.get_target_severity(),
                }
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
            "levels": [
                self.get_level_info(i) for i in range(1, self.config.num_levels + 1)
            ],
            "history": self.level_history,
        }


class AdaptiveCurriculumScheduler(CurriculumScheduler):
    """
    Adaptive Curriculum Scheduler.

    Adjusts difficulty based on agent performance rather than fixed epochs.
    """

    def __init__(self, config: Optional[CurriculumConfig] = None):
        super().__init__(config)

        # Performance tracking
        self.performance_history: List[float] = []
        self.window_size = 10

    def update_performance(self, blue_accuracy: float) -> None:
        """Update performance history."""
        self.performance_history.append(blue_accuracy)

    def get_adaptive_level(self) -> int:
        """
        Get curriculum level based on recent performance.

        Returns:
            Adaptive curriculum level
        """
        if len(self.performance_history) < self.window_size:
            return 1

        recent_performance = self.performance_history[-self.window_size :]
        avg_performance = sum(recent_performance) / len(recent_performance)

        # Map performance to level
        if avg_performance < 0.3:
            return 1
        elif avg_performance < 0.5:
            return 2
        elif avg_performance < 0.7:
            return 3
        elif avg_performance < 0.85:
            return 4
        else:
            return 5

    def get_current_level(self, epoch: int) -> int:
        """Override to use adaptive level."""
        if len(self.performance_history) >= self.window_size:
            return self.get_adaptive_level()
        return super().get_current_level(epoch)
