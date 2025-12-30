"""
Multi-Dimensional Reward Calculator

Implements reward calculation for Generator training (Phase 2).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

import pandas as pd

from ..data.chart_config import ChartConfig


class RewardDimension(Enum):
    """Dimensions of reward calculation."""

    NO_MISLEADING = "no_misleading"  # Not detected as misleading
    CHART_TYPE_FIT = "chart_type_fit"  # Appropriate chart type
    VISUAL_CLARITY = "visual_clarity"  # Clear and readable
    DATA_INK_RATIO = "data_ink_ratio"  # Tufte's principle
    AESTHETIC = "aesthetic"  # Visual appeal
    ACCESSIBILITY = "accessibility"  # Color blindness, contrast


@dataclass
class RewardConfig:
    """Configuration for reward calculation."""

    # Dimension weights (should sum to 1.0)
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "no_misleading": 0.30,
            "chart_type_fit": 0.20,
            "visual_clarity": 0.15,
            "data_ink_ratio": 0.10,
            "aesthetic": 0.10,
            "accessibility": 0.15,
        }
    )

    # Thresholds
    misleading_penalty_threshold: float = 0.3
    severe_misleading_penalty: float = 0.5

    # Bonuses
    perfect_chart_bonus: float = 0.1
    quick_approval_bonus: float = 0.05  # Approved in 1 iteration


class RewardCalculator:
    """
    Multi-Dimensional Reward Calculator.

    Calculates comprehensive reward for chart generation quality.
    """

    def __init__(self, config: Optional[RewardConfig] = None):
        """
        Initialize reward calculator.

        Args:
            config: Reward configuration
        """
        self.config = config or RewardConfig()

        # Normalize weights
        total_weight = sum(self.config.weights.values())
        self.weights = {k: v / total_weight for k, v in self.config.weights.items()}

    def calculate(
        self,
        chart_config: ChartConfig,
        data: pd.DataFrame,
        critique: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """
        Calculate multi-dimensional reward.

        Args:
            chart_config: Generated chart configuration
            data: The data being visualized
            critique: Critique result from Blue Agent
            context: Additional context

        Returns:
            Dictionary with dimension scores and total reward
        """
        rewards = {}

        # Calculate each dimension
        rewards["no_misleading"] = self._calculate_no_misleading(critique)
        rewards["chart_type_fit"] = self._calculate_chart_type_fit(chart_config, data)
        rewards["visual_clarity"] = self._calculate_visual_clarity(chart_config)
        rewards["data_ink_ratio"] = self._calculate_data_ink_ratio(chart_config)
        rewards["aesthetic"] = self._calculate_aesthetic(chart_config)
        rewards["accessibility"] = self._calculate_accessibility(chart_config)

        # Calculate weighted total
        total = sum(rewards[dim] * self.weights.get(dim, 0) for dim in rewards)

        # Apply bonuses/penalties
        total = self._apply_modifiers(total, rewards, critique)

        rewards["total"] = max(0.0, min(1.0, total))  # Clamp to [0, 1]

        return rewards

    def _calculate_no_misleading(self, critique: Optional[Any]) -> float:
        """Calculate reward for not being misleading."""
        if critique is None:
            return 0.5  # Unknown, neutral reward

        # If critique says it's good (not misleading)
        if hasattr(critique, "is_good") and critique.is_good:
            return 1.0

        # If critique found issues
        if hasattr(critique, "issues"):
            num_issues = len(critique.issues)
            if num_issues == 0:
                return 1.0
            elif num_issues <= 2:
                return 0.6
            elif num_issues <= 4:
                return 0.3
            else:
                return 0.1

        # Check severity
        if hasattr(critique, "severity"):
            return max(0.0, 1.0 - critique.severity)

        return 0.5

    def _calculate_chart_type_fit(
        self, chart_config: ChartConfig, data: pd.DataFrame
    ) -> float:
        """Calculate reward for appropriate chart type selection."""
        chart_type = chart_config.chart_type

        # Analyze data characteristics
        numeric_cols = data.select_dtypes(include=["number"]).columns
        categorical_cols = data.select_dtypes(include=["object", "category"]).columns
        datetime_cols = data.select_dtypes(include=["datetime64"]).columns

        n_numeric = len(numeric_cols)
        n_categorical = len(categorical_cols)
        n_datetime = len(datetime_cols)
        n_rows = len(data)

        # Score based on appropriateness
        score = 0.5  # Base score

        # Bar charts
        if chart_type in ["bar", "grouped_bar", "stacked_bar"]:
            if n_categorical > 0 and n_numeric > 0:
                score = 0.9
                # Penalize for too many categories
                if n_categorical > 0 and data[categorical_cols[0]].nunique() > 15:
                    score -= 0.2
            else:
                score = 0.4

        # Line charts
        elif chart_type in ["line", "area"]:
            if n_datetime > 0 and n_numeric > 0:
                score = 1.0
            elif n_numeric >= 2 and n_rows > 10:
                score = 0.7
            else:
                score = 0.3

        # Scatter plots
        elif chart_type == "scatter":
            if n_numeric >= 2:
                score = 0.9
            else:
                score = 0.2

        # Pie charts
        elif chart_type in ["pie", "donut"]:
            if n_categorical > 0:
                unique_count = (
                    data[categorical_cols[0]].nunique()
                    if len(categorical_cols) > 0
                    else 0
                )
                if unique_count <= 5:
                    score = 0.8
                elif unique_count <= 8:
                    score = 0.5
                else:
                    score = 0.2  # Too many slices
            else:
                score = 0.3

        # Histograms
        elif chart_type == "histogram":
            if n_numeric > 0:
                score = 0.9
            else:
                score = 0.2

        # Heatmaps
        elif chart_type == "heatmap":
            if n_numeric >= 2 or (n_categorical >= 2 and n_numeric >= 1):
                score = 0.85
            else:
                score = 0.3

        return max(0.0, min(1.0, score))

    def _calculate_visual_clarity(self, chart_config: ChartConfig) -> float:
        """Calculate reward for visual clarity."""
        score = 1.0

        # Check for axis labels
        if chart_config.x_axis and not chart_config.x_axis.show_labels:
            score -= 0.15
        if chart_config.y_axis and not chart_config.y_axis.show_labels:
            score -= 0.15

        # Check for axis titles
        if chart_config.x_axis and not chart_config.x_axis.show_title:
            score -= 0.1
        if chart_config.y_axis and not chart_config.y_axis.show_title:
            score -= 0.1

        # Check for title
        if not chart_config.title:
            score -= 0.1

        # Penalize 3D (harder to read)
        if chart_config.use_3d:
            score -= 0.2

        # Check aspect ratio
        aspect_ratio = chart_config.aspect_ratio
        if aspect_ratio < 0.5 or aspect_ratio > 3.0:
            score -= 0.15

        return max(0.0, score)

    def _calculate_data_ink_ratio(self, chart_config: ChartConfig) -> float:
        """
        Calculate reward based on Tufte's data-ink ratio principle.

        Higher score = more ink dedicated to data, less to non-data.
        """
        score = 1.0

        # Penalize excessive grid lines
        if chart_config.x_axis and chart_config.x_axis.show_grid:
            if chart_config.y_axis and chart_config.y_axis.show_grid:
                score -= 0.1  # Both grids might be too much

        # Penalize 3D effects (non-data ink)
        if chart_config.use_3d:
            score -= 0.3

        # Penalize excessive margins
        margins = chart_config.margin
        total_margin = sum(margins.values())
        if total_margin > 250:
            score -= 0.1

        # Bonus for minimal, clean design
        if not chart_config.use_3d and chart_config.subtitle is None:
            score += 0.1

        return max(0.0, min(1.0, score))

    def _calculate_aesthetic(self, chart_config: ChartConfig) -> float:
        """Calculate aesthetic appeal score."""
        score = 0.7  # Base aesthetic score

        # Good aspect ratios
        ratio = chart_config.aspect_ratio
        if 1.2 <= ratio <= 2.0:
            score += 0.1
        elif 1.0 <= ratio <= 2.5:
            score += 0.05

        # Reasonable size
        if 600 <= chart_config.width <= 1200:
            score += 0.05
        if 400 <= chart_config.height <= 800:
            score += 0.05

        # Color scheme (if not default)
        if chart_config.color and chart_config.color.scheme != "default":
            score += 0.05

        # Penalize clutter
        if chart_config.annotations and len(chart_config.annotations.annotations) > 5:
            score -= 0.15

        return max(0.0, min(1.0, score))

    def _calculate_accessibility(self, chart_config: ChartConfig) -> float:
        """Calculate accessibility score (color blindness, contrast, etc.)."""
        score = 0.7  # Base score

        # Check color scheme
        if chart_config.color:
            scheme = chart_config.color.scheme.lower()

            # Colorblind-friendly schemes
            colorblind_friendly = [
                "viridis",
                "plasma",
                "cividis",
                "set1",
                "set2",
                "paired",
            ]
            if scheme in colorblind_friendly:
                score += 0.2

            # Problematic schemes
            problematic = ["rainbow", "jet", "hsv"]
            if scheme in problematic:
                score -= 0.3

        # Check if labels are shown (important for screen readers)
        if chart_config.x_axis and chart_config.x_axis.show_labels:
            score += 0.05
        if chart_config.y_axis and chart_config.y_axis.show_labels:
            score += 0.05

        # Title helps context
        if chart_config.title:
            score += 0.05

        # Legend visibility
        if chart_config.legend and chart_config.legend.show:
            score += 0.05

        return max(0.0, min(1.0, score))

    def _apply_modifiers(
        self, total: float, rewards: Dict[str, float], critique: Optional[Any]
    ) -> float:
        """Apply bonus/penalty modifiers to total reward."""
        modified = total

        # Severe misleading penalty
        if rewards.get("no_misleading", 1.0) < self.config.misleading_penalty_threshold:
            modified *= 1.0 - self.config.severe_misleading_penalty

        # Perfect chart bonus
        if all(r >= 0.85 for r in rewards.values()):
            modified += self.config.perfect_chart_bonus

        # Quick approval bonus
        if critique and hasattr(critique, "is_good") and critique.is_good:
            modified += self.config.quick_approval_bonus

        return modified

    def get_dimension_breakdown(
        self, rewards: Dict[str, float]
    ) -> Dict[str, Dict[str, Any]]:
        """Get detailed breakdown of reward dimensions."""
        breakdown = {}

        for dim, score in rewards.items():
            if dim == "total":
                continue

            breakdown[dim] = {
                "score": score,
                "weight": self.weights.get(dim, 0),
                "weighted_score": score * self.weights.get(dim, 0),
                "description": self._get_dimension_description(dim),
            }

        return breakdown

    def _get_dimension_description(self, dimension: str) -> str:
        """Get human-readable description of a dimension."""
        descriptions = {
            "no_misleading": "Chart does not contain misleading elements",
            "chart_type_fit": "Chart type is appropriate for the data",
            "visual_clarity": "Chart is easy to read and understand",
            "data_ink_ratio": "Minimal non-data visual elements (Tufte principle)",
            "aesthetic": "Visual appeal and design quality",
            "accessibility": "Accessible to users with visual impairments",
        }
        return descriptions.get(dimension, "Unknown dimension")
