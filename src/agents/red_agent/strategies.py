"""
Misleading Strategies for Red Agent

This module contains the strategy classes that the Red Agent uses
to generate misleading visualizations.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from enum import Enum


class StrategyCategory(Enum):
    """Categories of misleading strategies."""
    AXIS_MANIPULATION = "axis_manipulation"
    SCALE_DISTORTION = "scale_distortion"
    VISUAL_ENCODING = "visual_encoding"
    DATA_PRESENTATION = "data_presentation"
    CHART_TYPE = "chart_type"
    LABELING = "labeling"


@dataclass
class MisleadingStrategy:
    """
    Represents a strategy for creating misleading visualizations.
    """
    name: str
    category: StrategyCategory
    description: str
    parameters: Dict[str, Any]
    severity: float  # 0.0 to 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category.value,
            "description": self.description,
            "parameters": self.parameters,
            "severity": self.severity
        }


class StrategySelector:
    """
    Selects appropriate misleading strategies based on context.
    """

    def __init__(self, allowed_categories: Optional[List[StrategyCategory]] = None):
        self.allowed_categories = allowed_categories or list(StrategyCategory)
        self._load_strategies()

    def _load_strategies(self) -> None:
        """Load available strategies."""
        self.strategies = {
            # Axis manipulation strategies
            "truncated_axis": MisleadingStrategy(
                name="truncated_axis",
                category=StrategyCategory.AXIS_MANIPULATION,
                description="Start Y-axis at a non-zero value to exaggerate differences",
                parameters={"truncate_percent": 0.5},
                severity=0.6
            ),
            "inverted_axis": MisleadingStrategy(
                name="inverted_axis",
                category=StrategyCategory.AXIS_MANIPULATION,
                description="Invert axis direction to confuse interpretation",
                parameters={"axis": "y"},
                severity=0.8
            ),
            "inconsistent_intervals": MisleadingStrategy(
                name="inconsistent_intervals",
                category=StrategyCategory.AXIS_MANIPULATION,
                description="Use non-uniform intervals on axis",
                parameters={"interval_ratios": [1, 1.5, 2, 3]},
                severity=0.5
            ),

            # Scale distortion strategies
            "aspect_ratio": MisleadingStrategy(
                name="aspect_ratio",
                category=StrategyCategory.SCALE_DISTORTION,
                description="Distort aspect ratio to change perceived trends",
                parameters={"width_ratio": 0.5, "height_ratio": 1.0},
                severity=0.5
            ),
            "dual_axis_manipulation": MisleadingStrategy(
                name="dual_axis_manipulation",
                category=StrategyCategory.SCALE_DISTORTION,
                description="Use dual axes with misleading scales",
                parameters={"left_scale": 1.0, "right_scale": 10.0},
                severity=0.7
            ),

            # Visual encoding strategies
            "inappropriate_color": MisleadingStrategy(
                name="inappropriate_color",
                category=StrategyCategory.VISUAL_ENCODING,
                description="Use colors that mislead interpretation",
                parameters={"scheme": "diverging_for_sequential"},
                severity=0.4
            ),
            "3d_distortion": MisleadingStrategy(
                name="3d_distortion",
                category=StrategyCategory.VISUAL_ENCODING,
                description="Apply 3D effects that distort perception",
                parameters={"perspective_angle": 45},
                severity=0.7
            ),
            "area_vs_length": MisleadingStrategy(
                name="area_vs_length",
                category=StrategyCategory.VISUAL_ENCODING,
                description="Encode values as area when length is expected",
                parameters={"encoding_type": "area"},
                severity=0.6
            ),

            # Data presentation strategies
            "cherry_picking": MisleadingStrategy(
                name="cherry_picking",
                category=StrategyCategory.DATA_PRESENTATION,
                description="Show only selected data ranges",
                parameters={"selected_range": [0.3, 0.7]},
                severity=0.7
            ),
            "missing_context": MisleadingStrategy(
                name="missing_context",
                category=StrategyCategory.DATA_PRESENTATION,
                description="Omit important contextual information",
                parameters={"hidden_info": ["baseline", "comparison"]},
                severity=0.5
            ),

            # Chart type strategies
            "inappropriate_chart_type": MisleadingStrategy(
                name="inappropriate_chart_type",
                category=StrategyCategory.CHART_TYPE,
                description="Use a chart type inappropriate for the data",
                parameters={"wrong_type": "pie"},
                severity=0.6
            ),

            # Labeling strategies
            "misleading_title": MisleadingStrategy(
                name="misleading_title",
                category=StrategyCategory.LABELING,
                description="Use a title that misleads interpretation",
                parameters={"title_bias": "positive"},
                severity=0.5
            ),
        }

    def get_strategy(self, name: str) -> Optional[MisleadingStrategy]:
        """Get a specific strategy by name."""
        return self.strategies.get(name)

    def get_strategies_by_category(
        self,
        category: StrategyCategory
    ) -> List[MisleadingStrategy]:
        """Get all strategies in a category."""
        return [s for s in self.strategies.values() if s.category == category]

    def get_applicable_strategies(
        self,
        chart_type: str,
        data_characteristics: Dict[str, Any]
    ) -> List[MisleadingStrategy]:
        """Get strategies applicable to a specific chart and data."""
        applicable = []

        for strategy in self.strategies.values():
            if strategy.category not in self.allowed_categories:
                continue

            # Check chart type compatibility
            if self._is_compatible(strategy, chart_type, data_characteristics):
                applicable.append(strategy)

        return applicable

    def _is_compatible(
        self,
        strategy: MisleadingStrategy,
        chart_type: str,
        data_characteristics: Dict[str, Any]
    ) -> bool:
        """Check if a strategy is compatible with the chart."""
        # Define compatibility rules
        compatibility = {
            "truncated_axis": ["bar", "line", "area"],
            "inverted_axis": ["bar", "line", "scatter"],
            "3d_distortion": ["bar", "pie"],
            "dual_axis_manipulation": ["line", "bar"],
            "aspect_ratio": ["line", "area", "scatter"],
            "inappropriate_chart_type": ["all"],
            "cherry_picking": ["line", "bar", "area"],
            "inappropriate_color": ["all"],
            "area_vs_length": ["bubble", "pictogram"],
            "inconsistent_intervals": ["bar", "line"],
            "missing_context": ["all"],
            "misleading_title": ["all"],
        }

        allowed_charts = compatibility.get(strategy.name, [])
        return "all" in allowed_charts or chart_type in allowed_charts
