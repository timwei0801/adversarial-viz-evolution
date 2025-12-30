"""
Data Module

Contains data structures, chart configurations, and misleader type definitions.
"""

from .misleader_types import MisleaderType, MisleaderCategory, MISLEADER_TAXONOMY
from .chart_config import ChartConfig, AxisConfig, ColorConfig, AnnotationConfig

__all__ = [
    "MisleaderType",
    "MisleaderCategory",
    "MISLEADER_TAXONOMY",
    "ChartConfig",
    "AxisConfig",
    "ColorConfig",
    "AnnotationConfig",
]
