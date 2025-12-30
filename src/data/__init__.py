"""
Data Module

Contains data structures, chart configurations, and misleader type definitions.
"""

from .chart_config import AnnotationConfig, AxisConfig, ChartConfig, ColorConfig
from .misleader_types import MISLEADER_TAXONOMY, MisleaderCategory, MisleaderType

__all__ = [
    "MisleaderType",
    "MisleaderCategory",
    "MISLEADER_TAXONOMY",
    "ChartConfig",
    "AxisConfig",
    "ColorConfig",
    "AnnotationConfig",
]
