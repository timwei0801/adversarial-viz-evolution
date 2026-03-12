"""
Red Agent - Misleading Visualization Generator

The Red Agent's goal is to transform normal charts into misleading ones
while keeping the data accurate.
"""

from .agent import MisleadingChart, RedAgent, Severity
from .freeform_manipulator import (
    ConfigFieldMapper,
    ConfigModification,
    FreeFormManipulationRecord,
    FreeFormManipulator,
)
from .llm_strategy import (
    AttackSurfaceAnalysis,
    LLMStrategySelector,
    StrategyCombinator,
    StrategyPerformance,
    StrategyPerformanceTracker,
    StrategyRecommendation,
)
from .novelty_classifier import NoveltyClassifier, NoveltyResult
from .strategies import MisleadingStrategy, StrategySelector

__all__ = [
    "RedAgent",
    "MisleadingChart",
    "Severity",
    "MisleadingStrategy",
    "StrategySelector",
    # LLM-driven strategy
    "LLMStrategySelector",
    "AttackSurfaceAnalysis",
    "StrategyRecommendation",
    "StrategyCombinator",
    "StrategyPerformance",
    "StrategyPerformanceTracker",
    # Issue #39: Free-form manipulation
    "ConfigFieldMapper",
    "ConfigModification",
    "FreeFormManipulator",
    "FreeFormManipulationRecord",
    "NoveltyClassifier",
    "NoveltyResult",
]
