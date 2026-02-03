"""
Red Agent - Misleading Visualization Generator

The Red Agent's goal is to transform normal charts into misleading ones
while keeping the data accurate.
"""

from .agent import MisleadingChart, RedAgent, Severity
from .llm_strategy import (
    AttackSurfaceAnalysis,
    LLMStrategySelector,
    StrategyCombinator,
    StrategyPerformance,
    StrategyPerformanceTracker,
    StrategyRecommendation,
)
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
]
