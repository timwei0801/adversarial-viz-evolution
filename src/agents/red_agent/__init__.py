"""
Red Agent - Misleading Visualization Generator

The Red Agent's goal is to transform normal charts into misleading ones
while keeping the data accurate.
"""

from .agent import RedAgent
from .strategies import MisleadingStrategy, StrategySelector

__all__ = ["RedAgent", "MisleadingStrategy", "StrategySelector"]
