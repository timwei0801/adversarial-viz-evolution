"""
AI Agents for Adversarial Visualization Training

This module contains three main agents:
- RedAgent: Generates misleading visualizations
- BlueAgent: Detects misleading visualizations
- GeneratorAgent: Learns to generate high-quality visualizations
"""

from .base import BaseAgent
from .blue_agent import BlueAgent
from .generator import GeneratorAgent
from .red_agent import RedAgent

__all__ = ["BaseAgent", "RedAgent", "BlueAgent", "GeneratorAgent"]
