"""
AI Agents for Adversarial Visualization Training

This module contains three main agents:
- RedAgent: Generates misleading visualizations
- BlueAgent: Detects misleading visualizations
- GeneratorAgent: Learns to generate high-quality visualizations
"""

from .base import BaseAgent
from .red_agent import RedAgent
from .blue_agent import BlueAgent
from .generator import GeneratorAgent

__all__ = ["BaseAgent", "RedAgent", "BlueAgent", "GeneratorAgent"]
