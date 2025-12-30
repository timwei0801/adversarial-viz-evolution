"""
Generator Agent - High-Quality Visualization Generator

The Generator's goal is to learn to create high-quality, non-misleading
visualizations through self-evolution guided by the evolved Critic (Blue Agent).
"""

from .agent import GeneratorAgent

__all__ = ["GeneratorAgent"]
