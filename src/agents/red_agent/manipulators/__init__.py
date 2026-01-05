"""
Manipulators Module for Red Agent

This module contains manipulator classes that apply misleading transformations
to chart configurations. Each manipulator implements a specific type of
visualization deception.
"""

from .base import BaseManipulator, ManipulationResult
from .registry import ManipulatorRegistry, get_manipulator, list_manipulators

__all__ = [
    "BaseManipulator",
    "ManipulationResult",
    "ManipulatorRegistry",
    "get_manipulator",
    "list_manipulators",
]
