"""
Base Manipulator Classes

Defines the abstract base class and result structures for all manipulators.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType


@dataclass
class ManipulationResult:
    """Result of applying a manipulation to a chart configuration."""

    success: bool
    misleader_type: MisleaderType
    severity_applied: float
    original_values: Dict[str, Any] = field(default_factory=dict)
    modified_values: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "success": self.success,
            "misleader_type": self.misleader_type.value,
            "severity_applied": self.severity_applied,
            "original_values": self.original_values,
            "modified_values": self.modified_values,
            "description": self.description,
            "warnings": self.warnings,
        }


class BaseManipulator(ABC):
    """
    Abstract base class for all chart manipulators.

    Each manipulator implements a specific type of misleading transformation
    that can be applied to a ChartConfig object.
    """

    # Class attributes to be defined by subclasses
    misleader_type: MisleaderType
    name: str
    description: str
    applicable_chart_types: List[str] = ["all"]

    @abstractmethod
    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """
        Apply the misleading manipulation to a chart configuration.

        Args:
            config: The original chart configuration
            data: The data being visualized
            severity: Manipulation intensity from 0.0 (subtle) to 1.0 (obvious)

        Returns:
            Tuple of (modified_config, manipulation_result)
        """
        pass

    @abstractmethod
    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """
        Check if this manipulation can be applied to the given chart/data.

        Args:
            config: The chart configuration to check
            data: The data being visualized

        Returns:
            True if the manipulation is applicable, False otherwise
        """
        pass

    def get_severity_range(self) -> Tuple[float, float]:
        """Get the valid severity range for this manipulator."""
        from src.data.misleader_types import MISLEADER_TAXONOMY

        metadata = MISLEADER_TAXONOMY.get(self.misleader_type)
        if metadata:
            return (metadata.min_severity, metadata.max_severity)
        return (0.1, 1.0)

    def clamp_severity(self, severity: float) -> float:
        """Clamp severity to valid range for this manipulator."""
        min_sev, max_sev = self.get_severity_range()
        return max(min_sev, min(max_sev, severity))

    def apply_with_data(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> "Tuple[ChartConfig, pd.DataFrame, ManipulationResult]":
        """
        Apply manipulation, potentially mutating data.

        Default implementation delegates to apply() (config-only path) and
        returns the original data unchanged.  Data-layer manipulators (修6)
        override this method to also return a modified DataFrame.

        Args:
            config: The original chart configuration
            data: The data being visualized
            severity: Manipulation intensity from 0.0 (subtle) to 1.0 (obvious)

        Returns:
            Tuple of (modified_config, data_possibly_modified, manipulation_result)
        """
        modified_config, result = self.apply(
            config=config, data=data, severity=severity
        )
        return modified_config, data, result

    def is_applicable_to_chart_type(self, chart_type: str) -> bool:
        """Check if this manipulator applies to the given chart type."""
        if "all" in self.applicable_chart_types:
            return True
        return chart_type in self.applicable_chart_types

    def _create_success_result(
        self,
        severity: float,
        original: Dict[str, Any],
        modified: Dict[str, Any],
        description: str,
        warnings: Optional[List[str]] = None,
    ) -> ManipulationResult:
        """Helper to create a successful manipulation result."""
        return ManipulationResult(
            success=True,
            misleader_type=self.misleader_type,
            severity_applied=severity,
            original_values=original,
            modified_values=modified,
            description=description,
            warnings=warnings or [],
        )

    def _create_failure_result(
        self,
        reason: str,
        warnings: Optional[List[str]] = None,
    ) -> ManipulationResult:
        """Helper to create a failed manipulation result."""
        return ManipulationResult(
            success=False,
            misleader_type=self.misleader_type,
            severity_applied=0.0,
            description=f"Manipulation failed: {reason}",
            warnings=warnings or [],
        )
