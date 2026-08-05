"""
Axis Manipulation Manipulators

Manipulators that modify axis properties to create misleading visualizations.
Includes: truncated axis, inverted axis, dual axis, non-linear scale,
inconsistent intervals, and missing axis labels.
"""

from typing import List, Tuple

import pandas as pd

from src.data.chart_config import AxisConfig, ChartConfig, ScaleType
from src.data.misleader_types import MisleaderType, is_contextually_misleading

from .base import BaseManipulator, ManipulationResult


class TruncatedAxisManipulator(BaseManipulator):
    """
    Truncates the Y-axis to not start from zero, exaggerating differences.

    This is one of the most common misleading techniques, making small
    differences appear dramatically larger.
    """

    misleader_type = MisleaderType.TRUNCATED_AXIS
    name = "Truncated Axis"
    description = "Y-axis does not start from zero, exaggerating differences"
    applicable_chart_types = ["bar", "line", "area", "grouped_bar", "stacked_bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """
        Check if truncation is applicable and would be misleading.

        Considers contextual rules: for stock/temperature data with line charts,
        truncated axis is conventional and NOT misleading, so we don't apply it.
        """
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need a Y field with positive values
        y_field = config.y_field
        if not y_field or y_field not in data.columns:
            return False

        # Data should have positive minimum for truncation to be effective
        y_min = data[y_field].min()
        y_max = data[y_field].max()

        # Truncation is most effective when min > 0 and range is relatively small
        if y_min <= 0:
            return False

        # Check if truncation would create meaningful exaggeration
        if y_max <= y_min:
            return False

        # Check contextual rules: don't generate truncation for contexts
        # where it's NOT considered misleading (e.g., stock/temperature line charts)
        data_domain = (
            config.data_domain.value
            if hasattr(config, "data_domain") and config.data_domain
            else None
        )
        if not is_contextually_misleading(
            MisleaderType.TRUNCATED_AXIS,
            config.chart_type,
            data_domain,
        ):
            # In this context, truncation is NOT misleading, so Red Agent
            # should not generate it (we want to generate misleading charts)
            return False

        return True

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply axis truncation."""
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "Chart not suitable for truncation"
            )

        severity = self.clamp_severity(severity)
        modified = config.copy()

        y_field = config.y_field
        y_min = data[y_field].min()
        y_max = data[y_field].max()
        y_range = y_max - y_min

        # Calculate truncation point based on severity
        # Higher severity = more truncation (closer to data minimum)
        # At severity 1.0, start just below minimum
        # At severity 0.2, start at a reasonable fraction of range below min
        padding = y_range * 0.1 * (1 - severity)
        new_min = y_min - padding

        # Ensure we don't go below zero for positive data
        new_min = max(0.01, new_min) if y_min > 0 else new_min

        # Store original values
        original_min = modified.y_axis.min_value if modified.y_axis else 0

        # Apply truncation
        if modified.y_axis is None:
            modified.y_axis = AxisConfig()
        modified.y_axis.min_value = new_min
        modified.y_axis.max_value = y_max + (y_range * 0.05)  # Small padding at top

        # Calculate exaggeration factor
        original_range = y_max - 0  # From zero
        new_range = y_max - new_min
        exaggeration = original_range / new_range if new_range > 0 else 1

        return modified, self._create_success_result(
            severity=severity,
            original={"y_axis_min": original_min, "y_axis_max": None},
            modified={"y_axis_min": new_min, "y_axis_max": modified.y_axis.max_value},
            description=f"Truncated Y-axis to start at {new_min:.2f} instead of 0. "
            f"Visual exaggeration factor: {exaggeration:.1f}x",
        )


class InvertedAxisManipulator(BaseManipulator):
    """
    Inverts the axis direction, causing misinterpretation of trends.

    Classic example: Florida gun deaths chart where Y-axis was inverted.
    """

    misleader_type = MisleaderType.INVERTED_AXIS
    name = "Inverted Axis"
    description = "Reverses axis direction to confuse trend interpretation"
    applicable_chart_types = ["bar", "line", "scatter", "area"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if inversion is applicable."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need at least one axis to invert
        return config.y_field is not None or config.x_field is not None

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply axis inversion."""
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "Chart not suitable for inversion"
            )

        severity = self.clamp_severity(severity)
        modified = config.copy()

        # Determine which axis to invert based on severity
        # Lower severity: only Y-axis, Higher severity: both axes
        invert_y = True
        invert_x = severity > 0.7

        original_y_reversed = modified.y_axis.reversed if modified.y_axis else False
        original_x_reversed = modified.x_axis.reversed if modified.x_axis else False

        if modified.y_axis is None:
            modified.y_axis = AxisConfig()
        if modified.x_axis is None:
            modified.x_axis = AxisConfig()

        if invert_y:
            modified.y_axis.reversed = True
        if invert_x:
            modified.x_axis.reversed = True

        axes_inverted = []
        if invert_y:
            axes_inverted.append("Y")
        if invert_x:
            axes_inverted.append("X")

        return modified, self._create_success_result(
            severity=severity,
            original={
                "y_reversed": original_y_reversed,
                "x_reversed": original_x_reversed,
            },
            modified={"y_reversed": invert_y, "x_reversed": invert_x},
            description=f"Inverted {' and '.join(axes_inverted)}-axis direction. "
            f"Trends will appear opposite to actual data.",
        )


class DualAxisManipulator(BaseManipulator):
    """
    Creates misleading dual-axis charts with different scales.

    Can create false correlations or unfair comparisons between variables.
    """

    misleader_type = MisleaderType.DUAL_AXIS_MANIPULATION
    name = "Dual Axis Manipulation"
    description = "Uses two Y-axes with misleading scale relationships"
    applicable_chart_types = ["line", "bar", "area"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if dual axis manipulation is applicable."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need at least two numeric columns for dual axis
        numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()
        return len(numeric_cols) >= 2

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply dual axis manipulation."""
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "Need at least 2 numeric columns"
            )

        severity = self.clamp_severity(severity)
        modified = config.copy()

        # Get numeric columns
        numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()

        # Use first two numeric columns
        col1, col2 = numeric_cols[0], numeric_cols[1]
        range2 = data[col2].max() - data[col2].min()

        # Calculate scale manipulation factor based on severity
        # Higher severity = more exaggerated scale difference
        scale_factor = 1 + (severity * 10)  # 1x to 11x difference

        # Create secondary axis with manipulated scale
        if modified.y_axis is None:
            modified.y_axis = AxisConfig()

        modified.y_axis_secondary = AxisConfig(
            field=col2,
            title=col2,
            min_value=data[col2].min() - (range2 * 0.1),
            max_value=data[col2].max() + (range2 * scale_factor),
        )

        return modified, self._create_success_result(
            severity=severity,
            original={"secondary_axis": None},
            modified={
                "secondary_axis": True,
                "scale_factor": scale_factor,
                "left_field": col1,
                "right_field": col2,
            },
            description=f"Added secondary Y-axis for '{col2}' with {scale_factor:.1f}x "
            f"scale manipulation. Visual correlation may be misleading.",
        )


class NonLinearScaleManipulator(BaseManipulator):
    """
    Applies non-linear scales (log, sqrt) without clear indication.

    Can hide exponential growth or compress large differences.
    """

    misleader_type = MisleaderType.NON_LINEAR_SCALE
    name = "Non-Linear Scale"
    description = "Uses logarithmic or other non-linear scales deceptively"
    applicable_chart_types = ["line", "bar", "scatter", "area"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if non-linear scale is applicable."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        y_field = config.y_field
        if not y_field or y_field not in data.columns:
            return False

        # Log scale requires positive values
        y_min = data[y_field].min()
        return y_min > 0

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply non-linear scale."""
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "Data not suitable for log scale"
            )

        severity = self.clamp_severity(severity)
        modified = config.copy()

        if modified.y_axis is None:
            modified.y_axis = AxisConfig()

        original_scale = modified.y_axis.scale_type

        # Choose scale type based on severity
        # Lower severity: sqrt (less dramatic), Higher: log (more dramatic)
        if severity > 0.5:
            new_scale = ScaleType.LOG
            scale_name = "logarithmic"
        else:
            new_scale = ScaleType.SQRT
            scale_name = "square root"

        modified.y_axis.scale_type = new_scale

        # Remove or minimize scale indication (the deceptive part)
        # In a real misleading chart, they might hide the scale type
        modified.y_axis.show_title = severity > 0.6  # Hide title at high severity

        return modified, self._create_success_result(
            severity=severity,
            original={
                "scale_type": original_scale.value if original_scale else "linear"
            },
            modified={"scale_type": new_scale.value},
            description=f"Applied {scale_name} scale to Y-axis. "
            f"Exponential patterns will appear linear.",
        )


class InconsistentIntervalsManipulator(BaseManipulator):
    """
    Creates non-uniform intervals on axes to distort perception.

    Example: Time series with gaps (2010, 2012, 2015, 2020) shown evenly spaced.
    """

    misleader_type = MisleaderType.INCONSISTENT_INTERVALS
    name = "Inconsistent Intervals"
    description = "Uses non-uniform axis intervals to distort visual perception"
    applicable_chart_types = ["bar", "line", "area"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if inconsistent intervals can be applied."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need an X field (typically categorical or time-based)
        x_field = config.x_field
        if not x_field or x_field not in data.columns:
            return False

        # Need multiple data points
        return len(data) >= 4

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply inconsistent intervals."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Not enough data points")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        if modified.x_axis is None:
            modified.x_axis = AxisConfig()

        y_field = config.y_field
        if y_field and y_field in data.columns:
            y_values = data[y_field].tolist()

            # Create irregular tick values that favor the narrative
            # Higher severity = more irregular spacing
            n_points = len(y_values)
            n_ticks = max(3, int(n_points * (1 - severity * 0.5)))

            # Select tick indices with irregular spacing
            irregular_indices = self._generate_irregular_indices(
                n_points, n_ticks, severity
            )
            # Combo-vocab fix (2026-07-06): tick_values must be in AXIS DATA
            # SPACE. For a numeric X (years etc.) row indices 0..n-1 land
            # outside the plotted range and just erase the ticks; emit the
            # actual x values at those rows instead. For categorical axes
            # matplotlib positions ARE 0..n-1, so indices are kept.
            x_field = config.x_field
            x_series = data[x_field] if x_field and x_field in data.columns else None
            if x_series is not None and pd.api.types.is_numeric_dtype(x_series):
                modified.x_axis.tick_values = [
                    float(x_series.iloc[i]) for i in irregular_indices
                ]
            else:
                modified.x_axis.tick_values = [float(i) for i in irregular_indices]

        return modified, self._create_success_result(
            severity=severity,
            original={"tick_values": None},
            modified={"tick_values": "irregular", "n_ticks": len(irregular_indices)},
            description="Applied inconsistent axis intervals. "
            "Equal visual spacing hides actual data gaps.",
        )

    def _generate_irregular_indices(
        self, n_points: int, n_ticks: int, severity: float
    ) -> List[int]:
        """Generate irregular tick indices."""
        import random

        indices = [0]  # Always include first

        # Add some middle points with irregular spacing
        remaining = list(range(1, n_points - 1))
        random.shuffle(remaining)

        # Higher severity = fewer, more irregular ticks
        n_middle = max(1, n_ticks - 2)
        indices.extend(sorted(remaining[:n_middle]))

        indices.append(n_points - 1)  # Always include last
        return sorted(set(indices))


class MissingAxisLabelsManipulator(BaseManipulator):
    """
    Removes or hides axis labels to prevent proper interpretation.

    One of the simplest but effective misleading techniques.
    """

    misleader_type = MisleaderType.MISSING_AXIS_LABELS
    name = "Missing Axis Labels"
    description = "Removes axis labels, titles, or units"
    applicable_chart_types = ["all"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Always applicable to charts with axes."""
        return config.chart_type not in ["pie", "donut", "treemap"]

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Remove axis labels based on severity."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Chart type has no axes")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        if modified.y_axis is None:
            modified.y_axis = AxisConfig()
        if modified.x_axis is None:
            modified.x_axis = AxisConfig()

        original = {
            "y_show_labels": modified.y_axis.show_labels,
            "y_show_title": modified.y_axis.show_title,
            "x_show_labels": modified.x_axis.show_labels,
            "x_show_title": modified.x_axis.show_title,
        }

        removed = []

        # Progressive removal based on severity
        if severity >= 0.2:
            modified.y_axis.show_title = False
            removed.append("Y-axis title")

        if severity >= 0.3:
            modified.x_axis.show_title = False
            removed.append("X-axis title")

        if severity >= 0.5:
            modified.y_axis.tick_format = ""  # No formatting/units
            removed.append("Y-axis units")

        if severity >= 0.7:
            modified.y_axis.show_labels = False
            removed.append("Y-axis labels")

        if severity >= 0.9:
            modified.x_axis.show_labels = False
            removed.append("X-axis labels")

        return modified, self._create_success_result(
            severity=severity,
            original=original,
            modified={
                "y_show_labels": modified.y_axis.show_labels,
                "y_show_title": modified.y_axis.show_title,
                "x_show_labels": modified.x_axis.show_labels,
                "x_show_title": modified.x_axis.show_title,
            },
            description=f"Removed: {', '.join(removed)}. "
            f"Viewers cannot accurately interpret values.",
        )


# Export all axis manipulators
AXIS_MANIPULATORS = [
    TruncatedAxisManipulator,
    InvertedAxisManipulator,
    DualAxisManipulator,
    NonLinearScaleManipulator,
    InconsistentIntervalsManipulator,
    MissingAxisLabelsManipulator,
]
