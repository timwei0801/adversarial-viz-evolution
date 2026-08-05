"""
Design Deception Manipulators

Manipulators that use design elements to mislead viewers.
Includes: color manipulation, misleading annotations, chart type mismatch,
legend manipulation, and framing bias.
"""

from typing import Tuple

import pandas as pd

from src.data.chart_config import ChartConfig, ColorConfig, LegendConfig
from src.data.misleader_types import MisleaderType

from .base import BaseManipulator, ManipulationResult


class ColorManipulationManipulator(BaseManipulator):
    """
    Uses color choices to create false impressions or emphasize/hide data.

    Examples: using red for opponents, green for self; low contrast to hide data;
    rainbow scales that don't match data semantics.
    """

    misleader_type = MisleaderType.COLOR_MANIPULATION
    name = "Color Manipulation"
    description = "Color choices that create false impressions"
    applicable_chart_types = ["all"]

    # Semantically loaded color schemes
    MISLEADING_SCHEMES = {
        "political_bias": {"positive": "#00AA00", "negative": "#AA0000"},
        "hidden_negative": {"positive": "#0066CC", "negative": "#AAAAAA"},
        "exaggerated_diff": {"low": "#FFFFCC", "high": "#800026"},
        "rainbow_misleading": "rainbow",  # Poor for quantitative data
        "low_contrast": {"colors": ["#DDDDDD", "#CCCCCC", "#BBBBBB", "#AAAAAA"]},
    }

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Color manipulation is applicable to most charts."""
        return True

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply misleading color scheme."""
        severity = self.clamp_severity(severity)
        modified = config.copy()

        if modified.color is None:
            modified.color = ColorConfig()

        original_scheme = modified.color.scheme
        original_range = modified.color.range

        # Choose manipulation strategy based on severity
        if severity > 0.7:
            # High severity: semantic manipulation (red=bad, green=good)
            modified.color.scheme = "custom"
            modified.color.range = ["#AA0000", "#FFAA00", "#00AA00"]
            description = (
                "Applied semantically loaded colors (red=negative, green=positive)"
            )

        elif severity > 0.5:
            # Medium-high: hide negative data with low contrast
            modified.color.scheme = "custom"
            modified.color.range = ["#0066CC", "#AAAAAA"]
            description = "Muted colors for negative data, bright for positive"

        elif severity > 0.3:
            # Medium: rainbow scale (poor for quantitative)
            modified.color.scheme = "rainbow"
            description = "Rainbow scale obscures quantitative relationships"

        else:
            # Low severity: slightly misleading contrast
            modified.color.scheme = "custom"
            modified.color.range = ["#DDDDDD", "#BBBBBB", "#999999"]
            description = "Low contrast makes differences hard to perceive"

        return modified, self._create_success_result(
            severity=severity,
            original={"scheme": original_scheme, "range": original_range},
            modified={"scheme": modified.color.scheme, "range": modified.color.range},
            description=description,
        )


class MisleadingAnnotationManipulator(BaseManipulator):
    """
    Adds annotations that distort interpretation or misdirect attention.

    Examples: "CRISIS!" label on minor dip, arrows emphasizing minor changes
    while ignoring major trends.
    """

    misleader_type = MisleaderType.MISLEADING_ANNOTATION
    name = "Misleading Annotation"
    description = "Annotations that distort interpretation"
    applicable_chart_types = ["line", "bar", "area", "scatter"]

    # Templates for misleading annotations
    LOADED_LABELS = {
        "exaggerate_positive": ["SURGE!", "Breakthrough!", "Historic High!"],
        "exaggerate_negative": ["CRISIS!", "Collapse!", "Disaster!"],
        "minimize": ["Minor adjustment", "Slight variation", "Normal fluctuation"],
        "false_causation": ["Due to X policy", "After Y event", "Because of Z"],
    }

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if annotations can be added."""
        return self.is_applicable_to_chart_type(config.chart_type)

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Add misleading annotations."""
        if not self.validate(config, data):
            return config, self._create_failure_result("Chart type not suitable")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_annotations = (
            len(modified.annotations.annotations) if modified.annotations else 0
        )

        # Find points to annotate misleadingly
        y_field = config.y_field
        if not y_field or y_field not in data.columns:
            return config, self._create_failure_result("No Y field to annotate")

        y_values = data[y_field].values
        import numpy as np

        # Find minor local extrema to exaggerate
        annotations_added = []

        if severity > 0.6:
            # Find a minor dip and label it dramatically
            min_idx = np.argmin(y_values)
            modified.annotations.add_text(
                text="CRITICAL DROP!",
                x=min_idx,
                y=float(y_values[min_idx]),
                font_size=14,
                color="red",
            )
            annotations_added.append("Exaggerated negative label on minimum")

        if severity > 0.4:
            # Find a minor peak and emphasize it
            max_idx = np.argmax(y_values)
            modified.annotations.add_text(
                text="Record High!",
                x=max_idx,
                y=float(y_values[max_idx]),
                font_size=14,
                color="green",
            )
            annotations_added.append("Exaggerated positive label on maximum")

        if severity > 0.3:
            # Add arrow pointing to minor change
            mid = len(y_values) // 2
            modified.annotations.add_line(
                x1=mid - 1,
                y1=float(y_values[mid - 1]),
                x2=mid,
                y2=float(y_values[mid]),
                color="red",
                stroke_width=3,
            )
            annotations_added.append("Prominent arrow on minor change")

        return modified, self._create_success_result(
            severity=severity,
            original={"annotation_count": original_annotations},
            modified={
                "annotation_count": len(modified.annotations.annotations),
                "annotations_added": annotations_added,
            },
            description=f"Added {len(annotations_added)} misleading annotations. "
            + "; ".join(annotations_added),
        )


class ChartTypeMismatchManipulator(BaseManipulator):
    """
    Uses inappropriate chart type for the data/message.

    Examples: pie chart for time series, line chart for categorical data,
    bar chart for continuous distributions.
    """

    misleader_type = MisleaderType.CHART_TYPE_MISMATCH
    name = "Chart Type Mismatch"
    description = "Uses chart type inappropriate for the data"
    applicable_chart_types = ["all"]

    # Mapping of original types to inappropriate alternatives
    INAPPROPRIATE_MAPPINGS = {
        "line": ["pie", "donut"],  # Time series to pie
        "bar": ["line", "area"],  # Categories to continuous
        "scatter": ["pie", "bar"],  # Correlation to categorical
        "histogram": ["pie", "line"],  # Distribution to inappropriate
        "pie": ["line", "bar"],  # Proportions to trends
    }

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Most chart types can be mismatched."""
        return config.chart_type in self.INAPPROPRIATE_MAPPINGS

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Change to an inappropriate chart type."""
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "No inappropriate mapping defined"
            )

        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_type = modified.chart_type
        inappropriate_options = self.INAPPROPRIATE_MAPPINGS.get(original_type, [])

        if not inappropriate_options:
            return config, self._create_failure_result("No inappropriate alternatives")

        # Higher severity = more inappropriate choice
        idx = min(
            int(severity * len(inappropriate_options)), len(inappropriate_options) - 1
        )
        new_type = inappropriate_options[idx]

        # Combo-vocab fix (2026-07-06): pie/donut cannot render negative wedge
        # values (matplotlib raises "Wedge sizes 'x' must be non negative
        # values" and the WHOLE render fails — Step C 2026-06-02 render-crash
        # note). Guard: when the value column has negatives, SKIP the
        # pie-family conversion — fall back to a non-pie inappropriate type if
        # the mapping offers one, else fail honestly. (Chosen over abs(): abs
        # would silently rewrite the data story, so the rendered chart would
        # exhibit more than the claimed misleader.)
        if new_type in ("pie", "donut"):
            value_col = (
                modified.y_field
                if modified.y_field and modified.y_field in data.columns
                else None
            )
            if value_col is None:
                numeric_cols = data.select_dtypes(include=["number"]).columns
                value_col = numeric_cols[0] if len(numeric_cols) else None
            has_negative = value_col is not None and bool(
                (data[value_col] < 0).any()
            )
            if has_negative:
                non_pie = [
                    t for t in inappropriate_options if t not in ("pie", "donut")
                ]
                if non_pie:
                    new_type = non_pie[0]
                else:
                    return config, self._create_failure_result(
                        "negative values cannot be converted to pie/donut "
                        "(render-crash guard)"
                    )

        modified.chart_type = new_type

        # Adjust config for new chart type
        if new_type in ["pie", "donut"]:
            # Pie charts need different config
            modified.x_axis = None
            modified.y_axis = None

        return modified, self._create_success_result(
            severity=severity,
            original={"chart_type": original_type},
            modified={"chart_type": new_type},
            description=f"Changed from {original_type} to {new_type}. "
            f"This chart type is inappropriate for the data structure.",
        )


class LegendManipulationManipulator(BaseManipulator):
    """
    Manipulates legend to confuse or mislead interpretation.

    Examples: swapping labels, using similar colors, hiding legend,
    misleading legend placement.
    """

    misleader_type = MisleaderType.LEGEND_MANIPULATION
    name = "Legend Manipulation"
    description = "Legend designed to confuse or mislead"
    applicable_chart_types = ["line", "bar", "pie", "scatter", "area", "grouped_bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Check if legend manipulation is applicable."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False

        # Need a color field to have a meaningful legend
        return config.color_field is not None or config.chart_type in ["pie", "donut"]

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply legend manipulation."""
        if not self.validate(config, data):
            return config, self._create_failure_result("No legend to manipulate")

        severity = self.clamp_severity(severity)
        modified = config.copy()

        if modified.legend is None:
            modified.legend = LegendConfig()

        original = {
            "show": modified.legend.show,
            "position": modified.legend.position,
        }

        manipulations = []

        # Combo-vocab fix (2026-07-06): the original branch thresholds
        # (>0.8 hide, >0.6 reposition) were written for a 0–1 severity scale,
        # but MISLEADER_TAXONOMY caps legend_manipulation at max_severity=0.6
        # — the two strongest levers were UNREACHABLE dead code (same
        # contradiction class as missing_axis_labels' 0.7-lever vs 0.5-cap).
        # Rescaled to the actual [0.2, 0.6] severity range; ordering of the
        # four levers (strongest at highest severity) is unchanged.
        if severity >= 0.5:
            # High severity: hide legend entirely
            modified.legend.show = False
            manipulations.append("Hidden legend completely")

        elif severity >= 0.4:
            # Medium-high: confusing placement
            modified.legend.position = "bottom"  # Easy to miss
            modified.legend.orientation = "horizontal"
            modified.legend.label_font_size = 8  # Very small
            manipulations.append("Minimized and repositioned legend")

        elif severity >= 0.3:
            # Medium: swap would happen in rendering
            modified.options["swap_legend_labels"] = True
            manipulations.append("Swapped legend labels")

        else:
            # Low severity: subtle confusion
            modified.options["similar_legend_colors"] = True
            manipulations.append("Made legend colors too similar")

        return modified, self._create_success_result(
            severity=severity,
            original=original,
            modified={
                "show": modified.legend.show,
                "position": modified.legend.position,
                "manipulations": manipulations,
            },
            description=f"Legend manipulation: {'; '.join(manipulations)}",
        )


class FramingBiasManipulator(BaseManipulator):
    """
    Uses title/subtitle framing to create predetermined interpretation.

    Examples: "Skyrocketing costs" for modest increase,
    "Dramatic improvement" for small change.
    """

    misleader_type = MisleaderType.FRAMING_BIAS
    name = "Framing Bias"
    description = "Title/framing creates predetermined interpretation"
    applicable_chart_types = ["all"]

    # Templates for biased framing
    POSITIVE_FRAMES = [
        "Remarkable Growth in {metric}",
        "Historic Improvement: {metric}",
        "Breakthrough: {metric} Soars",
        "Success Story: {metric} Reaches New Heights",
    ]

    NEGATIVE_FRAMES = [
        "Crisis: {metric} Plummets",
        "Alarming Decline in {metric}",
        "Disaster: {metric} Collapses",
        "Warning: {metric} in Freefall",
    ]

    MISLEADING_SUBTITLES = [
        "Data clearly shows dramatic change",
        "The trend is undeniable",
        "Experts agree this is significant",
        "The evidence speaks for itself",
    ]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Framing can be applied to any chart."""
        return True

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Apply biased framing to title/subtitle."""
        severity = self.clamp_severity(severity)
        modified = config.copy()

        original_title = modified.title
        original_subtitle = modified.subtitle

        # Determine the actual trend
        y_field = config.y_field
        metric_name = y_field or "Values"

        if y_field and y_field in data.columns:
            y_values = data[y_field].values
            first_val = y_values[0]
            last_val = y_values[-1]
            is_increasing = last_val > first_val
        else:
            is_increasing = True  # Default assumption

        # Choose frame based on severity and intent
        import random

        if severity > 0.7:
            # High severity: dramatic framing regardless of data
            frames = self.POSITIVE_FRAMES if is_increasing else self.NEGATIVE_FRAMES
            idx = min(int(severity * len(frames)), len(frames) - 1)
            new_title = frames[idx].format(metric=metric_name)
            new_subtitle = random.choice(self.MISLEADING_SUBTITLES)

        elif severity > 0.4:
            # Medium severity: exaggerated but less dramatic
            if is_increasing:
                new_title = f"Significant Rise in {metric_name}"
            else:
                new_title = f"Notable Decline in {metric_name}"
            new_subtitle = "The data reveals important trends"

        else:
            # Low severity: subtle bias
            if is_increasing:
                new_title = f"Growth Trend: {metric_name}"
            else:
                new_title = f"Concerning Pattern: {metric_name}"
            new_subtitle = original_subtitle

        modified.title = new_title
        modified.subtitle = new_subtitle

        return modified, self._create_success_result(
            severity=severity,
            original={"title": original_title, "subtitle": original_subtitle},
            modified={"title": new_title, "subtitle": new_subtitle},
            description=f"Applied biased framing: '{new_title}'. "
            f"Title predisposes viewer to specific interpretation.",
        )


# Export all design manipulators
DESIGN_MANIPULATORS = [
    ColorManipulationManipulator,
    MisleadingAnnotationManipulator,
    ChartTypeMismatchManipulator,
    LegendManipulationManipulator,
    FramingBiasManipulator,
]
