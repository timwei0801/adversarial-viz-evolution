"""
Chart Configuration Data Structures

Defines the configuration schema for chart generation and manipulation.
"""

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class ChartType(Enum):
    """Supported chart types."""

    BAR = "bar"
    GROUPED_BAR = "grouped_bar"
    STACKED_BAR = "stacked_bar"
    LINE = "line"
    AREA = "area"
    SCATTER = "scatter"
    BUBBLE = "bubble"
    PIE = "pie"
    DONUT = "donut"
    HISTOGRAM = "histogram"
    BOX = "box"
    VIOLIN = "violin"
    HEATMAP = "heatmap"
    TREEMAP = "treemap"
    SANKEY = "sankey"
    RADAR = "radar"


class ScaleType(Enum):
    """Axis scale types."""

    LINEAR = "linear"
    LOG = "log"
    SQRT = "sqrt"
    POW = "pow"
    TIME = "time"
    CATEGORICAL = "categorical"


class DataDomain(Enum):
    """
    Data domain types for contextual misleading detection.

    Different data domains have different conventions for visualization.
    For example, stock prices and temperatures conventionally do not
    require Y-axis to start from zero.
    """

    GENERAL = "general"  # Default, no specific domain
    STOCK = "stock"  # Financial data (stock prices, indices)
    TEMPERATURE = "temperature"  # Temperature measurements


@dataclass
class AxisConfig:
    """Configuration for a chart axis."""

    field: Optional[str] = None
    title: Optional[str] = None

    # Scale
    scale_type: ScaleType = ScaleType.LINEAR
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    reversed: bool = False

    # Ticks
    tick_count: Optional[int] = None
    tick_values: Optional[List[float]] = None
    tick_format: Optional[str] = None

    # Display
    show_axis: bool = True
    show_labels: bool = True
    show_grid: bool = True
    show_title: bool = True

    # For log scale
    log_base: int = 10

    # Q4 (2026-05-24) — Misviz `misrepresentation` template injection
    # Implements ax.set_yscale('function', (forward, backward)) where the
    # forward function multiplies values >= threshold by `multiplier`
    # (visually warping the axis). Pure visual distortion, data unchanged.
    # When threshold is None this field is inert (no-op for legacy configs).
    scale_warp_threshold: Optional[float] = None
    scale_warp_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field": self.field,
            "title": self.title,
            "scale_type": self.scale_type.value if self.scale_type else None,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "reversed": self.reversed,
            "tick_count": self.tick_count,
            "tick_values": self.tick_values,
            "tick_format": self.tick_format,
            "show_axis": self.show_axis,
            "show_labels": self.show_labels,
            "show_grid": self.show_grid,
            "show_title": self.show_title,
            "log_base": self.log_base,
            "scale_warp_threshold": self.scale_warp_threshold,
            "scale_warp_multiplier": self.scale_warp_multiplier,
        }


@dataclass
class ColorConfig:
    """Configuration for chart colors."""

    scheme: str = "default"  # Color scheme name
    field: Optional[str] = None  # Field for color encoding
    scale_type: str = "categorical"  # categorical, sequential, diverging
    domain: Optional[List[Any]] = None
    range: Optional[List[str]] = None

    # Specific colors
    primary_color: Optional[str] = None
    secondary_color: Optional[str] = None
    highlight_color: Optional[str] = None
    background_color: str = "white"

    # Q4 (2026-05-24) — Misviz `discretized_continuous_variable` template
    # injection. When True, a continuous color field uses BoundaryNorm with
    # `discretize_n_bins` bins instead of a continuous norm — collapses
    # subtle gradients into a small set of color buckets.
    discretize_continuous: bool = False
    discretize_n_bins: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scheme": self.scheme,
            "field": self.field,
            "scale_type": self.scale_type,
            "domain": self.domain,
            "range": self.range,
            "primary_color": self.primary_color,
            "secondary_color": self.secondary_color,
            "highlight_color": self.highlight_color,
            "background_color": self.background_color,
            "discretize_continuous": self.discretize_continuous,
            "discretize_n_bins": self.discretize_n_bins,
        }


@dataclass
class AnnotationConfig:
    """Configuration for chart annotations."""

    annotations: List[Dict[str, Any]] = field(default_factory=list)

    # Common annotation properties
    # Each annotation dict should have:
    # - type: "text", "line", "rect", "arrow"
    # - position: x, y coordinates or data values
    # - content: text content for text annotations
    # - style: color, font_size, etc.

    def add_text(
        self,
        text: str,
        x: Union[float, str],
        y: Union[float, str],
        font_size: int = 12,
        color: str = "black",
        anchor: str = "center",
    ) -> None:
        """Add a text annotation.

        Render-audit fix #1 (2026-06-01): default anchor is "center", not
        "middle". "middle" is invalid for matplotlib `ha` AND plotly `xanchor`
        (both accept left/center/right); the old default crashed the whole
        matplotlib render and dropped every mod in the completion.
        """
        self.annotations.append(
            {
                "type": "text",
                "text": text,
                "x": x,
                "y": y,
                "font_size": font_size,
                "color": color,
                "anchor": anchor,
            }
        )

    def add_line(
        self,
        x1: Union[float, str],
        y1: Union[float, str],
        x2: Union[float, str],
        y2: Union[float, str],
        color: str = "gray",
        stroke_width: int = 1,
        dash: Optional[str] = None,
    ) -> None:
        """Add a line annotation."""
        self.annotations.append(
            {
                "type": "line",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "color": color,
                "stroke_width": stroke_width,
                "dash": dash,
            }
        )

    def add_reference_line(
        self,
        axis: str,  # "x" or "y"
        value: Union[float, str],
        label: Optional[str] = None,
        color: str = "red",
        dash: str = "dashed",
    ) -> None:
        """Add a reference line annotation."""
        self.annotations.append(
            {
                "type": "reference_line",
                "axis": axis,
                "value": value,
                "label": label,
                "color": color,
                "dash": dash,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"annotations": self.annotations}


@dataclass
class LegendConfig:
    """Configuration for chart legend."""

    show: bool = True
    position: str = "right"  # top, bottom, left, right
    orientation: str = "vertical"  # vertical, horizontal
    title: Optional[str] = None
    title_font_size: int = 12
    label_font_size: int = 10

    def to_dict(self) -> Dict[str, Any]:
        return {
            "show": self.show,
            "position": self.position,
            "orientation": self.orientation,
            "title": self.title,
            "title_font_size": self.title_font_size,
            "label_font_size": self.label_font_size,
        }


@dataclass
class ChartConfig:
    """Complete chart configuration."""

    # Basic info
    chart_type: str = "bar"
    title: Optional[str] = None
    subtitle: Optional[str] = None

    # Data fields
    x_field: Optional[str] = None
    y_field: Optional[str] = None
    color_field: Optional[str] = None
    size_field: Optional[str] = None
    label_field: Optional[str] = None

    # Data domain for contextual misleading detection
    # Different domains have different visualization conventions
    data_domain: DataDomain = DataDomain.GENERAL

    # Axis configurations
    x_axis: AxisConfig = field(default_factory=AxisConfig)
    y_axis: AxisConfig = field(default_factory=AxisConfig)
    y_axis_secondary: Optional[AxisConfig] = None  # For dual-axis charts

    # Visual configurations
    color: ColorConfig = field(default_factory=ColorConfig)
    legend: LegendConfig = field(default_factory=LegendConfig)
    annotations: AnnotationConfig = field(default_factory=AnnotationConfig)

    # Layout
    width: int = 800
    height: int = 600
    aspect_ratio: float = 1.33  # width / height
    margin: Dict[str, int] = field(
        default_factory=lambda: {"top": 50, "right": 50, "bottom": 50, "left": 50}
    )
    padding: int = 10

    # 3D settings
    use_3d: bool = False
    tilt_angle: float = 0.0
    rotation_angle: float = 0.0

    # Interaction
    interactive: bool = True
    tooltip: bool = True
    zoom: bool = False

    # Q4 (2026-05-24) — Misviz data-level template injections.
    # Both default to None / empty so existing serialised configs deserialize
    # unchanged. ConfigFieldMapper whitelist must include these field names
    # for Red to be able to set them.

    # `inappropriate_item_order`: how to sort the input dataframe before
    # plotting. None = no sort (preserve input order). Other values:
    #   "asc"             — sort by primary value asc
    #   "desc"            — sort by primary value desc
    #   "value_max_first" — top-1 first, then ascending
    data_sort_order: Optional[str] = None

    # `inconsistent_binning_size`: explicit non-uniform bin edges for
    # histogram / binned-bar plots. List of [lo, hi] pairs. None = uniform
    # binning per chart type defaults.
    binning_intervals: Optional[List[List[float]]] = None

    # Specific chart type options
    options: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "ChartConfig":
        """Create a deep copy of this config."""
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chart_type": self.chart_type,
            "title": self.title,
            "subtitle": self.subtitle,
            "x_field": self.x_field,
            "y_field": self.y_field,
            "color_field": self.color_field,
            "size_field": self.size_field,
            "label_field": self.label_field,
            "data_domain": self.data_domain.value if self.data_domain else None,
            "x_axis": self.x_axis.to_dict() if self.x_axis else None,
            "y_axis": self.y_axis.to_dict() if self.y_axis else None,
            "y_axis_secondary": (
                self.y_axis_secondary.to_dict() if self.y_axis_secondary else None
            ),
            "color": self.color.to_dict() if self.color else None,
            "legend": self.legend.to_dict() if self.legend else None,
            "annotations": self.annotations.to_dict() if self.annotations else None,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": self.aspect_ratio,
            "margin": self.margin,
            "padding": self.padding,
            "use_3d": self.use_3d,
            "tilt_angle": self.tilt_angle,
            "rotation_angle": self.rotation_angle,
            "interactive": self.interactive,
            "tooltip": self.tooltip,
            "zoom": self.zoom,
            "data_sort_order": self.data_sort_order,
            "binning_intervals": self.binning_intervals,
            "options": self.options,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChartConfig":
        """Create ChartConfig from dictionary."""
        config = cls()

        # Simple fields
        for field_name in [
            "chart_type",
            "title",
            "subtitle",
            "x_field",
            "y_field",
            "color_field",
            "size_field",
            "label_field",
            "width",
            "height",
            "aspect_ratio",
            "margin",
            "padding",
            "use_3d",
            "tilt_angle",
            "rotation_angle",
            "interactive",
            "tooltip",
            "zoom",
            "options",
        ]:
            if field_name in data:
                setattr(config, field_name, data[field_name])

        # Data domain
        if "data_domain" in data and data["data_domain"]:
            config.data_domain = DataDomain(data["data_domain"])

        # Nested configs
        if "x_axis" in data and data["x_axis"]:
            config.x_axis = cls._dict_to_axis_config(data["x_axis"])

        if "y_axis" in data and data["y_axis"]:
            config.y_axis = cls._dict_to_axis_config(data["y_axis"])

        if "y_axis_secondary" in data and data["y_axis_secondary"]:
            config.y_axis_secondary = cls._dict_to_axis_config(data["y_axis_secondary"])

        return config

    @staticmethod
    def _dict_to_axis_config(data: Dict[str, Any]) -> AxisConfig:
        """Convert dictionary to AxisConfig."""
        config = AxisConfig()
        for key, value in data.items():
            if key == "scale_type" and value:
                config.scale_type = ScaleType(value)
            elif hasattr(config, key):
                setattr(config, key, value)
        return config


# Preset configurations for common chart types
CHART_PRESETS = {
    "simple_bar": ChartConfig(
        chart_type="bar",
        x_axis=AxisConfig(show_grid=False),
        y_axis=AxisConfig(min_value=0),
    ),
    "line_time_series": ChartConfig(
        chart_type="line",
        x_axis=AxisConfig(scale_type=ScaleType.TIME),
        aspect_ratio=2.0,
    ),
    "scatter_correlation": ChartConfig(
        chart_type="scatter",
        aspect_ratio=1.0,
        x_axis=AxisConfig(show_grid=True),
        y_axis=AxisConfig(show_grid=True),
    ),
    "pie_composition": ChartConfig(
        chart_type="pie",
        aspect_ratio=1.0,
        legend=LegendConfig(position="right"),
    ),
    "histogram_distribution": ChartConfig(
        chart_type="histogram",
        x_axis=AxisConfig(show_grid=False),
        y_axis=AxisConfig(min_value=0, title="Frequency"),
    ),
}


def get_preset(name: str) -> ChartConfig:
    """Get a chart preset configuration."""
    if name not in CHART_PRESETS:
        raise ValueError(f"Unknown preset: {name}")
    return CHART_PRESETS[name].copy()
