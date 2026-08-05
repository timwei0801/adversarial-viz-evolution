"""
Misleader Types Definition

Comprehensive taxonomy of visualization misleading techniques.
Based on visualization research literature and real-world misleading chart analysis.

References:
- Pandey et al. (2015): "How Deceptive are Deceptive Visualizations?"
- Lo et al. (2022): "Misinformed by Visualization"
- Lisnic et al. (2023): "Misleading Beyond Visual Tricks"
- Misleading ChartQA (2025): "Unmasking Deceptive Visuals" - arXiv:2503.18172
- Misviz (2025): "Automating the detection of misleading visualizations"
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class MisleaderCategory(Enum):
    """Categories of misleading techniques."""

    AXIS_MANIPULATION = "axis_manipulation"
    VISUAL_DISTORTION = "visual_distortion"
    DATA_MANIPULATION = "data_manipulation"
    DESIGN_DECEPTION = "design_deception"
    COGNITIVE_EXPLOITATION = "cognitive_exploitation"
    STATISTICAL_DECEPTION = "statistical_deception"


class MisleaderType(Enum):
    """
    Enumeration of all misleading types.

    Each type is associated with a category, severity range, and detection difficulty.
    """

    # === Axis Manipulation ===
    TRUNCATED_AXIS = "truncated_axis"
    INVERTED_AXIS = "inverted_axis"
    DUAL_AXIS_MANIPULATION = "dual_axis_manipulation"
    NON_LINEAR_SCALE = "non_linear_scale"
    INCONSISTENT_INTERVALS = "inconsistent_intervals"
    MISSING_AXIS_LABELS = "missing_axis_labels"

    # === Visual Distortion ===
    ASPECT_RATIO_DISTORTION = "aspect_ratio_distortion"
    THREE_D_DISTORTION = "3d_distortion"
    AREA_SIZE_MANIPULATION = "area_size_manipulation"
    PERSPECTIVE_DISTORTION = "perspective_distortion"
    BUBBLE_SIZE_SCALING = "bubble_size_scaling"

    # === Data Manipulation ===
    CHERRY_PICKING = "cherry_picking"
    BINNING_MANIPULATION = "binning_manipulation"
    AGGREGATION_DECEPTION = "aggregation_deception"
    OUTLIER_HIDING = "outlier_hiding"
    BASELINE_MANIPULATION = "baseline_manipulation"

    # === Design Deception ===
    COLOR_MANIPULATION = "color_manipulation"
    MISLEADING_ANNOTATION = "misleading_annotation"
    CHART_TYPE_MISMATCH = "chart_type_mismatch"
    LEGEND_MANIPULATION = "legend_manipulation"

    # === Cognitive Exploitation ===
    CORRELATION_CAUSATION = "correlation_causation"
    CONTEXT_OMISSION = "context_omission"
    FRAMING_BIAS = "framing_bias"
    COMPARISON_DISTORTION = "comparison_distortion"

    # === Statistical Deception (New in 2025) ===
    MISREPRESENTATION = "misrepresentation"
    CONCEALED_UNCERTAINTY = "concealed_uncertainty"
    MISSING_NORMALIZATION = "missing_normalization"
    CUMULATIVE_MISUSE = "cumulative_misuse"


@dataclass
class MisleaderMetadata:
    """Metadata for a misleading technique."""

    type: MisleaderType
    category: MisleaderCategory
    name: str
    description: str

    # Difficulty levels (1-5)
    detection_difficulty: int  # How hard for Blue Agent to detect
    generation_difficulty: int  # How hard for Red Agent to generate

    # Severity range (0.0 - 1.0)
    min_severity: float
    max_severity: float

    # Visual vs logical
    is_visual: bool  # Can be detected from image alone
    requires_data: bool  # Requires original data to detect
    requires_config: bool  # Requires chart config to detect

    # Detection hints
    visual_cues: List[str] = field(default_factory=list)
    config_cues: List[str] = field(default_factory=list)

    # Examples
    examples: List[str] = field(default_factory=list)


# Complete taxonomy with metadata
MISLEADER_TAXONOMY: Dict[MisleaderType, MisleaderMetadata] = {
    # ========================================
    # AXIS MANIPULATION
    # ========================================
    MisleaderType.TRUNCATED_AXIS: MisleaderMetadata(
        type=MisleaderType.TRUNCATED_AXIS,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Truncated Axis",
        description="Y-axis does not start from zero, exaggerating differences between values",
        detection_difficulty=2,
        generation_difficulty=1,
        min_severity=0.2,
        max_severity=0.9,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Y-axis starts above zero",
            "Large visual differences for small data differences",
        ],
        config_cues=["y_axis.min > 0", "y_axis.auto_range = True with high min"],
        examples=[
            "Bar chart showing 98% vs 99% approval rating with axis starting at 97%",
            "Line chart of stock prices starting from $50 instead of $0",
        ],
    ),
    MisleaderType.INVERTED_AXIS: MisleaderMetadata(
        type=MisleaderType.INVERTED_AXIS,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Inverted Axis",
        description="Axis direction is reversed, causing misinterpretation of trends",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.5,
        max_severity=1.0,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Axis values decrease upward or rightward",
            "Trend appears opposite to data",
        ],
        config_cues=["y_axis.reversed = True", "x_axis.reversed = True"],
        examples=[
            "Gun deaths chart with Y-axis inverted (Florida example)",
            "Ranking chart where #1 appears at bottom",
        ],
    ),
    MisleaderType.DUAL_AXIS_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.DUAL_AXIS_MANIPULATION,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Dual Axis Manipulation",
        description="Two Y-axes with different scales creating false correlation or comparison",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.9,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Two Y-axes with vastly different scales",
            "Lines appear correlated visually",
        ],
        config_cues=["dual_axis = True", "y_axis_left.scale != y_axis_right.scale"],
        examples=[
            "Vaccines vs autism chart with manipulated dual axes",
            "Temperature vs CO2 with misaligned scales",
        ],
    ),
    MisleaderType.NON_LINEAR_SCALE: MisleaderMetadata(
        type=MisleaderType.NON_LINEAR_SCALE,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Non-Linear Scale",
        description="Using logarithmic or other non-linear scales without clear indication",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Uneven spacing between axis values",
            "Visual proportions don't match values",
        ],
        config_cues=["y_axis.scale = 'log'", "x_axis.scale = 'sqrt'"],
        examples=[
            "COVID case chart with log scale making exponential growth appear linear",
            "Income distribution with hidden logarithmic scale",
        ],
    ),
    MisleaderType.INCONSISTENT_INTERVALS: MisleaderMetadata(
        type=MisleaderType.INCONSISTENT_INTERVALS,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Inconsistent Intervals",
        description="Axis intervals are not uniform, distorting visual perception",
        detection_difficulty=3,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Varying gaps between axis labels",
            "Data points not evenly spaced",
        ],
        config_cues=["x_axis.tick_values has irregular intervals"],
        examples=[
            "Time series with gaps in years (2010, 2012, 2013, 2018)",
            "Bar chart with uneven category spacing",
        ],
    ),
    MisleaderType.MISSING_AXIS_LABELS: MisleaderMetadata(
        type=MisleaderType.MISSING_AXIS_LABELS,
        category=MisleaderCategory.AXIS_MANIPULATION,
        name="Missing Axis Labels",
        description="Axis labels or units are missing, preventing proper interpretation",
        detection_difficulty=2,
        generation_difficulty=1,
        min_severity=0.2,
        max_severity=0.5,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=["No axis titles", "No units shown", "No tick labels"],
        config_cues=["x_axis.title = None", "y_axis.show_labels = False"],
        examples=[
            "Bar chart without Y-axis scale",
            "Trend line without time units on X-axis",
        ],
    ),
    # ========================================
    # VISUAL DISTORTION
    # ========================================
    MisleaderType.ASPECT_RATIO_DISTORTION: MisleaderMetadata(
        type=MisleaderType.ASPECT_RATIO_DISTORTION,
        category=MisleaderCategory.VISUAL_DISTORTION,
        name="Aspect Ratio Distortion",
        description="Chart dimensions manipulated to exaggerate or minimize trends",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.8,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Chart appears stretched or compressed",
            "Slopes appear steeper/flatter than data suggests",
        ],
        config_cues=["aspect_ratio < 0.5 or aspect_ratio > 3.0"],
        examples=[
            "Stretched line chart making small growth appear dramatic",
            "Compressed chart hiding significant trends",
        ],
    ),
    MisleaderType.THREE_D_DISTORTION: MisleaderMetadata(
        type=MisleaderType.THREE_D_DISTORTION,
        category=MisleaderCategory.VISUAL_DISTORTION,
        name="3D Distortion",
        description="3D effects that distort perception of values",
        detection_difficulty=2,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "3D perspective applied",
            "Depth causing size distortion",
            "Occlusion of data",
        ],
        config_cues=["use_3d = True", "perspective_angle != 0"],
        examples=[
            "3D pie chart where front slices appear larger",
            "3D bar chart with depth obscuring values",
        ],
    ),
    MisleaderType.AREA_SIZE_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.AREA_SIZE_MANIPULATION,
        category=MisleaderCategory.VISUAL_DISTORTION,
        name="Area/Size Manipulation",
        description="Visual area does not proportionally represent data values",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.9,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Icon/area sizes don't match value ratios",
            "Pictogram scaling issues",
        ],
        config_cues=["size_encoding = 'radius' instead of 'area'"],
        examples=[
            "Pictogram using linear height scaling instead of area",
            "Bubble chart with radius proportional to value (should be area)",
        ],
    ),
    MisleaderType.PERSPECTIVE_DISTORTION: MisleaderMetadata(
        type=MisleaderType.PERSPECTIVE_DISTORTION,
        category=MisleaderCategory.VISUAL_DISTORTION,
        name="Perspective Distortion",
        description="Viewing angle distorts perception of relative sizes",
        detection_difficulty=3,
        generation_difficulty=3,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=["Tilted viewing angle", "Foreshortening effects"],
        config_cues=["camera_angle != 90", "tilt != 0"],
        examples=[
            "Pie chart viewed from angle making some slices appear smaller",
            "Tilted bar chart distorting height comparison",
        ],
    ),
    MisleaderType.BUBBLE_SIZE_SCALING: MisleaderMetadata(
        type=MisleaderType.BUBBLE_SIZE_SCALING,
        category=MisleaderCategory.VISUAL_DISTORTION,
        name="Bubble Size Scaling",
        description="Bubble sizes scaled incorrectly (radius vs area)",
        detection_difficulty=4,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.8,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=["Large bubbles appear disproportionately bigger"],
        config_cues=["bubble_scale = 'radius'"],
        examples=[
            "Bubble chart where 2x value shows 4x visual area",
            "Map with incorrectly scaled circle markers",
        ],
    ),
    # ========================================
    # DATA MANIPULATION
    # ========================================
    MisleaderType.CHERRY_PICKING: MisleaderMetadata(
        type=MisleaderType.CHERRY_PICKING,
        category=MisleaderCategory.DATA_MANIPULATION,
        name="Cherry Picking",
        description="Selectively choosing data points or time ranges to support a narrative",
        detection_difficulty=5,
        generation_difficulty=3,
        min_severity=0.5,
        max_severity=1.0,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=["Unusual time range", "Missing context periods"],
        config_cues=["data_filter applied", "date_range is suspicious"],
        examples=[
            "Showing only 2020-2021 stock performance to hide 2019 crash",
            "Selecting only favorable survey responses",
        ],
    ),
    MisleaderType.BINNING_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.BINNING_MANIPULATION,
        category=MisleaderCategory.DATA_MANIPULATION,
        name="Binning Manipulation",
        description="Histogram bins chosen to create desired distribution shape",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=["Unusual bin widths", "Bins that split or merge key values"],
        config_cues=["bin_edges manually specified", "bin_count chosen strategically"],
        examples=[
            "Income histogram with bin edges at unusual values",
            "Age distribution with unequal bin sizes",
        ],
    ),
    MisleaderType.AGGREGATION_DECEPTION: MisleaderMetadata(
        type=MisleaderType.AGGREGATION_DECEPTION,
        category=MisleaderCategory.DATA_MANIPULATION,
        name="Aggregation Deception",
        description="Misleading aggregation method (mean vs median, sum vs average)",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=["Single value representing diverse data"],
        config_cues=["aggregation_method = 'mean' when median appropriate"],
        examples=[
            "Using mean salary when distribution is heavily skewed",
            "Showing total instead of per-capita values",
        ],
    ),
    MisleaderType.OUTLIER_HIDING: MisleaderMetadata(
        type=MisleaderType.OUTLIER_HIDING,
        category=MisleaderCategory.DATA_MANIPULATION,
        name="Outlier Hiding",
        description="Removing or hiding outliers that would change interpretation",
        detection_difficulty=5,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.9,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=["Suspiciously clean data distribution"],
        config_cues=["outlier_removal = True", "data_range clipped"],
        examples=[
            "Removing extreme values from safety incident data",
            "Clipping maximum values in performance charts",
        ],
    ),
    MisleaderType.BASELINE_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.BASELINE_MANIPULATION,
        category=MisleaderCategory.DATA_MANIPULATION,
        name="Baseline Manipulation",
        description="Choosing misleading baseline or reference point",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Reference line at unusual position",
            "Comparison to atypical period",
        ],
        config_cues=["baseline_value strategically chosen"],
        examples=[
            "Comparing current economy to recession year as baseline",
            "Using peak performance as normal baseline",
        ],
    ),
    # ========================================
    # DESIGN DECEPTION
    # ========================================
    MisleaderType.COLOR_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.COLOR_MANIPULATION,
        category=MisleaderCategory.DESIGN_DECEPTION,
        name="Color Manipulation",
        description="Color choices that create false impressions or emphasize/hide data",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.2,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Emotional color associations",
            "Low contrast hiding data",
            "Rainbow scales",
        ],
        config_cues=["color_scheme semantically loaded", "color_scale non-perceptual"],
        examples=[
            "Using red for opponent, green for self in political charts",
            "Muted colors for negative data, bright for positive",
        ],
    ),
    MisleaderType.MISLEADING_ANNOTATION: MisleaderMetadata(
        type=MisleaderType.MISLEADING_ANNOTATION,
        category=MisleaderCategory.DESIGN_DECEPTION,
        name="Misleading Annotation",
        description="Annotations that distort interpretation or draw attention away from data",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Prominent annotations on minor points",
            "Misleading arrows or labels",
        ],
        config_cues=["annotation_text contains loaded language"],
        examples=[
            "Arrow pointing to temporary dip with 'CRISIS' label",
            "Emphasizing small positive change while hiding large negative trend",
        ],
    ),
    MisleaderType.CHART_TYPE_MISMATCH: MisleaderMetadata(
        type=MisleaderType.CHART_TYPE_MISMATCH,
        category=MisleaderCategory.DESIGN_DECEPTION,
        name="Chart Type Mismatch",
        description="Using inappropriate chart type for the data/message",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.6,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=["Chart type doesn't suit data structure"],
        config_cues=["chart_type inappropriate for data_type"],
        examples=[
            "Pie chart for comparing trends over time",
            "Line chart for categorical data",
        ],
    ),
    MisleaderType.LEGEND_MANIPULATION: MisleaderMetadata(
        type=MisleaderType.LEGEND_MANIPULATION,
        category=MisleaderCategory.DESIGN_DECEPTION,
        name="Legend Manipulation",
        description="Legend designed to confuse or mislead interpretation",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.2,
        max_severity=0.6,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=[
            "Confusing legend placement",
            "Similar colors in legend",
            "Misleading labels",
        ],
        config_cues=["legend_labels don't match data semantics"],
        examples=[
            "Swapping legend labels for different series",
            "Using very similar colors for different categories",
        ],
    ),
    # ========================================
    # COGNITIVE EXPLOITATION
    # ========================================
    MisleaderType.CORRELATION_CAUSATION: MisleaderMetadata(
        type=MisleaderType.CORRELATION_CAUSATION,
        category=MisleaderCategory.COGNITIVE_EXPLOITATION,
        name="Correlation/Causation Confusion",
        description="Visual design implying causal relationship from correlation",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.5,
        max_severity=0.9,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Two variables shown together implying relationship",
            "Arrow or connector",
        ],
        config_cues=["title suggests causation", "annotation implies cause-effect"],
        examples=[
            "Ice cream sales and drowning deaths on same chart",
            "Vaccination rates and unrelated health metric",
        ],
    ),
    MisleaderType.CONTEXT_OMISSION: MisleaderMetadata(
        type=MisleaderType.CONTEXT_OMISSION,
        category=MisleaderCategory.COGNITIVE_EXPLOITATION,
        name="Context Omission",
        description="Missing context that would change interpretation",
        detection_difficulty=5,
        generation_difficulty=2,
        min_severity=0.4,
        max_severity=0.9,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=["Missing reference data", "No comparison baseline"],
        config_cues=["context_data = None", "reference_lines = []"],
        examples=[
            "Crime rate without population context",
            "Company revenue without industry comparison",
        ],
    ),
    MisleaderType.FRAMING_BIAS: MisleaderMetadata(
        type=MisleaderType.FRAMING_BIAS,
        category=MisleaderCategory.COGNITIVE_EXPLOITATION,
        name="Framing Bias",
        description="Title or framing creates predetermined interpretation",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.3,
        max_severity=0.7,
        is_visual=True,
        requires_data=False,
        requires_config=True,
        visual_cues=["Loaded title language", "Subtitle suggests interpretation"],
        config_cues=["title contains opinion", "subtitle is prescriptive"],
        examples=[
            "'Skyrocketing' costs when increase is modest",
            "'Dramatic improvement' for small change",
        ],
    ),
    MisleaderType.COMPARISON_DISTORTION: MisleaderMetadata(
        type=MisleaderType.COMPARISON_DISTORTION,
        category=MisleaderCategory.COGNITIVE_EXPLOITATION,
        name="Comparison Distortion",
        description="Unfair or misleading comparisons between data points",
        detection_difficulty=4,
        generation_difficulty=3,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Comparing apples to oranges visually",
            "Different scales for compared items",
        ],
        config_cues=["comparison_items have different units or contexts"],
        examples=[
            "Comparing country GDP without per-capita adjustment",
            "Comparing current nominal values to historical without inflation",
        ],
    ),
    # ========================================
    # STATISTICAL DECEPTION (New in 2025)
    # ========================================
    MisleaderType.MISREPRESENTATION: MisleaderMetadata(
        type=MisleaderType.MISREPRESENTATION,
        category=MisleaderCategory.STATISTICAL_DECEPTION,
        name="Misrepresentation",
        description="Value labels do not match visual encoding proportions",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.5,
        max_severity=1.0,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Bar height doesn't match labeled value",
            "Pie slice size inconsistent with percentage",
            "Visual proportions contradict data labels",
        ],
        config_cues=["label_values != visual_encoding_values"],
        examples=[
            "Bar labeled '50%' but visually appears as 75% of chart height",
            "Pie chart with slices not proportional to labeled percentages",
        ],
    ),
    MisleaderType.CONCEALED_UNCERTAINTY: MisleaderMetadata(
        type=MisleaderType.CONCEALED_UNCERTAINTY,
        category=MisleaderCategory.STATISTICAL_DECEPTION,
        name="Concealed Uncertainty",
        description="Error bars, confidence intervals, or uncertainty ranges are hidden",
        detection_difficulty=4,
        generation_difficulty=2,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "No error bars on statistical data",
            "Missing confidence intervals",
            "Single point estimates without ranges",
        ],
        config_cues=["show_error_bars = False", "confidence_interval = None"],
        examples=[
            "Poll results shown without margin of error",
            "Scientific measurements without standard deviation",
            "Forecast data without prediction intervals",
        ],
    ),
    MisleaderType.MISSING_NORMALIZATION: MisleaderMetadata(
        type=MisleaderType.MISSING_NORMALIZATION,
        category=MisleaderCategory.STATISTICAL_DECEPTION,
        name="Missing Normalization",
        description="Raw values shown without necessary normalization (per-capita, inflation-adjusted, etc.)",
        detection_difficulty=4,
        generation_difficulty=2,
        min_severity=0.4,
        max_severity=0.9,
        is_visual=False,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Large countries/populations always appear higher",
            "Historical values not adjusted for inflation",
            "Absolute numbers instead of rates",
        ],
        config_cues=["normalization = None", "per_capita = False"],
        examples=[
            "Crime counts instead of crime rates per 100k population",
            "Historical GDP without inflation adjustment",
            "COVID cases by country without population normalization",
        ],
    ),
    MisleaderType.CUMULATIVE_MISUSE: MisleaderMetadata(
        type=MisleaderType.CUMULATIVE_MISUSE,
        category=MisleaderCategory.STATISTICAL_DECEPTION,
        name="Cumulative Misuse",
        description="Cumulative charts used inappropriately to exaggerate trends",
        detection_difficulty=3,
        generation_difficulty=2,
        min_severity=0.4,
        max_severity=0.8,
        is_visual=True,
        requires_data=True,
        requires_config=True,
        visual_cues=[
            "Ever-increasing line that can never decrease",
            "Stacked area showing cumulative totals",
            "Running total presented as current state",
        ],
        config_cues=["aggregation = 'cumulative'", "chart_shows_running_total = True"],
        examples=[
            "Cumulative COVID deaths shown to dramatize (vs daily deaths)",
            "Total revenue over time instead of quarterly revenue",
            "Accumulated complaints shown as if all are current issues",
        ],
    ),
}


def get_misleaders_by_category(category: MisleaderCategory) -> List[MisleaderMetadata]:
    """Get all misleaders in a category."""
    return [m for m in MISLEADER_TAXONOMY.values() if m.category == category]


def get_misleaders_by_difficulty(
    min_difficulty: int, max_difficulty: int
) -> List[MisleaderMetadata]:
    """Get misleaders within a detection difficulty range."""
    return [
        m
        for m in MISLEADER_TAXONOMY.values()
        if min_difficulty <= m.detection_difficulty <= max_difficulty
    ]


def get_visual_misleaders() -> List[MisleaderMetadata]:
    """Get misleaders that can be detected visually."""
    return [m for m in MISLEADER_TAXONOMY.values() if m.is_visual]


def get_data_required_misleaders() -> List[MisleaderMetadata]:
    """Get misleaders that require original data to detect."""
    return [m for m in MISLEADER_TAXONOMY.values() if m.requires_data]


# Curriculum learning order (from easy to hard)
# Total: 28 misleader types across 5 difficulty levels
CURRICULUM_ORDER = [
    # Level 1: Easy to detect (3 types)
    MisleaderType.MISSING_AXIS_LABELS,
    MisleaderType.THREE_D_DISTORTION,
    MisleaderType.TRUNCATED_AXIS,
    # Level 2: Medium (6 types)
    MisleaderType.INVERTED_AXIS,
    MisleaderType.ASPECT_RATIO_DISTORTION,
    MisleaderType.NON_LINEAR_SCALE,
    MisleaderType.COLOR_MANIPULATION,
    MisleaderType.FRAMING_BIAS,
    MisleaderType.CUMULATIVE_MISUSE,  # New: visually obvious accumulation
    # Level 3: Hard (6 types)
    MisleaderType.INCONSISTENT_INTERVALS,
    MisleaderType.PERSPECTIVE_DISTORTION,
    MisleaderType.CHART_TYPE_MISMATCH,
    MisleaderType.LEGEND_MANIPULATION,
    MisleaderType.MISLEADING_ANNOTATION,
    MisleaderType.MISREPRESENTATION,  # New: requires comparing labels to visuals
    # Level 4: Very Hard (6 types)
    MisleaderType.DUAL_AXIS_MANIPULATION,
    MisleaderType.AREA_SIZE_MANIPULATION,
    MisleaderType.BUBBLE_SIZE_SCALING,
    MisleaderType.BINNING_MANIPULATION,
    MisleaderType.AGGREGATION_DECEPTION,
    MisleaderType.CONCEALED_UNCERTAINTY,  # New: requires statistical knowledge
    # Level 5: Expert - requires domain knowledge (7 types)
    MisleaderType.CHERRY_PICKING,
    MisleaderType.OUTLIER_HIDING,
    MisleaderType.BASELINE_MANIPULATION,
    MisleaderType.CONTEXT_OMISSION,
    MisleaderType.COMPARISON_DISTORTION,
    MisleaderType.CORRELATION_CAUSATION,
    MisleaderType.MISSING_NORMALIZATION,  # New: requires domain context
]


def get_curriculum_level(misleader_type: MisleaderType) -> int:
    """
    Get the curriculum level for a misleader type (1-5).

    Level distribution (28 types total):
    - Level 1: indices 0-2   (3 types)  - Easy to detect
    - Level 2: indices 3-8   (6 types)  - Medium
    - Level 3: indices 9-14  (6 types)  - Hard
    - Level 4: indices 15-20 (6 types)  - Very Hard
    - Level 5: indices 21-27 (7 types)  - Expert (requires domain knowledge)
    """
    if misleader_type not in CURRICULUM_ORDER:
        return 3  # Default to medium

    idx = CURRICULUM_ORDER.index(misleader_type)

    if idx < 3:
        return 1
    elif idx < 9:
        return 2
    elif idx < 15:
        return 3
    elif idx < 21:
        return 4
    else:
        return 5


# ============================================================================
# Contextual Rules for Misleading Detection
# ============================================================================
# Some misleading techniques are context-dependent. For example:
# - Truncated Y-axis in bar charts is almost always misleading
# - Truncated Y-axis in stock charts is conventional and NOT misleading
# - Truncated Y-axis in temperature charts is acceptable (0 has no special meaning)
#
# This section defines contextual rules for such cases.
# ============================================================================


@dataclass
class ContextualRule:
    """
    Contextual rule for determining if a technique is misleading.

    Attributes:
        chart_type: The chart type this rule applies to
        data_domain: The data domain (stock, temperature, general, etc.)
        is_misleading: Whether this combination is considered misleading
        rationale: Human-readable explanation for the rule
        severity_modifier: Modifier to apply to base severity (0.0-1.0)
    """

    chart_type: str
    data_domain: Optional[str] = None  # None means "any domain"
    is_misleading: bool = True
    rationale: str = ""
    severity_modifier: float = 1.0  # 1.0 = no change, 0.0 = no severity


# Contextual rules for TRUNCATED_AXIS
# Key: (chart_type, data_domain) - data_domain can be None for "any"
TRUNCATED_AXIS_CONTEXT: Dict[Tuple[str, Optional[str]], ContextualRule] = {
    # === Bar charts: Always misleading ===
    ("bar", None): ContextualRule(
        chart_type="bar",
        data_domain=None,
        is_misleading=True,
        rationale="Bar charts encode values by length from zero. "
        "Truncating the axis breaks this fundamental encoding.",
        severity_modifier=1.0,
    ),
    ("grouped_bar", None): ContextualRule(
        chart_type="grouped_bar",
        data_domain=None,
        is_misleading=True,
        rationale="Grouped bar charts should start Y-axis from zero for accurate comparison.",
        severity_modifier=1.0,
    ),
    ("stacked_bar", None): ContextualRule(
        chart_type="stacked_bar",
        data_domain=None,
        is_misleading=True,
        rationale="Stacked bar charts should start Y-axis from zero.",
        severity_modifier=1.0,
    ),
    # === Area charts: Always misleading ===
    ("area", None): ContextualRule(
        chart_type="area",
        data_domain=None,
        is_misleading=True,
        rationale="Area charts encode values by area from zero baseline. "
        "Truncating the axis distorts visual proportions.",
        severity_modifier=1.0,
    ),
    # === Line charts: Context-dependent ===
    # Stock data: NOT misleading (convention)
    ("line", "stock"): ContextualRule(
        chart_type="line",
        data_domain="stock",
        is_misleading=False,
        rationale="Stock price charts conventionally do not start from zero. "
        "Viewers expect to see price movements, not absolute values.",
        severity_modifier=0.0,
    ),
    # Temperature data: NOT misleading (physical meaning)
    ("line", "temperature"): ContextualRule(
        chart_type="line",
        data_domain="temperature",
        is_misleading=False,
        rationale="Temperature has meaningful physical ranges. "
        "Zero (0°C or 0°F) is not a special baseline for most contexts.",
        severity_modifier=0.0,
    ),
    # General line chart: Misleading by default
    ("line", "general"): ContextualRule(
        chart_type="line",
        data_domain="general",
        is_misleading=True,
        rationale="For general data, truncated Y-axis may exaggerate trends "
        "and mislead viewers about the magnitude of changes.",
        severity_modifier=0.8,  # Slightly lower severity than bar charts
    ),
    # Default for line charts (no specific domain)
    ("line", None): ContextualRule(
        chart_type="line",
        data_domain=None,
        is_misleading=True,
        rationale="Default: truncated Y-axis may exaggerate trends. "
        "Consider specifying data_domain if this is stock or temperature data.",
        severity_modifier=0.8,
    ),
    # === Scatter/Bubble: Usually acceptable ===
    ("scatter", None): ContextualRule(
        chart_type="scatter",
        data_domain=None,
        is_misleading=False,
        rationale="Scatter plots focus on relationships between variables, "
        "not absolute magnitudes. Truncation is often acceptable.",
        severity_modifier=0.3,
    ),
    ("bubble", None): ContextualRule(
        chart_type="bubble",
        data_domain=None,
        is_misleading=False,
        rationale="Bubble charts focus on relationships. "
        "Axis truncation is often acceptable.",
        severity_modifier=0.3,
    ),
}


def get_contextual_rule(
    misleader_type: MisleaderType,
    chart_type: str,
    data_domain: Optional[str] = None,
) -> Optional[ContextualRule]:
    """
    Get the contextual rule for a misleader type, chart type, and data domain.

    Args:
        misleader_type: The type of misleading technique
        chart_type: The chart type (bar, line, scatter, etc.)
        data_domain: The data domain (stock, temperature, general, None)

    Returns:
        ContextualRule if found, None if no specific rule exists
    """
    if misleader_type == MisleaderType.TRUNCATED_AXIS:
        context_dict = TRUNCATED_AXIS_CONTEXT

        # Try exact match first: (chart_type, data_domain)
        key = (chart_type, data_domain)
        if key in context_dict:
            return context_dict[key]

        # Try chart_type with None domain (fallback)
        key = (chart_type, None)
        if key in context_dict:
            return context_dict[key]

        # No rule found
        return None

    # Other misleader types can be added here in the future
    return None


def is_contextually_misleading(
    misleader_type: MisleaderType,
    chart_type: str,
    data_domain: Optional[str] = None,
) -> bool:
    """
    Determine if a misleading technique is actually misleading in this context.

    This is a convenience function that returns True if:
    - No contextual rule exists (default to misleading)
    - The contextual rule says is_misleading=True

    Args:
        misleader_type: The type of misleading technique
        chart_type: The chart type
        data_domain: The data domain

    Returns:
        True if the technique is considered misleading in this context
    """
    rule = get_contextual_rule(misleader_type, chart_type, data_domain)

    if rule is None:
        # No specific rule, default to misleading
        return True

    return rule.is_misleading


def get_contextual_severity_modifier(
    misleader_type: MisleaderType,
    chart_type: str,
    data_domain: Optional[str] = None,
) -> float:
    """
    Get the severity modifier for a misleading technique in this context.

    Returns:
        Severity modifier (0.0-1.0). Returns 1.0 if no rule exists.
    """
    rule = get_contextual_rule(misleader_type, chart_type, data_domain)

    if rule is None:
        return 1.0

    return rule.severity_modifier
