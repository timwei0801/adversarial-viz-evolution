"""
Generator Agent Implementation

The Generator Agent learns to create high-quality visualizations
through self-evolution, guided by feedback from the evolved Blue Agent (Critic).
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image

from src.data.chart_config import (
    AxisConfig,
    ChartConfig,
    ColorConfig,
    LegendConfig,
    ScaleType,
)

from ..base import AgentConfig, BaseAgent
from ..blue_agent import BlueAgent

if TYPE_CHECKING:
    from ..blue_agent import CritiqueResult


@dataclass
class GenerationResult:
    """Result of visualization generation."""

    config: ChartConfig
    rationale: str  # Design rationale
    iterations: int  # Number of refinement iterations
    final_critique: Optional["CritiqueResult"] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "rationale": self.rationale,
            "iterations": self.iterations,
            "final_critique": (
                self.final_critique.to_dict() if self.final_critique else None
            ),
        }


@dataclass
class DataProfile:
    """Profile of a dataset for visualization recommendation."""

    n_rows: int
    n_cols: int
    column_types: Dict[str, str]  # column name -> type
    numeric_stats: Dict[str, Dict[str, float]]  # column -> stats
    categorical_stats: Dict[str, Dict[str, Any]]  # column -> stats
    temporal_columns: List[str]
    primary_type: str  # "numerical", "categorical", "temporal", "mixed"
    analysis_goal: Optional[str] = None

    # Enhanced fields
    correlations: Dict[str, float] = field(default_factory=dict)
    skewness: Dict[str, float] = field(default_factory=dict)
    has_outliers: Dict[str, bool] = field(default_factory=dict)
    n_numeric: int = 0
    n_categorical: int = 0
    n_temporal: int = 0
    high_cardinality_cols: List[str] = field(default_factory=list)
    low_cardinality_cols: List[str] = field(default_factory=list)


@dataclass
class ParsedRequirement:
    """Parsed user requirement for visualization."""

    raw_text: str
    chart_type_hint: Optional[str]
    fields_mentioned: List[str]
    analysis_goal: str
    emphasis: Optional[str] = None
    audience: Optional[str] = None
    secondary_goals: List[str] = field(default_factory=list)
    show_aggregation: Optional[str] = None  # "sum", "mean", "count", etc.


@dataclass
class ChartTypeScore:
    """Score for a chart type recommendation."""

    chart_type: str
    score: float
    reasons: List[str]

    def __repr__(self) -> str:
        return f"{self.chart_type}: {self.score:.2f} ({', '.join(self.reasons)})"


@dataclass
class GeneratorConfig(AgentConfig):
    """Configuration specific to Generator Agent."""

    name: str = "generator"

    # Generation settings
    max_iterations: int = 3  # Max refinement iterations
    use_critic_feedback: bool = True

    # LLM settings
    llm_model: str = "claude-3-5-sonnet-20241022"

    # Knowledge base
    use_knowledge_base: bool = True


# --- Chart Type Recommendation Scoring ---

# Maps (analysis_goal, primary_type) -> list of (chart_type, base_score)
GOAL_TYPE_SCORES: Dict[Tuple[str, str], List[Tuple[str, float]]] = {
    ("trend", "temporal"): [("line", 0.95), ("area", 0.80), ("bar", 0.40)],
    ("trend", "numerical"): [("line", 0.85), ("area", 0.70), ("scatter", 0.50)],
    ("trend", "categorical"): [("line", 0.60), ("bar", 0.70)],
    ("comparison", "categorical"): [
        ("bar", 0.95),
        ("grouped_bar", 0.85),
        ("radar", 0.50),
    ],
    ("comparison", "numerical"): [("bar", 0.80), ("scatter", 0.60), ("box", 0.55)],
    ("comparison", "temporal"): [("line", 0.80), ("bar", 0.70)],
    ("distribution", "numerical"): [
        ("histogram", 0.95),
        ("box", 0.85),
        ("violin", 0.75),
    ],
    ("distribution", "categorical"): [("bar", 0.70), ("box", 0.65)],
    ("composition", "categorical"): [
        ("stacked_bar", 0.90),
        ("pie", 0.75),
        ("treemap", 0.65),
    ],
    ("composition", "numerical"): [("stacked_bar", 0.80), ("area", 0.70)],
    ("correlation", "numerical"): [
        ("scatter", 0.95),
        ("heatmap", 0.80),
        ("bubble", 0.70),
    ],
    ("exploration", "numerical"): [("scatter", 0.70), ("bar", 0.60), ("box", 0.55)],
    ("exploration", "categorical"): [("bar", 0.75), ("pie", 0.50)],
    ("exploration", "temporal"): [("line", 0.80), ("bar", 0.55)],
    ("exploration", "mixed"): [("bar", 0.60), ("scatter", 0.55)],
}

# Color scheme recommendations by data type and goal
COLOR_SCHEME_MAP: Dict[str, Dict[str, str]] = {
    "categorical": {
        "default": "Set2",
        "comparison": "Set1",
        "composition": "Paired",
    },
    "sequential": {
        "default": "Blues",
        "trend": "YlOrRd",
        "distribution": "Greens",
    },
    "diverging": {
        "default": "RdBu",
        "correlation": "RdYlGn",
    },
}

# Best practice constraints per chart type
CHART_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "bar": {"y_start_zero": True, "max_categories": 12, "aspect_ratio": 1.6},
    "grouped_bar": {"y_start_zero": True, "max_categories": 8, "aspect_ratio": 1.8},
    "stacked_bar": {"y_start_zero": True, "max_categories": 8, "aspect_ratio": 1.6},
    "line": {"aspect_ratio": 2.0, "show_grid": True},
    "area": {"y_start_zero": True, "aspect_ratio": 2.0},
    "scatter": {"aspect_ratio": 1.0, "show_grid": True},
    "bubble": {"aspect_ratio": 1.0, "show_grid": True},
    "pie": {"max_slices": 6, "aspect_ratio": 1.0, "no_3d": True},
    "histogram": {"y_start_zero": True, "aspect_ratio": 1.6},
    "box": {"aspect_ratio": 1.4},
    "violin": {"aspect_ratio": 1.4},
    "heatmap": {"aspect_ratio": 1.0},
    "treemap": {"aspect_ratio": 1.6},
    "radar": {"aspect_ratio": 1.0, "max_categories": 10},
}


class GeneratorAgent(BaseAgent):
    """
    Generator Agent: Creates high-quality visualizations.

    The Generator learns to:
    1. Select appropriate chart types for data
    2. Design correct visual encodings
    3. Avoid misleading designs
    4. Follow visualization best practices
    """

    def __init__(
        self,
        config: Optional[GeneratorConfig] = None,
        critic: Optional[BlueAgent] = None,
    ):
        if config is None:
            config = GeneratorConfig()

        super().__init__(config)

        self.config: GeneratorConfig = config
        self.critic = critic

        if config.use_knowledge_base:
            self.knowledge_base = VisualizationKnowledge()
        else:
            self.knowledge_base = None

        self.generation_history: List[Dict[str, Any]] = []

        logger.info("Generator Agent initialized")

    def set_critic(self, critic: BlueAgent) -> None:
        """Set the critic (evolved Blue Agent)."""
        self.critic = critic
        logger.info("Critic set for Generator")

    def forward(
        self,
        data: pd.DataFrame,
        requirement: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        return self.generate(data, requirement, context)

    def generate(
        self,
        data: pd.DataFrame,
        requirement: str,
        context: Optional[Dict[str, Any]] = None,
        max_iterations: Optional[int] = None,
    ) -> GenerationResult:
        """
        Generate a visualization for the given data and requirement.

        Args:
            data: The data to visualize
            requirement: Natural language description of what to visualize
            context: Additional context (industry, audience, etc.)
            max_iterations: Max refinement iterations (uses config default if None)

        Returns:
            GenerationResult with chart configuration
        """
        if max_iterations is None:
            max_iterations = self.config.max_iterations

        logger.debug(f"Generating visualization for: {requirement[:50]}...")

        # Step 1: Analyze data
        data_profile = self._analyze_data(data)

        # Step 2: Parse requirement
        parsed_requirement = self._parse_requirement(requirement, data, context)

        # Step 3: Generate initial design
        chart_config = self._generate_initial_design(data_profile, parsed_requirement)

        # Step 4: Refinement loop with Critic
        final_critique = None
        iteration = 0

        if self.critic and self.config.use_critic_feedback:
            for _i in range(max_iterations):
                chart_image = self._render_chart(chart_config, data)

                critique = self.critic.evaluate(
                    chart_image=chart_image, chart_config=chart_config, data=data
                )

                iteration += 1

                if critique.is_good:
                    final_critique = critique
                    break

                chart_config = self._refine_design(chart_config, critique)
                final_critique = critique

        # Step 5: Generate rationale
        rationale = self._generate_rationale(
            chart_config, data_profile, parsed_requirement
        )

        self._record_generation(
            data_profile, parsed_requirement, chart_config, final_critique
        )

        return GenerationResult(
            config=chart_config,
            rationale=rationale,
            iterations=iteration,
            final_critique=final_critique,
        )

    # ==================== Data Analysis ====================

    def _analyze_data(self, data: pd.DataFrame) -> DataProfile:
        """Analyze the dataset to understand its characteristics."""
        column_types: Dict[str, str] = {}
        numeric_stats: Dict[str, Dict[str, float]] = {}
        categorical_stats: Dict[str, Dict[str, Any]] = {}
        temporal_columns: List[str] = []
        correlations: Dict[str, float] = {}
        skewness: Dict[str, float] = {}
        has_outliers: Dict[str, bool] = {}
        high_cardinality_cols: List[str] = []
        low_cardinality_cols: List[str] = []

        numeric_cols: List[str] = []

        for col in data.columns:
            dtype = data[col].dtype

            if pd.api.types.is_numeric_dtype(dtype):
                column_types[col] = "numerical"
                numeric_cols.append(col)

                col_data = data[col].dropna()
                if len(col_data) == 0:
                    numeric_stats[col] = {
                        "min": 0.0,
                        "max": 0.0,
                        "mean": 0.0,
                        "std": 0.0,
                        "median": 0.0,
                    }
                    continue

                std_val = float(col_data.std()) if len(col_data) > 1 else 0.0
                numeric_stats[col] = {
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "mean": float(col_data.mean()),
                    "std": std_val,
                    "median": float(col_data.median()),
                }

                # Skewness
                if len(col_data) > 2:
                    skewness[col] = float(col_data.skew())

                # Outlier detection via IQR
                if len(col_data) > 4:
                    q1 = col_data.quantile(0.25)
                    q3 = col_data.quantile(0.75)
                    iqr = q3 - q1
                    outlier_mask = (col_data < q1 - 1.5 * iqr) | (
                        col_data > q3 + 1.5 * iqr
                    )
                    has_outliers[col] = bool(outlier_mask.any())
                else:
                    has_outliers[col] = False

            elif pd.api.types.is_datetime64_any_dtype(dtype):
                column_types[col] = "temporal"
                temporal_columns.append(col)

            else:
                column_types[col] = "categorical"
                n_unique = data[col].nunique()
                categorical_stats[col] = {
                    "n_unique": n_unique,
                    "top_values": data[col].value_counts().head(5).to_dict(),
                }
                if n_unique > 20:
                    high_cardinality_cols.append(col)
                elif n_unique <= 7:
                    low_cardinality_cols.append(col)

        # Pairwise correlations for numeric columns
        if len(numeric_cols) >= 2:
            corr_matrix = data[numeric_cols].corr()
            for i, c1 in enumerate(numeric_cols):
                for c2 in numeric_cols[i + 1 :]:
                    val = corr_matrix.loc[c1, c2]
                    if not np.isnan(val):
                        correlations[f"{c1}_vs_{c2}"] = float(val)

        # Determine primary type
        n_numeric = len(numeric_cols)
        n_categorical = len(categorical_stats)
        n_temporal = len(temporal_columns)

        if temporal_columns:
            primary_type = "temporal"
        elif n_numeric > n_categorical:
            primary_type = "numerical"
        elif n_categorical > 0:
            primary_type = "categorical"
        else:
            primary_type = "mixed"

        return DataProfile(
            n_rows=len(data),
            n_cols=len(data.columns),
            column_types=column_types,
            numeric_stats=numeric_stats,
            categorical_stats=categorical_stats,
            temporal_columns=temporal_columns,
            primary_type=primary_type,
            correlations=correlations,
            skewness=skewness,
            has_outliers=has_outliers,
            n_numeric=n_numeric,
            n_categorical=n_categorical,
            n_temporal=n_temporal,
            high_cardinality_cols=high_cardinality_cols,
            low_cardinality_cols=low_cardinality_cols,
        )

    # ==================== Requirement Parsing ====================

    def _parse_requirement(
        self,
        requirement: str,
        data: pd.DataFrame,
        context: Optional[Dict[str, Any]],
    ) -> ParsedRequirement:
        """Parse the natural language requirement."""
        requirement_lower = requirement.lower()

        # Detect chart type hints
        chart_type_hint = self._detect_chart_type_hint(requirement_lower)

        # Detect analysis goals (primary + secondary)
        analysis_goal, secondary_goals = self._detect_analysis_goals(requirement_lower)

        # Extract field mentions from the requirement
        fields_mentioned = self._extract_field_mentions(requirement, data)

        # Detect aggregation intent
        show_aggregation = self._detect_aggregation(requirement_lower)

        return ParsedRequirement(
            raw_text=requirement,
            chart_type_hint=chart_type_hint,
            fields_mentioned=fields_mentioned,
            analysis_goal=analysis_goal,
            emphasis=context.get("emphasis") if context else None,
            audience=context.get("audience") if context else None,
            secondary_goals=secondary_goals,
            show_aggregation=show_aggregation,
        )

    def _detect_chart_type_hint(self, text: str) -> Optional[str]:
        """Detect explicit chart type from text."""
        # Order matters: check more specific types before generic ones
        chart_keywords: List[Tuple[str, List[str]]] = [
            ("stacked_bar", ["stacked bar", "stacked column"]),
            ("grouped_bar", ["grouped bar", "clustered bar"]),
            ("scatter", ["scatter plot", "scatter chart", "scatterplot"]),
            ("bubble", ["bubble chart"]),
            ("violin", ["violin plot"]),
            ("radar", ["radar chart", "spider chart"]),
            ("treemap", ["treemap", "tree map"]),
            ("heatmap", ["heatmap", "heat map"]),
            ("histogram", ["histogram"]),
            ("box", ["box plot", "boxplot", "box-and-whisker"]),
            ("area", ["area chart", "area graph"]),
            ("pie", ["pie chart", "pie graph"]),
            ("line", ["line chart", "line graph", "line plot"]),
            ("bar", ["bar chart", "bar graph", "column chart"]),
        ]

        for chart_type, keywords in chart_keywords:
            if any(kw in text for kw in keywords):
                return chart_type
        return None

    def _detect_analysis_goals(self, text: str) -> Tuple[str, List[str]]:
        """Detect primary and secondary analysis goals."""
        goal_keywords: Dict[str, List[str]] = {
            "comparison": ["compare", "versus", "vs", "difference", "differ"],
            "trend": ["trend", "over time", "change", "growth", "decline", "evolve"],
            "distribution": [
                "distribution",
                "spread",
                "range",
                "frequency",
                "histogram",
            ],
            "composition": [
                "composition",
                "breakdown",
                "parts",
                "proportion",
                "share",
                "makeup",
            ],
            "correlation": [
                "correlation",
                "relationship",
                "between",
                "association",
                "relate",
            ],
        }

        found_goals: List[Tuple[str, int]] = []
        for goal, keywords in goal_keywords.items():
            for kw in keywords:
                idx = text.find(kw)
                if idx >= 0:
                    found_goals.append((goal, idx))
                    break

        if not found_goals:
            return "exploration", []

        found_goals.sort(key=lambda x: x[1])
        primary = found_goals[0][0]
        secondary = [g for g, _ in found_goals[1:]]
        return primary, secondary

    def _extract_field_mentions(
        self, requirement: str, data: pd.DataFrame
    ) -> List[str]:
        """Extract column name mentions from the requirement text."""
        mentioned: List[str] = []
        req_lower = requirement.lower()
        for col in data.columns:
            if col.lower() in req_lower:
                mentioned.append(col)
        return mentioned

    def _detect_aggregation(self, text: str) -> Optional[str]:
        """Detect aggregation intent."""
        agg_keywords: Dict[str, List[str]] = {
            "sum": ["total", "sum"],
            "mean": ["average", "mean", "avg"],
            "count": ["count", "number of", "how many"],
            "max": ["maximum", "highest", "largest", "top"],
            "min": ["minimum", "lowest", "smallest", "bottom"],
        }
        for agg, keywords in agg_keywords.items():
            if any(kw in text for kw in keywords):
                return agg
        return None

    # ==================== Chart Type Recommendation ====================

    def _recommend_chart_type(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> str:
        """Recommend chart type using multi-dimensional scoring."""
        scores = self._score_chart_types(data_profile, requirement)
        if not scores:
            return "bar"
        scores.sort(key=lambda s: s.score, reverse=True)
        logger.debug(f"Chart type scores: {scores[:3]}")
        return scores[0].chart_type

    def _score_chart_types(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> List[ChartTypeScore]:
        """Score all candidate chart types."""
        candidates: Dict[str, ChartTypeScore] = {}

        # 1) Base scores from goal + data type mapping
        key = (requirement.analysis_goal, data_profile.primary_type)
        if key in GOAL_TYPE_SCORES:
            for chart_type, base_score in GOAL_TYPE_SCORES[key]:
                candidates[chart_type] = ChartTypeScore(
                    chart_type=chart_type,
                    score=base_score,
                    reasons=[
                        f"goal={requirement.analysis_goal}, data={data_profile.primary_type}"
                    ],
                )

        # Fallback if no match
        if not candidates:
            candidates["bar"] = ChartTypeScore(
                chart_type="bar", score=0.5, reasons=["fallback"]
            )

        # 2) Data-driven adjustments
        self._apply_data_adjustments(candidates, data_profile)

        # 3) Constraint penalties
        self._apply_constraint_penalties(candidates, data_profile)

        return list(candidates.values())

    def _apply_data_adjustments(
        self,
        candidates: Dict[str, ChartTypeScore],
        data_profile: DataProfile,
    ) -> None:
        """Adjust scores based on data characteristics."""
        # Strong correlations boost scatter/heatmap
        strong_corr = any(abs(v) > 0.7 for v in data_profile.correlations.values())
        if strong_corr:
            for ct in ["scatter", "heatmap"]:
                if ct in candidates:
                    candidates[ct].score += 0.10
                    candidates[ct].reasons.append("strong_correlation")

        # Outliers boost box/violin
        has_any_outlier = any(data_profile.has_outliers.values())
        if has_any_outlier:
            for ct in ["box", "violin"]:
                if ct in candidates:
                    candidates[ct].score += 0.10
                    candidates[ct].reasons.append("has_outliers")

        # Highly skewed data boosts histogram
        high_skew = any(abs(v) > 1.0 for v in data_profile.skewness.values())
        if high_skew and "histogram" in candidates:
            candidates["histogram"].score += 0.05
            candidates["histogram"].reasons.append("skewed_data")

        # Multiple numeric columns boost scatter/heatmap
        if data_profile.n_numeric >= 3:
            if "heatmap" in candidates:
                candidates["heatmap"].score += 0.05
                candidates["heatmap"].reasons.append("many_numeric_cols")

    def _apply_constraint_penalties(
        self,
        candidates: Dict[str, ChartTypeScore],
        data_profile: DataProfile,
    ) -> None:
        """Penalize chart types that violate data constraints."""
        # Too many categories for pie
        max_cat = 0
        for stats in data_profile.categorical_stats.values():
            max_cat = max(max_cat, stats.get("n_unique", 0))

        if "pie" in candidates and max_cat > 6:
            candidates["pie"].score -= 0.30
            candidates["pie"].reasons.append(f"too_many_categories({max_cat})")

        if "radar" in candidates and max_cat > 10:
            candidates["radar"].score -= 0.30
            candidates["radar"].reasons.append(f"too_many_for_radar({max_cat})")

        # High cardinality penalizes grouped/stacked bar
        if data_profile.high_cardinality_cols:
            for ct in ["grouped_bar", "stacked_bar"]:
                if ct in candidates:
                    candidates[ct].score -= 0.20
                    candidates[ct].reasons.append("high_cardinality")

        # Not enough numeric for scatter/bubble
        if data_profile.n_numeric < 2:
            for ct in ["scatter", "bubble"]:
                if ct in candidates:
                    candidates[ct].score -= 0.30
                    candidates[ct].reasons.append("insufficient_numeric_cols")

    # ==================== Visual Encoding ====================

    def _select_x_field(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> Optional[str]:
        """Select the X-axis field based on data and requirement."""
        # If user mentioned specific fields, prefer them
        if requirement.fields_mentioned:
            for f in requirement.fields_mentioned:
                if data_profile.column_types.get(f) in ("categorical", "temporal"):
                    return f

        # Prefer temporal for trend analysis
        if data_profile.temporal_columns:
            return data_profile.temporal_columns[0]

        # For correlation, pick first numeric
        if requirement.analysis_goal == "correlation":
            for col, col_type in data_profile.column_types.items():
                if col_type == "numerical":
                    return col

        # Default: prefer categorical (especially low cardinality)
        if data_profile.low_cardinality_cols:
            return data_profile.low_cardinality_cols[0]

        for col, col_type in data_profile.column_types.items():
            if col_type == "categorical":
                return col

        return None

    def _select_y_field(
        self,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
        x_field: Optional[str] = None,
    ) -> Optional[str]:
        """Select the Y-axis field."""
        # If user mentioned specific fields, prefer a numeric one
        if requirement.fields_mentioned:
            for f in requirement.fields_mentioned:
                if data_profile.column_types.get(f) == "numerical" and f != x_field:
                    return f

        # For correlation, pick the second numeric
        for col, col_type in data_profile.column_types.items():
            if col_type == "numerical" and col != x_field:
                return col

        return None

    def _select_color_field(
        self,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
        chart_type: str,
        x_field: Optional[str],
        y_field: Optional[str],
    ) -> Optional[str]:
        """Select a color encoding field if appropriate."""
        # Chart types that commonly use color encoding
        color_charts = {
            "scatter",
            "bubble",
            "grouped_bar",
            "stacked_bar",
            "line",
            "area",
            "heatmap",
        }
        if chart_type not in color_charts:
            return None

        # Pick a low-cardinality categorical column not already used
        used = {x_field, y_field}
        for col in data_profile.low_cardinality_cols:
            if col not in used:
                return col

        for col, col_type in data_profile.column_types.items():
            if col_type == "categorical" and col not in used:
                stats = data_profile.categorical_stats.get(col, {})
                if stats.get("n_unique", 999) <= 10:
                    return col

        return None

    def _select_size_field(
        self,
        data_profile: DataProfile,
        chart_type: str,
        used_fields: set,
    ) -> Optional[str]:
        """Select a size encoding field for bubble charts."""
        if chart_type != "bubble":
            return None

        for col, col_type in data_profile.column_types.items():
            if col_type == "numerical" and col not in used_fields:
                return col
        return None

    def _select_color_config(
        self,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
        chart_type: str,
        color_field: Optional[str],
    ) -> ColorConfig:
        """Build color configuration."""
        if color_field and data_profile.column_types.get(color_field) == "categorical":
            scale_type = "categorical"
            scheme = COLOR_SCHEME_MAP.get("categorical", {}).get(
                requirement.analysis_goal,
                COLOR_SCHEME_MAP["categorical"]["default"],
            )
        elif chart_type in ("heatmap",):
            scale_type = "sequential"
            scheme = COLOR_SCHEME_MAP["sequential"]["default"]
        else:
            scale_type = "sequential"
            scheme = COLOR_SCHEME_MAP.get("sequential", {}).get(
                requirement.analysis_goal,
                COLOR_SCHEME_MAP["sequential"]["default"],
            )

        return ColorConfig(
            scheme=scheme,
            field=color_field,
            scale_type=scale_type,
        )

    def _build_axis_config(
        self,
        field_name: Optional[str],
        data_profile: DataProfile,
        chart_type: str,
        axis: str,  # "x" or "y"
    ) -> AxisConfig:
        """Build axis configuration with best-practice defaults."""
        constraints = CHART_CONSTRAINTS.get(chart_type, {})

        config = AxisConfig(field=field_name, title=field_name)

        if field_name is None:
            return config

        col_type = data_profile.column_types.get(field_name)

        if col_type == "temporal":
            config.scale_type = ScaleType.TIME
        elif col_type == "categorical":
            config.scale_type = ScaleType.CATEGORICAL
            config.show_grid = False
        else:
            config.scale_type = ScaleType.LINEAR

        # Y-axis start at zero for bar-like charts
        if axis == "y" and constraints.get("y_start_zero"):
            config.min_value = 0

        # Grid lines
        if "show_grid" in constraints:
            config.show_grid = constraints["show_grid"]

        return config

    # ==================== Initial Design Generation ====================

    def _generate_initial_design(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> ChartConfig:
        """Generate initial chart design."""
        # Determine chart type
        if requirement.chart_type_hint:
            chart_type = requirement.chart_type_hint
        else:
            chart_type = self._recommend_chart_type(data_profile, requirement)

        # Select fields
        x_field = self._select_x_field(data_profile, requirement)
        y_field = self._select_y_field(data_profile, requirement, x_field)
        color_field = self._select_color_field(
            data_profile, requirement, chart_type, x_field, y_field
        )
        size_field = self._select_size_field(
            data_profile, chart_type, {x_field, y_field, color_field}
        )

        # Build sub-configs
        x_axis = self._build_axis_config(x_field, data_profile, chart_type, "x")
        y_axis = self._build_axis_config(y_field, data_profile, chart_type, "y")
        color_config = self._select_color_config(
            data_profile, requirement, chart_type, color_field
        )

        # Layout
        constraints = CHART_CONSTRAINTS.get(chart_type, {})
        aspect_ratio = constraints.get("aspect_ratio", 1.6)
        width = 800
        height = int(width / aspect_ratio)

        # Legend
        show_legend = color_field is not None
        legend = LegendConfig(
            show=show_legend,
            position="right" if show_legend else "right",
            title=color_field,
        )

        # Title
        title = self._generate_title(requirement)

        # Chart-specific options
        options = self._build_chart_options(chart_type, data_profile, requirement)

        config = ChartConfig(
            chart_type=chart_type,
            title=title,
            x_field=x_field,
            y_field=y_field,
            color_field=color_field,
            size_field=size_field,
            x_axis=x_axis,
            y_axis=y_axis,
            color=color_config,
            legend=legend,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            use_3d=False,
            options=options,
        )

        return config

    def _build_chart_options(
        self,
        chart_type: str,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
    ) -> Dict[str, Any]:
        """Build chart-type-specific options."""
        options: Dict[str, Any] = {}

        if chart_type == "histogram":
            n_rows = data_profile.n_rows
            # Sturges' rule for bin count
            options["bins"] = max(5, min(30, int(1 + 3.322 * np.log10(max(n_rows, 1)))))

        elif chart_type == "pie":
            constraints = CHART_CONSTRAINTS.get("pie", {})
            options["max_slices"] = constraints.get("max_slices", 6)

        elif chart_type in ("stacked_bar", "grouped_bar"):
            options["orientation"] = "vertical"

        elif chart_type == "scatter":
            # Add trend line hint if correlation goal
            if requirement.analysis_goal == "correlation":
                options["show_trendline"] = True

        elif chart_type == "box":
            options["show_outliers"] = True

        return options

    def _generate_title(self, requirement: ParsedRequirement) -> str:
        """Generate a descriptive chart title."""
        goal_titles = {
            "comparison": "Comparison",
            "trend": "Trend Analysis",
            "distribution": "Distribution",
            "composition": "Composition",
            "correlation": "Correlation Analysis",
            "exploration": "Data Overview",
        }
        base = goal_titles.get(requirement.analysis_goal, "Visualization")

        # Include mentioned fields for specificity
        if requirement.fields_mentioned:
            field_str = " & ".join(requirement.fields_mentioned[:2])
            return f"{base}: {field_str}"
        return base

    # ==================== Rendering ====================

    def _render_chart(self, config: ChartConfig, data: pd.DataFrame) -> Image.Image:
        """Render chart to image (placeholder)."""
        return Image.new("RGB", (config.width, config.height), color="white")

    # ==================== Refinement ====================

    def _refine_design(
        self, current_config: ChartConfig, critique: "CritiqueResult"
    ) -> ChartConfig:
        """Refine design based on critique feedback."""
        refined = current_config.copy()

        for issue in critique.issues:
            issue_type = issue.issue_type.value

            if issue_type == "truncated_axis":
                refined.y_axis.min_value = 0

            elif issue_type == "aspect_ratio_distortion":
                constraints = CHART_CONSTRAINTS.get(refined.chart_type, {})
                refined.aspect_ratio = constraints.get("aspect_ratio", 1.6)
                refined.height = int(refined.width / refined.aspect_ratio)

            elif issue_type == "3d_distortion":
                refined.use_3d = False
                refined.tilt_angle = 0.0
                refined.rotation_angle = 0.0

            elif issue_type == "missing_labels":
                refined.x_axis.show_labels = True
                refined.y_axis.show_labels = True
                refined.x_axis.show_title = True
                refined.y_axis.show_title = True

            elif issue_type == "misleading_color":
                refined.color = ColorConfig(scheme="Set2", scale_type="categorical")

        return refined

    # ==================== Rationale Generation ====================

    def _generate_rationale(
        self,
        config: ChartConfig,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
    ) -> str:
        """Generate structured explanation of design decisions."""
        parts: List[str] = []

        # 1. Chart type rationale
        parts.append(self._rationale_chart_type(config, data_profile, requirement))

        # 2. Encoding rationale
        parts.append(self._rationale_encoding(config, data_profile))

        # 3. Best practices applied
        practices = self._rationale_best_practices(config)
        if practices:
            parts.append(practices)

        return "\n".join(parts)

    def _rationale_chart_type(
        self,
        config: ChartConfig,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
    ) -> str:
        """Explain chart type choice."""
        if requirement.chart_type_hint:
            return (
                f"[Chart Type] '{config.chart_type}' was explicitly requested. "
                f"Data type: {data_profile.primary_type}, "
                f"goal: {requirement.analysis_goal}."
            )
        return (
            f"[Chart Type] '{config.chart_type}' was selected for "
            f"{requirement.analysis_goal} analysis of "
            f"{data_profile.primary_type} data "
            f"({data_profile.n_rows} rows, {data_profile.n_cols} columns)."
        )

    def _rationale_encoding(
        self, config: ChartConfig, data_profile: DataProfile
    ) -> str:
        """Explain visual encoding choices."""
        lines = []
        if config.x_field:
            x_type = data_profile.column_types.get(config.x_field, "unknown")
            lines.append(f"  X-axis: '{config.x_field}' ({x_type})")
        if config.y_field:
            y_type = data_profile.column_types.get(config.y_field, "unknown")
            lines.append(f"  Y-axis: '{config.y_field}' ({y_type})")
        if config.color_field:
            lines.append(f"  Color: '{config.color_field}'")
        if config.size_field:
            lines.append(f"  Size: '{config.size_field}'")

        if lines:
            return "[Encoding]\n" + "\n".join(lines)
        return "[Encoding] No specific field encodings applied."

    def _rationale_best_practices(self, config: ChartConfig) -> str:
        """Explain best practices applied."""
        practices = []

        if config.y_axis and config.y_axis.min_value == 0:
            practices.append("Y-axis starts at zero to avoid misleading scale")

        if not config.use_3d:
            practices.append("2D rendering to avoid perspective distortion")

        constraints = CHART_CONSTRAINTS.get(config.chart_type, {})
        if "aspect_ratio" in constraints:
            practices.append(
                f"Aspect ratio {config.aspect_ratio:.1f} follows "
                f"{config.chart_type} best practices"
            )

        if practices:
            return "[Best Practices]\n" + "\n".join(f"  - {p}" for p in practices)
        return ""

    # ==================== Learning / State ====================

    def _record_generation(
        self,
        data_profile: DataProfile,
        requirement: ParsedRequirement,
        config: ChartConfig,
        critique: Optional["CritiqueResult"],
    ) -> None:
        """Record generation for later analysis."""
        self.generation_history.append(
            {
                "data_profile": data_profile,
                "requirement": requirement,
                "config": config,
                "critique": critique,
                "epoch": self.state.epoch,
                "step": self.state.step,
            }
        )

    def update(self, reward: float, feedback: Any) -> None:
        """Update agent based on reward."""
        self.state.record(
            {
                "reward": reward,
                "won": reward > 0.5,
            }
        )

        if reward < 0.5:
            logger.debug("Low reward, analyzing for improvement")
            self._analyze_for_improvement(feedback)

    def _analyze_for_improvement(self, feedback: Any) -> None:
        """Analyze feedback to improve future generations."""
        # TODO: Implement learning from feedback
        pass


class VisualizationKnowledge:
    """Knowledge base for visualization best practices."""

    def __init__(self) -> None:
        self._load_knowledge()

    def _load_knowledge(self) -> None:
        """Load visualization knowledge."""
        self.chart_recommendations = {
            ("temporal", "trend"): ["line", "area"],
            ("categorical", "comparison"): ["bar", "grouped_bar"],
            ("numerical", "distribution"): ["histogram", "box", "violin"],
            ("numerical", "correlation"): ["scatter", "heatmap"],
            ("categorical", "composition"): ["stacked_bar", "pie"],
        }

        self.color_schemes = {
            "sequential": ["Blues", "Greens", "Oranges"],
            "diverging": ["RdBu", "PiYG", "BrBG"],
            "categorical": ["Set1", "Set2", "Paired"],
        }

        self.best_practices = {
            "bar": {"y_axis_start": 0, "max_categories": 10},
            "pie": {"max_slices": 5, "avoid_3d": True},
            "line": {"aspect_ratio_range": (1.5, 2.5)},
        }

    def get_recommendations(
        self, data_profile: DataProfile, requirement: ParsedRequirement
    ) -> Dict[str, Any]:
        """Get recommendations for the given context."""
        recommendations: Dict[str, Any] = {}

        key = (data_profile.primary_type, requirement.analysis_goal)
        if key in self.chart_recommendations:
            recommendations["chart_types"] = self.chart_recommendations[key]

        if data_profile.primary_type == "categorical":
            recommendations["color_scheme"] = "Set1"
        else:
            recommendations["color_scheme"] = "Blues"

        recommendations["aspect_ratio"] = 1.6
        return recommendations
