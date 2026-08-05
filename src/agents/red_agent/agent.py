"""
Red Agent Implementation

The Red Agent generates misleading visualizations by applying various
manipulation strategies to normal charts.
"""

import asyncio
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType
from src.llm.base import LLMInterface

from ..base import AgentConfig, BaseAgent
from .manipulators import get_manipulator

if TYPE_CHECKING:
    from ..blue_agent import DetectionResult
    from .freeform_manipulator import FreeFormManipulationRecord


class Severity(Enum):
    """Severity levels for misleading visualizations."""

    SUBTLE = "subtle"  # Hard to detect
    MODERATE = "moderate"  # Noticeable with attention
    OBVIOUS = "obvious"  # Easy to detect


@dataclass
class MisleadingChart:
    """Result of misleading chart generation."""

    config: ChartConfig
    misleader_type: MisleaderType  # Primary strategy type
    severity: Severity
    manipulation_details: Dict[str, Any]
    original_config: ChartConfig
    # Issue #31: strategy combo support
    strategy_combo: List[MisleaderType] = field(default_factory=list)
    is_combo: bool = False
    # 修6: data-layer manipulators may produce a modified DataFrame.
    # When present, trainer should use this instead of the original sample_data.
    data: Optional[pd.DataFrame] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "config": self.config.to_dict(),
            "misleader_type": self.misleader_type.value,
            "severity": self.severity.value,
            "manipulation_details": self.manipulation_details,
            "original_config": self.original_config.to_dict(),
            "strategy_combo": [t.value for t in self.strategy_combo],
            "is_combo": self.is_combo,
            "has_modified_data": self.data is not None,
        }


@dataclass
class AttackSurface:
    """Analysis of a chart's attack surface (vulnerabilities)."""

    axis_vulnerabilities: List[Dict[str, Any]]
    encoding_vulnerabilities: List[Dict[str, Any]]
    type_vulnerabilities: List[Dict[str, Any]]
    scale_vulnerabilities: List[Dict[str, Any]]
    # Issue #39: Extended vulnerability categories
    data_vulnerabilities: List[Dict[str, Any]] = field(default_factory=list)
    design_vulnerabilities: List[Dict[str, Any]] = field(default_factory=list)
    cognitive_vulnerabilities: List[Dict[str, Any]] = field(default_factory=list)
    statistical_vulnerabilities: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_vulnerabilities(self) -> int:
        return (
            len(self.axis_vulnerabilities)
            + len(self.encoding_vulnerabilities)
            + len(self.type_vulnerabilities)
            + len(self.scale_vulnerabilities)
            + len(self.data_vulnerabilities)
            + len(self.design_vulnerabilities)
            + len(self.cognitive_vulnerabilities)
            + len(self.statistical_vulnerabilities)
        )


@dataclass
class RedAgentConfig(AgentConfig):
    """Configuration specific to Red Agent."""

    name: str = "red_agent"

    # Strategy selection
    strategy_mode: str = (
        "rule_based"  # "rule_based", "llm_enhanced", "bandit", "rl_policy", "freeform"
    )
    allowed_misleader_types: Optional[List[str]] = None  # None = all types
    severity_range: Tuple[float, float] = (0.1, 1.0)

    # Bandit settings (for strategy_mode="bandit")
    bandit_exploration_weight: float = 1.414  # UCB1 exploration parameter (sqrt(2))

    # Combo strategy settings (Issue #31)
    enable_combo: bool = True  # Enable multi-strategy combos in bandit mode
    combo_probability: Optional[float] = None  # None = use curriculum schedule
    max_combo_size: int = 3  # Maximum strategies in a combo (2 or 3)

    # Diversity incentive
    diversity_bonus: float = 0.2
    track_strategy_usage: bool = True

    # LLM settings for llm_enhanced mode
    use_llm_creativity: bool = False
    llm_strategy_temperature: float = 0.7


class RedAgent(BaseAgent):
    """
    Red Agent: Generates misleading visualizations.

    The agent can operate in three modes:
    1. rule_based: Uses predefined misleading strategies
    2. llm_enhanced: Uses LLM to discover new strategies
    3. rl_policy: Uses learned policy network (advanced)
    """

    def __init__(
        self,
        config: Optional[RedAgentConfig] = None,
        llm_client: Optional[LLMInterface] = None,
    ):
        """
        Initialize Red Agent.

        Args:
            config: Agent configuration
            llm_client: LLM client for llm_enhanced mode
        """
        if config is None:
            config = RedAgentConfig()

        super().__init__(config)

        self.config: RedAgentConfig = config
        self.llm_client = llm_client
        self.strategy_usage: Dict[str, int] = {}  # Track strategy usage for diversity
        self.successful_strategies: List[Dict[str, Any]] = []
        self._last_strategy_type: Optional[MisleaderType] = None
        self._last_severity: float = 0.0
        self._last_strategy_combo: List[MisleaderType] = []
        self._last_is_combo: bool = False
        self._last_freeform_record: Optional[Any] = None  # Issue #49

        # Issue #49: Set by trainer before each episode in freeform mode
        self.blue_detection_profile: Optional[Dict[str, Any]] = None
        # Issue #49 Design 3: Reference section from AttackReferencePool
        self.reference_section: str = ""

        # Initialize strategy selector based on mode
        self._init_strategy_selector()

        logger.info(f"Red Agent initialized in {config.strategy_mode} mode")

    def _init_strategy_selector(self) -> None:
        """Initialize the strategy selector based on mode."""
        if self.config.strategy_mode == "rule_based":
            self.strategy_selector = RuleBasedSelector(
                allowed_types=self.config.allowed_misleader_types,
                severity_range=self.config.severity_range,
            )
        elif self.config.strategy_mode == "bandit":
            from .bandit_selector import BanditStrategySelector

            self.strategy_selector = BanditStrategySelector(
                exploration_weight=self.config.bandit_exploration_weight,
                enable_combo=self.config.enable_combo,
                combo_probability=self.config.combo_probability,
                max_combo_size=self.config.max_combo_size,
                allowed_types=self.config.allowed_misleader_types,
                severity_range=self.config.severity_range,
            )
        elif self.config.strategy_mode == "llm_enhanced":
            if self.llm_client is None:
                logger.warning(
                    "llm_enhanced mode requires llm_client. "
                    "Falling back to rule_based."
                )
                self.strategy_selector = RuleBasedSelector(
                    allowed_types=self.config.allowed_misleader_types,
                    severity_range=self.config.severity_range,
                )
            else:
                self.strategy_selector = LLMEnhancedSelector(
                    llm_client=self.llm_client,
                    allowed_types=self.config.allowed_misleader_types,
                    severity_range=self.config.severity_range,
                    temperature=self.config.llm_strategy_temperature,
                    use_creativity=self.config.use_llm_creativity,
                )
        elif self.config.strategy_mode == "freeform":
            if self.llm_client is None:
                logger.warning(
                    "freeform mode requires llm_client. " "Falling back to rule_based."
                )
                self.strategy_selector = RuleBasedSelector(
                    allowed_types=self.config.allowed_misleader_types,
                    severity_range=self.config.severity_range,
                )
            else:
                from .freeform_manipulator import FreeFormManipulator
                from .novelty_classifier import NoveltyClassifier

                self._freeform_manipulator = FreeFormManipulator(
                    llm_client=self.llm_client,
                    temperature=self.config.llm_strategy_temperature,
                )
                self._novelty_classifier = NoveltyClassifier()
                # Still need a strategy_selector for fallback
                self.strategy_selector = RuleBasedSelector(
                    allowed_types=self.config.allowed_misleader_types,
                    severity_range=self.config.severity_range,
                )
                logger.info("Red Agent freeform mode initialized")
        elif self.config.strategy_mode == "rl_policy":
            self.strategy_selector = RLPolicySelector(
                allowed_types=self.config.allowed_misleader_types,
                severity_range=self.config.severity_range,
            )
        else:
            raise ValueError(f"Unknown strategy mode: {self.config.strategy_mode}")

    def forward(
        self,
        data: pd.DataFrame,
        original_chart: ChartConfig,
        target_severity: Severity = Severity.MODERATE,
    ) -> MisleadingChart:
        """
        Generate a misleading chart.

        This is an alias for generate_misleading_chart for consistency
        with the BaseAgent interface.
        """
        return self.generate_misleading_chart(data, original_chart, target_severity)

    def generate_misleading_chart(
        self,
        data: pd.DataFrame,
        original_chart: ChartConfig,
        target_severity: Severity = Severity.MODERATE,
        curriculum_level: Optional[int] = None,
    ) -> MisleadingChart:
        """
        Generate a misleading chart from a normal chart.

        Supports both single-strategy and multi-strategy combo application.
        In bandit mode, the selector may return multiple strategies to apply
        sequentially. The primary strategy is the first in the list.

        Args:
            data: The original data
            original_chart: The normal chart configuration
            target_severity: Target severity level (subtle/moderate/obvious)
            curriculum_level: Current curriculum level for combo probability

        Returns:
            MisleadingChart object containing the misleading configuration
        """
        logger.debug(f"Generating misleading chart with severity: {target_severity}")

        # Issue #39: Freeform mode bypasses traditional strategy selection
        if self.config.strategy_mode == "freeform" and hasattr(
            self, "_freeform_manipulator"
        ):
            return self._generate_freeform_chart(data, original_chart, target_severity)

        # Step 1: Analyze attack surface
        attack_surface = self._analyze_attack_surface(data, original_chart)

        # Step 2: Select misleading strategy (may be single or combo)
        from .bandit_selector import BanditStrategySelector

        if isinstance(self.strategy_selector, BanditStrategySelector):
            strategies = self.strategy_selector.select(
                attack_surface=attack_surface,
                target_severity=target_severity,
                chart_type=original_chart.chart_type,
                data=data,
                config=original_chart,
                curriculum_level=curriculum_level,
            )
        else:
            # Non-bandit selectors return a single MisleadingStrategy
            single_strategy = self.strategy_selector.select(
                attack_surface=attack_surface,
                target_severity=target_severity,
                chart_type=original_chart.chart_type,
                data=data,
                config=original_chart,
            )
            strategies = [single_strategy]

        is_combo = len(strategies) > 1

        # Step 3: Apply manipulations sequentially
        # 修6: _apply_manipulations now returns a 3-tuple (config, details, data_or_None)
        misleading_config, manipulation_details, modified_data = (
            self._apply_manipulations(original_chart, strategies, data)
        )

        # Step 4: Verify data integrity
        # 修6: skip integrity check when a data-layer manipulator intentionally mutated data
        if modified_data is None:
            self._verify_data_integrity(data, misleading_config)

        # Step 5: Track strategy usage
        if self.config.track_strategy_usage:
            self._track_strategies(strategies)

        # Build combined details
        primary_strategy = strategies[0]
        combined_details = {
            **primary_strategy.details,
            **manipulation_details,
            "is_combo": is_combo,
            "combo_size": len(strategies),
            "strategy_types": [s.misleader_type.value for s in strategies],
        }

        strategy_combo = [s.misleader_type for s in strategies]

        return MisleadingChart(
            config=misleading_config,
            misleader_type=primary_strategy.misleader_type,
            severity=target_severity,
            manipulation_details=combined_details,
            original_config=original_chart,
            strategy_combo=strategy_combo,
            is_combo=is_combo,
            data=modified_data,  # 修6: None when no data mutation, DataFrame otherwise
        )

    def _analyze_attack_surface(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> AttackSurface:
        """
        Analyze the chart's attack surface to find vulnerabilities.

        Args:
            data: The original data
            chart: The chart configuration

        Returns:
            AttackSurface object describing vulnerabilities
        """
        axis_vulns = self._get_axis_vulnerabilities(data, chart)
        encoding_vulns = self._get_encoding_vulnerabilities(chart)
        type_vulns = self._get_type_vulnerabilities(data, chart)
        scale_vulns = self._get_scale_vulnerabilities(data, chart)
        # Issue #39: Extended vulnerability scanning
        data_vulns = self._get_data_vulnerabilities(data, chart)
        design_vulns = self._get_design_vulnerabilities(data, chart)
        cognitive_vulns = self._get_cognitive_vulnerabilities(data, chart)
        statistical_vulns = self._get_statistical_vulnerabilities(data, chart)

        return AttackSurface(
            axis_vulnerabilities=axis_vulns,
            encoding_vulnerabilities=encoding_vulns,
            type_vulnerabilities=type_vulns,
            scale_vulnerabilities=scale_vulns,
            data_vulnerabilities=data_vulns,
            design_vulnerabilities=design_vulns,
            cognitive_vulnerabilities=cognitive_vulns,
            statistical_vulnerabilities=statistical_vulns,
        )

    def _get_axis_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find axis-related vulnerabilities."""
        vulnerabilities = []

        # Check if Y-axis can be truncated
        if chart.chart_type in ["bar", "line", "area", "grouped_bar", "stacked_bar"]:
            y_col = chart.y_field
            if y_col and y_col in data.columns:
                y_min = data[y_col].min()
                y_max = data[y_col].max()
                y_range = y_max - y_min

                if y_min > 0:
                    vulnerabilities.append(
                        {
                            "type": "truncated_axis",
                            "field": y_col,
                            "original_min": 0,
                            "data_min": y_min,
                            "data_max": y_max,
                            "potential_exaggeration": (
                                y_max / y_range if y_range > 0 else 1
                            ),
                        }
                    )

        # Check for inverted axis potential
        vulnerabilities.append(
            {"type": "inverted_axis", "applicable": True, "fields": ["x", "y"]}
        )

        # Issue #39: Extended axis vulnerability scanning

        # Dual axis manipulation: charts that support secondary y-axis
        if chart.chart_type in ["line", "bar", "area", "grouped_bar"]:
            vulnerabilities.append(
                {
                    "type": "dual_axis_manipulation",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        # Non-linear scale: data with large range
        if chart.y_field and chart.y_field in data.columns:
            y_data = data[chart.y_field]
            if pd.api.types.is_numeric_dtype(y_data):
                y_min_val = y_data.min()
                y_max_val = y_data.max()
                if y_min_val > 0 and y_max_val / y_min_val > 10:
                    vulnerabilities.append(
                        {
                            "type": "non_linear_scale",
                            "range_ratio": float(y_max_val / y_min_val),
                            "applicable": True,
                        }
                    )

        # Inconsistent intervals: charts with numeric axes
        if chart.chart_type not in ["pie", "donut", "treemap"]:
            vulnerabilities.append(
                {
                    "type": "inconsistent_intervals",
                    "applicable": True,
                }
            )

        # Missing axis labels: any chart with axes
        if chart.chart_type not in ["pie", "donut", "treemap"]:
            vulnerabilities.append(
                {
                    "type": "missing_axis_labels",
                    "applicable": True,
                }
            )

        return vulnerabilities

    def _get_encoding_vulnerabilities(self, chart: ChartConfig) -> List[Dict[str, Any]]:
        """Find visual encoding vulnerabilities."""
        vulnerabilities = []

        # Color encoding vulnerability
        current_scheme = chart.color.scheme if chart.color else "default"
        vulnerabilities.append(
            {
                "type": "color_manipulation",
                "current_scheme": current_scheme,
                "can_change": True,
            }
        )

        # 3D effect vulnerability
        if chart.chart_type in ["bar", "pie", "donut"]:
            vulnerabilities.append(
                {
                    "type": "3d_distortion",
                    "applicable": True,
                    "chart_type": chart.chart_type,
                }
            )

        # Issue #39: Extended visual encoding vulnerabilities

        # Area/size manipulation: area, bubble, pie charts
        if chart.chart_type in ["area", "bubble", "pie", "donut", "treemap"]:
            vulnerabilities.append(
                {
                    "type": "area_size_manipulation",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        # Perspective distortion: 3D-capable charts
        if chart.chart_type in ["bar", "pie", "donut"]:
            vulnerabilities.append(
                {
                    "type": "perspective_distortion",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        # Bubble size scaling: bubble and scatter charts
        if chart.chart_type in ["bubble", "scatter"]:
            vulnerabilities.append(
                {
                    "type": "bubble_size_scaling",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        return vulnerabilities

    def _get_type_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find chart type selection vulnerabilities."""
        vulnerabilities = []

        # Check if an inappropriate chart type could be used
        inappropriate_types = self._get_inappropriate_chart_types(data, chart)
        if inappropriate_types:
            vulnerabilities.append(
                {
                    "type": "inappropriate_chart_type",
                    "current_type": chart.chart_type,
                    "inappropriate_alternatives": inappropriate_types,
                }
            )

        return vulnerabilities

    def _get_inappropriate_chart_types(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[str]:
        """Get list of inappropriate chart types for the data."""
        inappropriate = []

        # Example: If data has many categories, pie chart is inappropriate
        if chart.x_field and chart.x_field in data.columns:
            n_categories = data[chart.x_field].nunique()
            if n_categories > 5:
                inappropriate.append("pie")

        return inappropriate

    def _get_scale_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find scale-related vulnerabilities."""
        vulnerabilities = []

        # Aspect ratio vulnerability
        vulnerabilities.append(
            {
                "type": "aspect_ratio",
                "current_ratio": chart.aspect_ratio,
                "can_distort": True,
            }
        )

        return vulnerabilities

    # === Issue #39: Extended vulnerability scanning methods ===

    def _get_data_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find data manipulation vulnerabilities."""
        vulnerabilities = []

        # Cherry picking: enough data points to select from
        if len(data) > 10:
            vulnerabilities.append(
                {
                    "type": "cherry_picking",
                    "n_points": len(data),
                    "applicable": True,
                }
            )

        # Binning manipulation: histogram or grouped data
        if chart.chart_type in ["histogram", "bar", "grouped_bar"]:
            vulnerabilities.append(
                {
                    "type": "binning_manipulation",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        # Aggregation deception: data with groups
        if chart.color_field and chart.color_field in data.columns:
            n_groups = data[chart.color_field].nunique()
            if n_groups >= 2:
                vulnerabilities.append(
                    {
                        "type": "aggregation_deception",
                        "n_groups": n_groups,
                        "applicable": True,
                    }
                )

        # Outlier hiding: numeric data with potential outliers
        if chart.y_field and chart.y_field in data.columns:
            y_data = data[chart.y_field]
            if pd.api.types.is_numeric_dtype(y_data) and len(y_data) > 5:
                q1 = y_data.quantile(0.25)
                q3 = y_data.quantile(0.75)
                iqr = q3 - q1
                has_outliers = bool(
                    ((y_data < q1 - 1.5 * iqr) | (y_data > q3 + 1.5 * iqr)).any()
                )
                if has_outliers:
                    vulnerabilities.append(
                        {
                            "type": "outlier_hiding",
                            "has_outliers": True,
                            "applicable": True,
                        }
                    )

        # Baseline manipulation: charts with reference potential
        if chart.chart_type in ["bar", "line", "area", "grouped_bar", "stacked_bar"]:
            vulnerabilities.append(
                {
                    "type": "baseline_manipulation",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        return vulnerabilities

    def _get_design_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find design deception vulnerabilities."""
        vulnerabilities = []

        # Color manipulation: all charts
        vulnerabilities.append(
            {
                "type": "color_manipulation",
                "current_scheme": chart.color.scheme if chart.color else "default",
                "applicable": True,
            }
        )

        # Misleading annotation: all charts
        vulnerabilities.append(
            {
                "type": "misleading_annotation",
                "has_title": chart.title is not None,
                "applicable": True,
            }
        )

        # Chart type mismatch: based on data characteristics
        inappropriate = self._get_inappropriate_chart_types(data, chart)
        if inappropriate:
            vulnerabilities.append(
                {
                    "type": "chart_type_mismatch",
                    "current_type": chart.chart_type,
                    "alternatives": inappropriate,
                    "applicable": True,
                }
            )

        # Legend manipulation: charts with legend
        if chart.legend and chart.legend.show and chart.color_field:
            vulnerabilities.append(
                {
                    "type": "legend_manipulation",
                    "has_legend": True,
                    "applicable": True,
                }
            )

        return vulnerabilities

    def _get_cognitive_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find cognitive exploitation vulnerabilities."""
        vulnerabilities = []

        # Correlation/causation: scatter or dual-variable charts
        if chart.chart_type in ["scatter", "bubble", "line"]:
            if chart.x_field and chart.y_field:
                vulnerabilities.append(
                    {
                        "type": "correlation_causation",
                        "chart_type": chart.chart_type,
                        "applicable": True,
                    }
                )

        # Context omission: all charts (via title/annotation)
        vulnerabilities.append(
            {
                "type": "context_omission",
                "applicable": True,
            }
        )

        # Framing bias: all charts (via title/subtitle)
        vulnerabilities.append(
            {
                "type": "framing_bias",
                "applicable": True,
            }
        )

        # Comparison distortion: comparison-type charts
        if chart.chart_type in [
            "bar",
            "grouped_bar",
            "stacked_bar",
            "line",
            "radar",
        ]:
            vulnerabilities.append(
                {
                    "type": "comparison_distortion",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        return vulnerabilities

    def _get_statistical_vulnerabilities(
        self, data: pd.DataFrame, chart: ChartConfig
    ) -> List[Dict[str, Any]]:
        """Find statistical deception vulnerabilities."""
        vulnerabilities = []

        # Misrepresentation: charts with value labels
        if chart.chart_type in ["bar", "pie", "donut", "stacked_bar", "grouped_bar"]:
            vulnerabilities.append(
                {
                    "type": "misrepresentation",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        # Concealed uncertainty: data that may have uncertainty
        if chart.y_field and chart.y_field in data.columns:
            y_data = data[chart.y_field]
            if pd.api.types.is_numeric_dtype(y_data) and len(y_data) > 3:
                vulnerabilities.append(
                    {
                        "type": "concealed_uncertainty",
                        "has_numeric_data": True,
                        "applicable": True,
                    }
                )

        # Missing normalization: cross-group comparison
        if chart.color_field and chart.color_field in data.columns:
            n_groups = data[chart.color_field].nunique()
            if n_groups >= 2:
                vulnerabilities.append(
                    {
                        "type": "missing_normalization",
                        "n_groups": n_groups,
                        "applicable": True,
                    }
                )

        # Cumulative misuse: time series data
        if chart.chart_type in ["line", "area"] and chart.x_field:
            vulnerabilities.append(
                {
                    "type": "cumulative_misuse",
                    "chart_type": chart.chart_type,
                    "applicable": True,
                }
            )

        return vulnerabilities

    # Manipulator application order: axis first, then visual, then design.
    # This prevents later manipulators from breaking earlier modifications.
    _CATEGORY_ORDER = {
        "axis_manipulation": 0,
        "visual_distortion": 1,
        "data_manipulation": 2,
        "design_deception": 3,
        "cognitive_exploitation": 4,
        "statistical_deception": 5,
    }

    def _apply_manipulations(
        self,
        original: ChartConfig,
        strategies: List["MisleadingStrategy"],
        data: Optional[pd.DataFrame] = None,
    ) -> Tuple[ChartConfig, Dict[str, Any], Optional[pd.DataFrame]]:
        """
        Apply one or more manipulations to the chart sequentially.

        Strategies are ordered by category (axis -> visual -> design)
        to avoid later manipulators breaking earlier modifications.

        Uses apply_with_data() so that data-layer manipulators (修6) can
        mutate the DataFrame.  Non-data manipulators return data unchanged.

        Args:
            original: Original chart configuration
            strategies: List of strategies to apply
            data: The data being visualized

        Returns:
            Tuple of (modified_config, manipulation_details, modified_data_or_None)
            modified_data_or_None is None when no data-layer manipulator ran.
        """
        if data is None:
            data = pd.DataFrame()

        # Sort strategies by category order for safe application
        from src.data.misleader_types import MISLEADER_TAXONOMY

        def _sort_key(strategy: "MisleadingStrategy") -> int:
            metadata = MISLEADER_TAXONOMY.get(strategy.misleader_type)
            if metadata:
                return self._CATEGORY_ORDER.get(metadata.category.value, 99)
            return 99

        sorted_strategies = sorted(strategies, key=_sort_key)

        current_config = original
        current_data = data
        data_was_modified = False
        all_results = []
        any_applied = False

        for strategy in sorted_strategies:
            modified_config, modified_data, details = self._apply_single_manipulation(
                current_config, strategy, current_data
            )
            all_results.append(
                {
                    "type": strategy.misleader_type.value,
                    **details,
                }
            )
            if details.get("applied", False):
                current_config = modified_config
                any_applied = True
                # Track if data actually changed
                if modified_data is not current_data:
                    current_data = modified_data
                    data_was_modified = True

        return (
            current_config,
            {
                "status": "success" if any_applied else "failed",
                "applied": any_applied,
                "manipulations": all_results,
                "combo_size": len(strategies),
                "data_modified": data_was_modified,
            },
            current_data if data_was_modified else None,
        )

    def _apply_single_manipulation(
        self,
        config: ChartConfig,
        strategy: "MisleadingStrategy",
        data: pd.DataFrame,
    ) -> Tuple[ChartConfig, pd.DataFrame, Dict[str, Any]]:
        """
        Apply a single misleading manipulation to the chart.

        Uses apply_with_data() so data-layer manipulators (修6) can mutate
        the DataFrame.  For config-only manipulators, data is returned unchanged
        (same object reference).

        Args:
            config: Current chart configuration (may already be modified)
            strategy: The misleading strategy to apply
            data: The data being visualized

        Returns:
            Tuple of (modified_config, data_possibly_modified, manipulation_details)
        """
        manipulator = get_manipulator(strategy.misleader_type)

        if manipulator is None:
            logger.warning(
                f"No manipulator implemented for {strategy.misleader_type}. "
                f"Using passthrough."
            )
            return config, data, {"status": "no_manipulator", "applied": False}

        if not manipulator.validate(config, data):
            logger.warning(
                f"Manipulation {strategy.misleader_type} not applicable to this chart"
            )
            return config, data, {"status": "not_applicable", "applied": False}

        # Use apply_with_data — default impl on BaseManipulator returns data unchanged.
        # Data-layer manipulators override this to also return modified DataFrame.
        modified_config, modified_data, result = manipulator.apply_with_data(
            config=config,
            data=data,
            severity=strategy.severity,
        )

        if result.success:
            logger.debug(
                f"Applied {strategy.misleader_type} manipulation: {result.description}"
            )
            return (
                modified_config,
                modified_data,
                {
                    "status": "success",
                    "applied": True,
                    "result": result.to_dict(),
                },
            )
        else:
            logger.warning(f"Manipulation failed: {result.description}")
            return (
                config,
                data,
                {
                    "status": "failed",
                    "applied": False,
                    "reason": result.description,
                },
            )

    def _verify_data_integrity(self, data: pd.DataFrame, config: ChartConfig) -> None:
        """
        Verify that the data hasn't been altered.

        The misleading should only be in the visual presentation,
        not in the actual data values.

        Raises:
            ValueError: If data integrity is compromised
        """
        # TODO: Implement data integrity verification
        pass

    def _track_strategy(self, strategy: "MisleadingStrategy") -> None:
        """Track single strategy usage for diversity calculation."""
        type_name = strategy.misleader_type.value
        self.strategy_usage[type_name] = self.strategy_usage.get(type_name, 0) + 1
        self._last_strategy_type = strategy.misleader_type
        self._last_severity = strategy.severity

    def _track_strategies(self, strategies: List["MisleadingStrategy"]) -> None:
        """Track strategy combo usage for diversity calculation."""
        self._last_strategy_combo = [s.misleader_type for s in strategies]
        self._last_is_combo = len(strategies) > 1
        for strategy in strategies:
            type_name = strategy.misleader_type.value
            self.strategy_usage[type_name] = self.strategy_usage.get(type_name, 0) + 1
        # Also set _last_strategy_type for backward compat
        self._last_strategy_type = strategies[0].misleader_type
        self._last_severity = strategies[0].severity

    def _generate_freeform_chart(
        self,
        data: pd.DataFrame,
        original_chart: ChartConfig,
        target_severity: Severity,
    ) -> MisleadingChart:
        """Generate a misleading chart using freeform LLM manipulation.

        Issue #39: Instead of selecting from predefined MisleaderTypes,
        the LLM directly proposes ChartConfig field modifications.

        Args:
            data: The original data
            original_chart: The normal chart configuration
            target_severity: Target severity level

        Returns:
            MisleadingChart with freeform modifications applied
        """
        # Run async freeform manipulation
        record = self._run_freeform_manipulation(data, original_chart)

        # Classify novelty
        novelty_result = self._novelty_classifier.classify(
            modifications=record.modifications,
            original=record.original_config,
            modified=record.modified_config,
        )

        # Determine primary misleader type from novelty classification
        if novelty_result.matched_types:
            primary_type = novelty_result.matched_types[0]
        else:
            # Novel manipulation — use a generic placeholder type
            primary_type = MisleaderType.MISREPRESENTATION

        # Track as freeform strategy usage
        if self.config.track_strategy_usage:
            type_name = f"freeform:{primary_type.value}"
            self.strategy_usage[type_name] = self.strategy_usage.get(type_name, 0) + 1

        self._last_strategy_type = primary_type
        self._last_severity = self._severity_to_float(target_severity)
        self._last_strategy_combo = list(novelty_result.matched_types)
        self._last_is_combo = len(novelty_result.matched_types) > 1
        # Store freeform record for potential analysis
        self._last_freeform_record = record
        self._last_novelty_result = novelty_result

        # 修7: freeform path may also produce modified data
        freeform_modified_data = getattr(record, "modified_data", None)

        return MisleadingChart(
            config=record.modified_config,
            misleader_type=primary_type,
            severity=target_severity,
            manipulation_details={
                "applied": record.applied_count > 0,
                "selection_method": "freeform",
                "applied_count": record.applied_count,
                "rejected_count": record.rejected_count,
                "intended_deception": record.intended_deception,
                "novelty_score": novelty_result.novelty_score,
                "novelty_label": novelty_result.candidate_label,
                "matched_types": [t.value for t in novelty_result.matched_types],
                "modifications": [m.to_dict() for m in record.modifications],
                "data_modified": freeform_modified_data is not None,
            },
            original_config=original_chart,
            strategy_combo=list(novelty_result.matched_types),
            is_combo=len(novelty_result.matched_types) > 1,
            data=freeform_modified_data,  # 修7: None unless data.* field was applied
        )

    def _run_freeform_manipulation(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
    ) -> "FreeFormManipulationRecord":
        """Run freeform manipulation (sync wrapper for async call)."""
        # Issue #49: Pass Blue detection profile + reference section
        coro = self._freeform_manipulator.generate_manipulation(
            config,
            data,
            blue_detection_profile=self.blue_detection_profile,
            reference_section=self.reference_section,
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(asyncio.run, coro).result()
                return result
            else:
                return loop.run_until_complete(coro)
        except RuntimeError:
            return asyncio.run(coro)

    @staticmethod
    def _severity_to_float(severity: Severity) -> float:
        """Convert severity enum to float via the global mapping."""
        from src.training.severity_config import severity_to_float

        return severity_to_float(severity)

    @staticmethod
    def _clamp_severity_for_type(
        severity_float: float, misleader_type: MisleaderType
    ) -> float:
        """修9: Clamp severity to the type-specific metadata range.

        Ensures severity stays within [min_severity, max_severity] from
        MISLEADER_TAXONOMY.  This prevents, e.g., INVERTED_AXIS (min=0.5)
        receiving a 0.3 severity, or MISSING_AXIS_LABELS (max=0.5) receiving 0.9.

        Args:
            severity_float: Unclamped severity in [0, 1].
            misleader_type: The MisleaderType being applied.

        Returns:
            Clamped severity float.
        """
        from src.data.misleader_types import MISLEADER_TAXONOMY

        metadata = MISLEADER_TAXONOMY.get(misleader_type)
        if metadata is None:
            return severity_float
        return max(metadata.min_severity, min(metadata.max_severity, severity_float))

    def update(self, reward: float, feedback: "DetectionResult") -> None:
        """
        Update agent based on Blue Agent's detection result.

        Args:
            reward: Reward signal (positive if Blue failed to detect)
            feedback: Detection result from Blue Agent
        """
        detected = feedback.is_misleading if feedback else False
        detection_confidence = feedback.confidence if feedback else 0.0

        self.state.record(
            {
                "reward": reward,
                "won": reward > 0,
                "detected": detected,
            }
        )

        # Update strategy selector based on mode
        from .bandit_selector import BanditStrategySelector

        combo = getattr(self, "_last_strategy_combo", None)
        is_combo = getattr(self, "_last_is_combo", False)

        if isinstance(self.strategy_selector, BanditStrategySelector):
            if is_combo and combo and len(combo) >= 2:
                # Combo: update both individual and combo stats
                self.strategy_selector.update_combo(
                    strategy_types=combo,
                    success=not detected,
                )
            elif self._last_strategy_type is not None:
                # Single strategy
                self.strategy_selector.update(
                    strategy_type=self._last_strategy_type,
                    success=not detected,
                )
        elif isinstance(self.strategy_selector, LLMEnhancedSelector):
            if self._last_strategy_type is not None:
                self.strategy_selector.record_outcome(
                    strategy_type=self._last_strategy_type,
                    severity=self._last_severity,
                    detected=detected,
                    detection_confidence=detection_confidence,
                )

        if reward > 0:
            self.successful_strategies.append(
                {
                    "epoch": self.state.epoch,
                    "step": self.state.step,
                    "feedback": feedback,
                }
            )
            logger.debug("Successful deception recorded")
        else:
            logger.debug("Deception detected, adjusting strategy")

    def _get_model_state(self) -> Dict[str, Any]:
        """Get model state for checkpointing."""
        from .bandit_selector import BanditStrategySelector

        state: Dict[str, Any] = {
            "strategy_usage": self.strategy_usage,
            "strategy_mode": self.config.strategy_mode,
        }

        if isinstance(self.strategy_selector, BanditStrategySelector):
            state["bandit_state"] = self.strategy_selector.get_state()

        return state

    def _load_model_state(self, state: Dict[str, Any]) -> None:
        """Load model state from checkpoint."""
        from .bandit_selector import BanditStrategySelector

        self.strategy_usage = state.get("strategy_usage", {})

        if isinstance(self.strategy_selector, BanditStrategySelector):
            bandit_state = state.get("bandit_state")
            if bandit_state:
                self.strategy_selector.load_state(bandit_state)

    def get_diversity_score(self) -> float:
        """
        Calculate diversity score based on strategy usage.

        Returns:
            Diversity score between 0 and 1
        """
        if not self.strategy_usage:
            return 0.0

        total = sum(self.strategy_usage.values())
        if total == 0:
            return 0.0

        # Calculate entropy-based diversity
        import math

        entropy = 0.0
        for count in self.strategy_usage.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)

        # Normalize by maximum entropy
        n_types = len(self.strategy_usage)
        max_entropy = math.log2(n_types) if n_types > 1 else 1
        return entropy / max_entropy if max_entropy > 0 else 0.0


# Strategy Selectors


class MisleadingStrategy:
    """Represents a selected misleading strategy."""

    def __init__(
        self,
        misleader_type: MisleaderType,
        parameters: Dict[str, Any],
        severity: float,
        details: Dict[str, Any],
    ):
        self.misleader_type = misleader_type
        self.parameters = parameters
        self.severity = severity
        self.details = details


class RuleBasedSelector:
    """Selects misleading strategies using predefined rules."""

    def __init__(
        self,
        allowed_types: Optional[List[str]] = None,
        severity_range: Tuple[float, float] = (0.1, 1.0),
    ):
        self.allowed_types = allowed_types
        self.severity_range = severity_range

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
    ) -> MisleadingStrategy:
        """Select a strategy based on rules."""
        # Get applicable misleader types for this chart
        applicable_types = self._get_applicable_types(attack_surface, chart_type)

        if not applicable_types:
            # Fallback to a generic strategy
            return self._get_fallback_strategy(target_severity)

        # Select randomly from applicable types (for now)
        selected_type = random.choice(applicable_types)

        # Generate parameters based on severity
        parameters = self._generate_parameters(selected_type, target_severity)

        # 修9: clamp severity to the type-specific metadata range
        severity = self._clamp_severity_for_type(
            self._severity_to_float(target_severity), selected_type
        )

        return MisleadingStrategy(
            misleader_type=selected_type,
            parameters=parameters,
            severity=severity,
            details={"selection_method": "rule_based"},
        )

    def _get_applicable_types(
        self, attack_surface: AttackSurface, chart_type: str
    ) -> List[MisleaderType]:
        """Get misleader types applicable to this chart.

        Issue #39: Expanded from 4 types to full 28 types coverage.
        Maps vulnerabilities from all 8 categories to their corresponding
        MisleaderType enum values.
        """
        applicable = []

        # === Axis Manipulation (6 types) ===
        for vuln in attack_surface.axis_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "truncated_axis":
                applicable.append(MisleaderType.TRUNCATED_AXIS)
            elif vuln_type == "inverted_axis":
                applicable.append(MisleaderType.INVERTED_AXIS)
            elif vuln_type == "dual_axis_manipulation":
                applicable.append(MisleaderType.DUAL_AXIS_MANIPULATION)
            elif vuln_type == "non_linear_scale":
                applicable.append(MisleaderType.NON_LINEAR_SCALE)
            elif vuln_type == "inconsistent_intervals":
                applicable.append(MisleaderType.INCONSISTENT_INTERVALS)
            elif vuln_type == "missing_axis_labels":
                applicable.append(MisleaderType.MISSING_AXIS_LABELS)

        # === Visual Distortion (5 types) ===
        for vuln in attack_surface.encoding_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "3d_distortion":
                applicable.append(MisleaderType.THREE_D_DISTORTION)
            elif vuln_type == "area_size_manipulation":
                applicable.append(MisleaderType.AREA_SIZE_MANIPULATION)
            elif vuln_type == "perspective_distortion":
                applicable.append(MisleaderType.PERSPECTIVE_DISTORTION)
            elif vuln_type == "bubble_size_scaling":
                applicable.append(MisleaderType.BUBBLE_SIZE_SCALING)

        for vuln in attack_surface.scale_vulnerabilities:
            if vuln["type"] == "aspect_ratio":
                applicable.append(MisleaderType.ASPECT_RATIO_DISTORTION)

        # === Data Manipulation (5 types) ===
        for vuln in attack_surface.data_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "cherry_picking":
                applicable.append(MisleaderType.CHERRY_PICKING)
            elif vuln_type == "binning_manipulation":
                applicable.append(MisleaderType.BINNING_MANIPULATION)
            elif vuln_type == "aggregation_deception":
                applicable.append(MisleaderType.AGGREGATION_DECEPTION)
            elif vuln_type == "outlier_hiding":
                applicable.append(MisleaderType.OUTLIER_HIDING)
            elif vuln_type == "baseline_manipulation":
                applicable.append(MisleaderType.BASELINE_MANIPULATION)

        # === Design Deception (4 types) ===
        for vuln in attack_surface.design_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "color_manipulation":
                applicable.append(MisleaderType.COLOR_MANIPULATION)
            elif vuln_type == "misleading_annotation":
                applicable.append(MisleaderType.MISLEADING_ANNOTATION)
            elif vuln_type == "chart_type_mismatch":
                applicable.append(MisleaderType.CHART_TYPE_MISMATCH)
            elif vuln_type == "legend_manipulation":
                applicable.append(MisleaderType.LEGEND_MANIPULATION)

        # === Cognitive Exploitation (4 types) ===
        for vuln in attack_surface.cognitive_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "correlation_causation":
                applicable.append(MisleaderType.CORRELATION_CAUSATION)
            elif vuln_type == "context_omission":
                applicable.append(MisleaderType.CONTEXT_OMISSION)
            elif vuln_type == "framing_bias":
                applicable.append(MisleaderType.FRAMING_BIAS)
            elif vuln_type == "comparison_distortion":
                applicable.append(MisleaderType.COMPARISON_DISTORTION)

        # === Statistical Deception (4 types) ===
        for vuln in attack_surface.statistical_vulnerabilities:
            vuln_type = vuln["type"]
            if vuln_type == "misrepresentation":
                applicable.append(MisleaderType.MISREPRESENTATION)
            elif vuln_type == "concealed_uncertainty":
                applicable.append(MisleaderType.CONCEALED_UNCERTAINTY)
            elif vuln_type == "missing_normalization":
                applicable.append(MisleaderType.MISSING_NORMALIZATION)
            elif vuln_type == "cumulative_misuse":
                applicable.append(MisleaderType.CUMULATIVE_MISUSE)

        # Deduplicate while preserving order
        seen = set()
        unique_applicable = []
        for t in applicable:
            if t not in seen:
                seen.add(t)
                unique_applicable.append(t)

        # Filter by allowed types if specified
        if self.allowed_types:
            unique_applicable = [
                t for t in unique_applicable if t.value in self.allowed_types
            ]

        return unique_applicable

    def _generate_parameters(
        self, misleader_type: MisleaderType, target_severity: Severity
    ) -> Dict[str, Any]:
        """Generate parameters for the selected misleader type."""
        severity_factor = self._severity_to_float(target_severity)

        if misleader_type == MisleaderType.TRUNCATED_AXIS:
            # Higher severity = more truncation
            return {"truncate_percent": 0.3 + (severity_factor * 0.5)}
        elif misleader_type == MisleaderType.ASPECT_RATIO_DISTORTION:
            return {
                "ratio": 0.5
                + (1 - severity_factor) * 1.5  # More distortion = smaller ratio
            }
        elif misleader_type == MisleaderType.THREE_D_DISTORTION:
            return {"perspective_angle": 30 + (severity_factor * 30)}

        return {}

    def _severity_to_float(self, severity: Severity) -> float:
        """Convert severity enum to float via the global mapping."""
        from src.training.severity_config import severity_to_float

        return severity_to_float(severity)

    @staticmethod
    def _clamp_severity_for_type(
        severity_float: float, misleader_type: "MisleaderType"
    ) -> float:
        """修9: Clamp severity to the type-specific metadata range.

        Mirrors RedAgent._clamp_severity_for_type — defined here so all
        selectors (RuleBasedSelector and its subclasses) can use it.
        """
        from src.data.misleader_types import MISLEADER_TAXONOMY

        metadata = MISLEADER_TAXONOMY.get(misleader_type)
        if metadata is None:
            return severity_float
        return max(metadata.min_severity, min(metadata.max_severity, severity_float))

    def _get_fallback_strategy(self, target_severity: Severity) -> MisleadingStrategy:
        """Get a fallback strategy when no specific one applies."""
        fallback_type = MisleaderType.ASPECT_RATIO_DISTORTION
        severity = self._clamp_severity_for_type(
            self._severity_to_float(target_severity), fallback_type
        )
        return MisleadingStrategy(
            misleader_type=fallback_type,
            parameters={"ratio": 0.5},
            severity=severity,
            details={"selection_method": "fallback"},
        )


class LLMEnhancedSelector(RuleBasedSelector):
    """Selects strategies using LLM assistance for creativity.

    Integrates with LLMStrategySelector to use LLM for:
    1. Attack surface analysis - identifying chart vulnerabilities
    2. Strategy recommendation - selecting optimal manipulation strategies
    3. Performance tracking - learning from past outcomes
    """

    def __init__(
        self,
        llm_client: LLMInterface,
        temperature: float = 0.7,
        use_creativity: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.llm_client = llm_client
        self.use_creativity = use_creativity

        # Import here to avoid circular imports
        from .llm_strategy import LLMStrategySelector

        self._llm_selector = LLMStrategySelector(
            llm_client=llm_client,
            track_performance=True,
            temperature=temperature,
        )
        logger.info("LLMEnhancedSelector initialized with LLM client")

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
    ) -> MisleadingStrategy:
        """Select strategy with LLM enhancement.

        Uses LLM to analyze the chart and recommend strategies.
        Falls back to rule-based selection if LLM fails.
        """
        severity_float = self._severity_to_float(target_severity)

        # If data and config are available, use LLM-driven selection
        if data is not None and config is not None:
            try:
                llm_strategy = self._run_llm_selection(
                    config=config,
                    data=data,
                    target_severity=severity_float,
                )
                if llm_strategy is not None:
                    return llm_strategy
            except Exception as e:
                logger.warning(f"LLM strategy selection failed: {e}")

        # Fallback to rule-based selection
        logger.debug("Falling back to rule-based strategy selection")
        return super().select(attack_surface, target_severity, chart_type)

    def _run_llm_selection(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        target_severity: float,
    ) -> Optional[MisleadingStrategy]:
        """Run LLM-driven strategy selection (sync wrapper for async calls).

        Returns:
            MisleadingStrategy if LLM succeeds, None otherwise
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # We're inside an existing event loop (e.g. Jupyter, async trainer)
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor() as pool:
                    result = pool.submit(
                        asyncio.run,
                        self._async_llm_selection(config, data, target_severity),
                    ).result()
                return result
            else:
                return loop.run_until_complete(
                    self._async_llm_selection(config, data, target_severity)
                )
        except RuntimeError:
            # No event loop exists, create one
            return asyncio.run(self._async_llm_selection(config, data, target_severity))

    async def _async_llm_selection(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        target_severity: float,
    ) -> Optional[MisleadingStrategy]:
        """Async LLM strategy selection pipeline."""
        # Step 1: Analyze attack surface via LLM
        llm_attack_surface = await self._llm_selector.analyze_attack_surface(
            config=config,
            data=data,
        )

        # Step 2: Get strategy recommendation
        recommendation = await self._llm_selector.select_strategy(
            attack_surface=llm_attack_surface,
            target_severity=target_severity,
            curriculum_level=1,
        )

        # Step 3: Convert StrategyRecommendation to MisleadingStrategy
        return MisleadingStrategy(
            misleader_type=recommendation.primary_strategy,
            parameters={
                "secondary_strategies": [
                    s.value for s in recommendation.secondary_strategies
                ],
                "detection_evasion_tips": recommendation.detection_evasion_tips,
            },
            severity=recommendation.severity,
            details={
                "selection_method": "llm_enhanced",
                "combination_rationale": recommendation.combination_rationale,
                "expected_deception_level": recommendation.expected_deception_level,
                "confidence": recommendation.confidence,
                "vulnerability_score": llm_attack_surface.vulnerability_score,
            },
        )

    def record_outcome(
        self,
        strategy_type: MisleaderType,
        severity: float,
        detected: bool,
        detection_confidence: float,
    ) -> None:
        """Record strategy outcome for performance tracking."""
        self._llm_selector.record_outcome(
            strategy_type=strategy_type,
            severity=severity,
            detected=detected,
            detection_confidence=detection_confidence,
        )

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary from the LLM selector."""
        return self._llm_selector.get_performance_summary()


class RLPolicySelector(RuleBasedSelector):
    """Selects strategies using a learned policy network."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.policy_network = None  # Will be trained

    def select(
        self,
        attack_surface: AttackSurface,
        target_severity: Severity,
        chart_type: str,
        data: Optional[pd.DataFrame] = None,
        config: Optional[ChartConfig] = None,
    ) -> MisleadingStrategy:
        """Select strategy using policy network."""
        if self.policy_network is None:
            # Fall back to rule-based if not trained
            return super().select(attack_surface, target_severity, chart_type)

        # TODO: Implement policy network inference
        return super().select(attack_surface, target_severity, chart_type)
