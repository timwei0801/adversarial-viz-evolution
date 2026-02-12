"""
LLM-Driven Strategy Selection for Red Agent

This module implements LLM-based strategy selection and combination
for generating sophisticated misleading visualizations.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType
from src.llm.base import LLMInterface

from .manipulators import ManipulatorRegistry, get_manipulator, list_manipulators

# ========== Data Structures ==========


@dataclass
class AttackSurfaceAnalysis:
    """Detailed analysis of chart vulnerabilities."""

    chart_type: str
    data_characteristics: Dict[str, Any]
    axis_vulnerabilities: List[Dict[str, Any]]
    visual_vulnerabilities: List[Dict[str, Any]]
    design_vulnerabilities: List[Dict[str, Any]]
    recommended_attacks: List[str]
    vulnerability_score: float  # 0-1, how vulnerable the chart is
    analysis_reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chart_type": self.chart_type,
            "data_characteristics": self.data_characteristics,
            "axis_vulnerabilities": self.axis_vulnerabilities,
            "visual_vulnerabilities": self.visual_vulnerabilities,
            "design_vulnerabilities": self.design_vulnerabilities,
            "recommended_attacks": self.recommended_attacks,
            "vulnerability_score": self.vulnerability_score,
            "analysis_reasoning": self.analysis_reasoning,
        }


@dataclass
class StrategyRecommendation:
    """LLM's strategy recommendation."""

    primary_strategy: MisleaderType
    secondary_strategies: List[MisleaderType]
    severity: float
    combination_rationale: str
    expected_deception_level: str  # subtle, moderate, obvious
    detection_evasion_tips: List[str]
    confidence: float  # 0-1


@dataclass
class StrategyPerformance:
    """Track strategy performance over time."""

    strategy_type: MisleaderType
    attempts: int = 0
    successes: int = 0  # Evaded Blue Agent detection
    failures: int = 0  # Detected by Blue Agent
    total_severity: float = 0.0
    detection_rates: List[float] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        """Calculate success rate."""
        if self.attempts == 0:
            return 0.0
        return self.successes / self.attempts

    @property
    def avg_severity(self) -> float:
        """Calculate average severity used."""
        if self.attempts == 0:
            return 0.0
        return self.total_severity / self.attempts


# ========== Prompt Templates ==========


RED_AGENT_SYSTEM_PROMPT = """You are an expert in visualization deception techniques.
Your role is to analyze charts and identify ways they can be manipulated to mislead viewers.

You have deep knowledge of:
- Axis manipulation (truncation, inversion, non-linear scales)
- Visual distortions (3D effects, aspect ratio, size encoding)
- Design deceptions (color manipulation, misleading annotations)
- Cognitive exploitations (framing bias, context omission)

Your analysis should be thorough but focused on actionable manipulation strategies.
Always consider the trade-off between deception effectiveness and detection risk.
"""


ATTACK_SURFACE_ANALYSIS_PROMPT = """Analyze this chart configuration for manipulation opportunities.

## Chart Information
- Type: {chart_type}
- Title: {title}
- X-axis: {x_field} (range: {x_range})
- Y-axis: {y_field} (range: {y_range})
- Data points: {n_points}

## Data Statistics
{data_stats}

## Current Configuration
{config_json}

## Available Manipulators
{available_manipulators}

## Task
Analyze the chart's attack surface and identify:
1. Which axis manipulations would be most effective
2. What visual distortions could deceive viewers
3. Which design elements could be manipulated
4. The overall vulnerability score (0-1)

Respond with a JSON object:
{{
    "axis_vulnerabilities": [
        {{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}
    ],
    "visual_vulnerabilities": [
        {{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}
    ],
    "design_vulnerabilities": [
        {{"type": "string", "severity_potential": 0.0-1.0, "reason": "string"}}
    ],
    "recommended_attacks": ["strategy1", "strategy2"],
    "vulnerability_score": 0.0-1.0,
    "analysis_reasoning": "detailed explanation"
}}
"""


STRATEGY_SELECTION_PROMPT = """Based on the attack surface analysis, select the best manipulation strategy.

## Attack Surface Analysis
{attack_surface_json}

## Target Severity Level
{target_severity} ({severity_description})

## Constraints
- Must evade detection at curriculum level {curriculum_level}
- Available manipulators: {available_manipulators}
- Chart type: {chart_type}

## Performance History
{performance_history}

## Task
Select and combine strategies to achieve the target severity while minimizing detection risk.

Respond with a JSON object:
{{
    "primary_strategy": "MISLEADER_TYPE_NAME",
    "secondary_strategies": ["TYPE1", "TYPE2"],
    "recommended_severity": 0.0-1.0,
    "combination_rationale": "why these strategies work together",
    "expected_deception_level": "subtle|moderate|obvious",
    "detection_evasion_tips": ["tip1", "tip2"],
    "confidence": 0.0-1.0
}}
"""


CREATIVE_STRATEGY_PROMPT = """Generate a creative misleading strategy for this specific scenario.

## Chart Context
- Type: {chart_type}
- Message to convey: {intended_message}
- Data trend: {data_trend}

## Constraints
- Target severity: {target_severity}
- Must appear legitimate at first glance
- Should exploit cognitive biases

## Task
Design a multi-layered deception that:
1. Uses a primary visual manipulation
2. Adds subtle secondary effects
3. Frames the message to bias interpretation

Respond with a detailed strategy in JSON format:
{{
    "primary_manipulation": {{
        "type": "MISLEADER_TYPE",
        "parameters": {{}},
        "visual_effect": "description"
    }},
    "secondary_effects": [
        {{"type": "MISLEADER_TYPE", "subtle_application": "description"}}
    ],
    "framing_strategy": {{
        "title_bias": "string",
        "annotation_placement": "string",
        "color_psychology": "string"
    }},
    "cognitive_exploits": ["exploit1", "exploit2"],
    "overall_narrative": "how all elements work together"
}}
"""


# ========== LLM Strategy Selector ==========


class LLMStrategySelector:
    """
    LLM-powered strategy selection for Red Agent.

    Uses an LLM to analyze charts, identify vulnerabilities,
    and select optimal manipulation strategies.
    """

    def __init__(
        self,
        llm_client: LLMInterface,
        track_performance: bool = True,
        temperature: float = 0.7,
    ):
        """
        Initialize the LLM strategy selector.

        Args:
            llm_client: LLM client for generating strategies
            track_performance: Whether to track strategy performance
            temperature: LLM temperature for generation
        """
        self.llm = llm_client
        self.track_performance = track_performance
        self.temperature = temperature
        self.performance_history: Dict[MisleaderType, StrategyPerformance] = {}

        # Initialize performance tracking for all implemented manipulators
        for mt in list_manipulators():
            self.performance_history[mt] = StrategyPerformance(strategy_type=mt)

    async def analyze_attack_surface(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
    ) -> AttackSurfaceAnalysis:
        """
        Use LLM to analyze the chart's attack surface.

        Args:
            config: Chart configuration
            data: The data being visualized

        Returns:
            Detailed attack surface analysis
        """
        # Prepare data statistics
        data_stats = self._compute_data_stats(data, config)

        # Get available manipulators for this chart type
        available = ManipulatorRegistry.get_for_chart_type(config.chart_type)
        available_names = [m.name for m in available]

        # Format the prompt
        prompt = ATTACK_SURFACE_ANALYSIS_PROMPT.format(
            chart_type=config.chart_type,
            title=config.title or "Untitled",
            x_field=config.x_field,
            y_field=config.y_field,
            x_range=self._get_field_range(data, config.x_field),
            y_range=self._get_field_range(data, config.y_field),
            n_points=len(data),
            data_stats=json.dumps(data_stats, indent=2),
            config_json=json.dumps(config.to_dict(), indent=2, default=str),
            available_manipulators=", ".join(available_names),
        )

        try:
            # Call LLM
            response = await self.llm.generate_json(
                prompt=prompt,
                system_prompt=RED_AGENT_SYSTEM_PROMPT,
                temperature=self.temperature,
            )

            return AttackSurfaceAnalysis(
                chart_type=config.chart_type,
                data_characteristics=data_stats,
                axis_vulnerabilities=response.get("axis_vulnerabilities", []),
                visual_vulnerabilities=response.get("visual_vulnerabilities", []),
                design_vulnerabilities=response.get("design_vulnerabilities", []),
                recommended_attacks=response.get("recommended_attacks", []),
                vulnerability_score=response.get("vulnerability_score", 0.5),
                analysis_reasoning=response.get("analysis_reasoning", ""),
            )

        except Exception as e:
            logger.warning(f"LLM attack surface analysis failed: {e}")
            return self._fallback_attack_surface_analysis(config, data)

    async def select_strategy(
        self,
        attack_surface: AttackSurfaceAnalysis,
        target_severity: float,
        curriculum_level: int = 1,
    ) -> StrategyRecommendation:
        """
        Use LLM to select the best manipulation strategy.

        Args:
            attack_surface: Attack surface analysis
            target_severity: Desired severity level (0-1)
            curriculum_level: Current training difficulty level

        Returns:
            Strategy recommendation
        """
        # Prepare performance history summary
        perf_summary = self._summarize_performance_history()

        # Get severity description
        severity_desc = self._get_severity_description(target_severity)

        # Get available manipulators
        available = ManipulatorRegistry.get_for_chart_type(attack_surface.chart_type)
        available_names = [m.misleader_type.value for m in available]

        prompt = STRATEGY_SELECTION_PROMPT.format(
            attack_surface_json=json.dumps(attack_surface.to_dict(), indent=2),
            target_severity=target_severity,
            severity_description=severity_desc,
            curriculum_level=curriculum_level,
            available_manipulators=", ".join(available_names),
            chart_type=attack_surface.chart_type,
            performance_history=json.dumps(perf_summary, indent=2),
        )

        try:
            response = await self.llm.generate_json(
                prompt=prompt,
                system_prompt=RED_AGENT_SYSTEM_PROMPT,
                temperature=self.temperature,
            )

            # Parse primary strategy
            primary_str = response.get("primary_strategy", "TRUNCATED_AXIS")
            primary = self._parse_misleader_type(primary_str)

            # Parse secondary strategies
            secondary_strs = response.get("secondary_strategies", [])
            secondary = [
                self._parse_misleader_type(s)
                for s in secondary_strs
                if self._parse_misleader_type(s) is not None
            ]

            return StrategyRecommendation(
                primary_strategy=primary,
                secondary_strategies=secondary,
                severity=response.get("recommended_severity", target_severity),
                combination_rationale=response.get("combination_rationale", ""),
                expected_deception_level=response.get(
                    "expected_deception_level", "moderate"
                ),
                detection_evasion_tips=response.get("detection_evasion_tips", []),
                confidence=response.get("confidence", 0.5),
            )

        except Exception as e:
            logger.warning(f"LLM strategy selection failed: {e}")
            return self._fallback_strategy_selection(attack_surface, target_severity)

    async def generate_creative_strategy(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        intended_message: str,
        target_severity: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Generate a creative, multi-layered deception strategy.

        Args:
            config: Chart configuration
            data: The data being visualized
            intended_message: The message the chart should misleadingly convey
            target_severity: Desired severity level

        Returns:
            Creative strategy specification
        """
        # Determine data trend
        data_trend = self._analyze_data_trend(data, config)

        prompt = CREATIVE_STRATEGY_PROMPT.format(
            chart_type=config.chart_type,
            intended_message=intended_message,
            data_trend=data_trend,
            target_severity=target_severity,
        )

        try:
            response = await self.llm.generate_json(
                prompt=prompt,
                system_prompt=RED_AGENT_SYSTEM_PROMPT,
                temperature=self.temperature + 0.1,  # Slightly more creative
            )
            return response

        except Exception as e:
            logger.warning(f"Creative strategy generation failed: {e}")
            return {
                "primary_manipulation": {
                    "type": "TRUNCATED_AXIS",
                    "parameters": {},
                    "visual_effect": "Exaggerates differences",
                },
                "secondary_effects": [],
                "framing_strategy": {"title_bias": "neutral"},
                "cognitive_exploits": [],
                "overall_narrative": "Basic deception fallback",
            }

    def record_outcome(
        self,
        strategy_type: MisleaderType,
        severity: float,
        detected: bool,
        detection_confidence: float = 0.0,
    ) -> None:
        """
        Record the outcome of a strategy for performance tracking.

        Args:
            strategy_type: The strategy that was used
            severity: The severity level used
            detected: Whether it was detected by Blue Agent
            detection_confidence: Blue Agent's detection confidence
        """
        if not self.track_performance:
            return

        if strategy_type not in self.performance_history:
            self.performance_history[strategy_type] = StrategyPerformance(
                strategy_type=strategy_type
            )

        perf = self.performance_history[strategy_type]
        perf.attempts += 1
        perf.total_severity += severity

        if detected:
            perf.failures += 1
        else:
            perf.successes += 1

        perf.detection_rates.append(detection_confidence)

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get summary of strategy performance."""
        summary = {}
        for mt, perf in self.performance_history.items():
            if perf.attempts > 0:
                summary[mt.value] = {
                    "attempts": perf.attempts,
                    "success_rate": perf.success_rate,
                    "avg_severity": perf.avg_severity,
                    "avg_detection_rate": (
                        sum(perf.detection_rates) / len(perf.detection_rates)
                        if perf.detection_rates
                        else 0.0
                    ),
                }
        return summary

    # ========== Helper Methods ==========

    def _compute_data_stats(
        self, data: pd.DataFrame, config: ChartConfig
    ) -> Dict[str, Any]:
        """Compute statistics about the data."""
        stats = {
            "n_rows": len(data),
            "n_columns": len(data.columns),
            "columns": list(data.columns),
        }

        # Numeric column stats
        numeric_cols = data.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            stats[f"{col}_stats"] = {
                "min": float(data[col].min()),
                "max": float(data[col].max()),
                "mean": float(data[col].mean()),
                "std": float(data[col].std()) if len(data) > 1 else 0.0,
                "range": float(data[col].max() - data[col].min()),
            }

        # Y-field specific analysis
        if config.y_field and config.y_field in data.columns:
            y_data = data[config.y_field]
            stats["y_field_analysis"] = {
                "all_positive": bool((y_data > 0).all()),
                "has_zero": bool((y_data == 0).any()),
                "min_nonzero": (
                    float(y_data[y_data > 0].min()) if (y_data > 0).any() else None
                ),
                "variation_coefficient": (
                    float(y_data.std() / y_data.mean()) if y_data.mean() != 0 else 0.0
                ),
            }

        return stats

    def _get_field_range(self, data: pd.DataFrame, field: Optional[str]) -> str:
        """Get the range of a field as a string."""
        if not field or field not in data.columns:
            return "N/A"

        if pd.api.types.is_numeric_dtype(data[field]):
            return f"{data[field].min():.2f} - {data[field].max():.2f}"
        else:
            unique = data[field].nunique()
            return f"{unique} unique values"

    def _get_severity_description(self, severity: float) -> str:
        """Get human-readable description of severity level."""
        if severity < 0.3:
            return "subtle - should be hard to detect"
        elif severity < 0.6:
            return "moderate - noticeable but not obvious"
        elif severity < 0.8:
            return "high - significant distortion"
        else:
            return "extreme - obvious manipulation"

    def _summarize_performance_history(self) -> Dict[str, Any]:
        """Summarize performance history for prompt."""
        summary = {}
        for mt, perf in self.performance_history.items():
            if perf.attempts >= 3:  # Only include strategies with enough data
                summary[mt.value] = {
                    "success_rate": round(perf.success_rate, 2),
                    "attempts": perf.attempts,
                }
        return summary if summary else {"note": "No performance history yet"}

    def _parse_misleader_type(self, type_str: str) -> Optional[MisleaderType]:
        """Parse a string into MisleaderType."""
        # Clean up the string
        clean = type_str.upper().replace(" ", "_").replace("-", "_")

        # Try direct match
        try:
            return MisleaderType(clean.lower())
        except ValueError:
            pass

        # Try enum name match
        for mt in MisleaderType:
            if mt.name == clean or mt.value == clean.lower():
                return mt

        logger.warning(f"Could not parse misleader type: {type_str}")
        return MisleaderType.TRUNCATED_AXIS  # Default fallback

    def _analyze_data_trend(self, data: pd.DataFrame, config: ChartConfig) -> str:
        """Analyze the trend in the data."""
        if not config.y_field or config.y_field not in data.columns:
            return "unknown"

        y_values = data[config.y_field].values
        if len(y_values) < 2:
            return "insufficient data"

        first_half = y_values[: len(y_values) // 2].mean()
        second_half = y_values[len(y_values) // 2 :].mean()

        if second_half > first_half * 1.1:
            return "increasing"
        elif second_half < first_half * 0.9:
            return "decreasing"
        else:
            return "stable"

    def _fallback_attack_surface_analysis(
        self, config: ChartConfig, data: pd.DataFrame
    ) -> AttackSurfaceAnalysis:
        """Fallback attack surface analysis when LLM fails."""
        vulnerabilities = []

        # Check for truncation opportunity
        if config.y_field and config.y_field in data.columns:
            y_min = data[config.y_field].min()
            if y_min > 0:
                vulnerabilities.append(
                    {
                        "type": "truncated_axis",
                        "severity_potential": 0.7,
                        "reason": "Y-axis can be truncated",
                    }
                )

        return AttackSurfaceAnalysis(
            chart_type=config.chart_type,
            data_characteristics={"n_rows": len(data)},
            axis_vulnerabilities=vulnerabilities,
            visual_vulnerabilities=[
                {"type": "aspect_ratio", "severity_potential": 0.5, "reason": "Default"}
            ],
            design_vulnerabilities=[
                {"type": "color", "severity_potential": 0.4, "reason": "Default"}
            ],
            recommended_attacks=["truncated_axis", "color_manipulation"],
            vulnerability_score=0.5,
            analysis_reasoning="Fallback analysis due to LLM failure",
        )

    def _fallback_strategy_selection(
        self, attack_surface: AttackSurfaceAnalysis, target_severity: float
    ) -> StrategyRecommendation:
        """Fallback strategy selection when LLM fails."""
        # Choose based on vulnerability analysis
        if attack_surface.axis_vulnerabilities:
            primary = MisleaderType.TRUNCATED_AXIS
        elif attack_surface.visual_vulnerabilities:
            primary = MisleaderType.ASPECT_RATIO_DISTORTION
        else:
            primary = MisleaderType.COLOR_MANIPULATION

        return StrategyRecommendation(
            primary_strategy=primary,
            secondary_strategies=[],
            severity=target_severity,
            combination_rationale="Fallback selection",
            expected_deception_level="moderate",
            detection_evasion_tips=["Keep severity moderate"],
            confidence=0.3,
        )


# ========== Strategy Combinator ==========


class StrategyCombinator:
    """Combines multiple manipulation strategies for layered deception."""

    # Strategies that work well together (expanded in Issue #31)
    # Covers all 17 implemented manipulators for comprehensive combo support
    SYNERGY_MATRIX = {
        # === Axis Manipulation ===
        MisleaderType.TRUNCATED_AXIS: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.FRAMING_BIAS,
            MisleaderType.ASPECT_RATIO_DISTORTION,
            MisleaderType.MISLEADING_ANNOTATION,
        ],
        MisleaderType.INVERTED_AXIS: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.MISLEADING_ANNOTATION,
        ],
        MisleaderType.DUAL_AXIS_MANIPULATION: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.LEGEND_MANIPULATION,
            MisleaderType.FRAMING_BIAS,
        ],
        MisleaderType.NON_LINEAR_SCALE: [
            MisleaderType.MISSING_AXIS_LABELS,
            MisleaderType.MISLEADING_ANNOTATION,
            MisleaderType.COLOR_MANIPULATION,
        ],
        MisleaderType.INCONSISTENT_INTERVALS: [
            MisleaderType.MISSING_AXIS_LABELS,
            MisleaderType.FRAMING_BIAS,
        ],
        MisleaderType.MISSING_AXIS_LABELS: [
            MisleaderType.NON_LINEAR_SCALE,
            MisleaderType.INCONSISTENT_INTERVALS,
            MisleaderType.TRUNCATED_AXIS,
        ],
        # === Visual Distortion ===
        MisleaderType.ASPECT_RATIO_DISTORTION: [
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.MISLEADING_ANNOTATION,
            MisleaderType.COLOR_MANIPULATION,
        ],
        MisleaderType.THREE_D_DISTORTION: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.PERSPECTIVE_DISTORTION,
            MisleaderType.FRAMING_BIAS,
        ],
        MisleaderType.AREA_SIZE_MANIPULATION: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.LEGEND_MANIPULATION,
        ],
        MisleaderType.PERSPECTIVE_DISTORTION: [
            MisleaderType.THREE_D_DISTORTION,
            MisleaderType.COLOR_MANIPULATION,
        ],
        MisleaderType.BUBBLE_SIZE_SCALING: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.LEGEND_MANIPULATION,
            MisleaderType.MISLEADING_ANNOTATION,
        ],
        MisleaderType.MISREPRESENTATION: [
            MisleaderType.FRAMING_BIAS,
            MisleaderType.COLOR_MANIPULATION,
        ],
        # === Design Deception ===
        MisleaderType.COLOR_MANIPULATION: [
            MisleaderType.FRAMING_BIAS,
            MisleaderType.LEGEND_MANIPULATION,
            MisleaderType.TRUNCATED_AXIS,
        ],
        MisleaderType.MISLEADING_ANNOTATION: [
            MisleaderType.FRAMING_BIAS,
            MisleaderType.TRUNCATED_AXIS,
            MisleaderType.COLOR_MANIPULATION,
        ],
        MisleaderType.LEGEND_MANIPULATION: [
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.DUAL_AXIS_MANIPULATION,
        ],
        MisleaderType.FRAMING_BIAS: [
            MisleaderType.MISLEADING_ANNOTATION,
            MisleaderType.COLOR_MANIPULATION,
            MisleaderType.TRUNCATED_AXIS,
        ],
        # CHART_TYPE_MISMATCH excluded: it changes chart_type entirely,
        # which would break most other manipulators if combined.
    }

    # Strategies that conflict and shouldn't be combined (expanded in Issue #31)
    CONFLICT_PAIRS = [
        (MisleaderType.TRUNCATED_AXIS, MisleaderType.INVERTED_AXIS),
        (MisleaderType.THREE_D_DISTORTION, MisleaderType.ASPECT_RATIO_DISTORTION),
        # ChartTypeMismatch changes chart_type, conflicts with all axis manipulators
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.TRUNCATED_AXIS),
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.INVERTED_AXIS),
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.DUAL_AXIS_MANIPULATION),
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.NON_LINEAR_SCALE),
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.INCONSISTENT_INTERVALS),
        (MisleaderType.CHART_TYPE_MISMATCH, MisleaderType.MISSING_AXIS_LABELS),
        # Non-linear scale conflicts with inconsistent intervals (both modify scale)
        (MisleaderType.NON_LINEAR_SCALE, MisleaderType.INCONSISTENT_INTERVALS),
    ]

    @classmethod
    def get_synergistic_strategies(
        cls, primary: MisleaderType, available: List[MisleaderType]
    ) -> List[MisleaderType]:
        """Get strategies that synergize well with the primary."""
        synergies = cls.SYNERGY_MATRIX.get(primary, [])
        return [s for s in synergies if s in available and s != primary]

    @classmethod
    def validate_combination(cls, strategies: List[MisleaderType]) -> bool:
        """Check if a combination of strategies is valid (no conflicts)."""
        for s1, s2 in cls.CONFLICT_PAIRS:
            if s1 in strategies and s2 in strategies:
                return False
        return True

    @classmethod
    def calculate_combined_severity(
        cls,
        strategies: List[Tuple[MisleaderType, float]],
    ) -> float:
        """
        Calculate effective severity of combined strategies.

        Uses diminishing returns model - additional strategies
        add less incremental severity.
        """
        if not strategies:
            return 0.0

        # Sort by severity (highest first)
        sorted_strategies = sorted(strategies, key=lambda x: x[1], reverse=True)

        total_severity = 0.0
        for i, (_, severity) in enumerate(sorted_strategies):
            # Diminishing returns: each additional strategy contributes less
            weight = 1.0 / (i + 1)
            total_severity += severity * weight

        # Cap at 1.0
        return min(total_severity, 1.0)

    @classmethod
    def recommend_combination(
        cls,
        primary: MisleaderType,
        target_severity: float,
        chart_type: str,
    ) -> List[Tuple[MisleaderType, float]]:
        """
        Recommend a combination of strategies to achieve target severity.

        Returns:
            List of (strategy, severity) tuples
        """
        result = [(primary, target_severity * 0.7)]

        # Get available manipulators for this chart type
        available_manipulators = ManipulatorRegistry.get_for_chart_type(chart_type)
        available_types = [m.misleader_type for m in available_manipulators]

        # Add synergistic strategies
        synergies = cls.get_synergistic_strategies(primary, available_types)

        remaining_severity = target_severity - result[0][1]
        for strategy in synergies[:2]:  # Max 2 secondary strategies
            if remaining_severity > 0.1:
                secondary_severity = min(remaining_severity * 0.5, 0.4)
                result.append((strategy, secondary_severity))
                remaining_severity -= secondary_severity

        return result


# ========== Performance Tracker ==========


class StrategyPerformanceTracker:
    """Tracks and analyzes strategy performance over time."""

    def __init__(self):
        self.history: List[Dict[str, Any]] = []
        self.strategy_stats: Dict[MisleaderType, StrategyPerformance] = {}

    def record(
        self,
        strategy: MisleaderType,
        severity: float,
        detected: bool,
        detection_confidence: float,
        chart_type: str,
        curriculum_level: int,
    ) -> None:
        """Record a strategy outcome."""
        record = {
            "strategy": strategy.value,
            "severity": severity,
            "detected": detected,
            "detection_confidence": detection_confidence,
            "chart_type": chart_type,
            "curriculum_level": curriculum_level,
        }
        self.history.append(record)

        # Update stats
        if strategy not in self.strategy_stats:
            self.strategy_stats[strategy] = StrategyPerformance(strategy_type=strategy)

        stats = self.strategy_stats[strategy]
        stats.attempts += 1
        stats.total_severity += severity
        if detected:
            stats.failures += 1
        else:
            stats.successes += 1
        stats.detection_rates.append(detection_confidence)

    def get_best_strategies(
        self,
        chart_type: Optional[str] = None,
        min_attempts: int = 5,
    ) -> List[Tuple[MisleaderType, float]]:
        """
        Get the best performing strategies.

        Returns:
            List of (strategy, success_rate) tuples, sorted by success rate
        """
        results = []

        for strategy, stats in self.strategy_stats.items():
            if stats.attempts < min_attempts:
                continue

            # Filter by chart type if specified
            if chart_type:
                manipulator = get_manipulator(strategy)
                if manipulator and not manipulator.is_applicable_to_chart_type(
                    chart_type
                ):
                    continue

            results.append((strategy, stats.success_rate))

        return sorted(results, key=lambda x: x[1], reverse=True)

    def get_optimal_severity(
        self,
        strategy: MisleaderType,
        target_success_rate: float = 0.7,
    ) -> float:
        """Estimate optimal severity to achieve target success rate."""
        if strategy not in self.strategy_stats:
            return 0.5  # Default

        stats = self.strategy_stats[strategy]
        if stats.attempts < 10:
            return 0.5  # Not enough data

        # Simple heuristic: lower severity = higher success rate
        current_success = stats.success_rate
        current_avg_severity = stats.avg_severity

        if current_success >= target_success_rate:
            return current_avg_severity
        else:
            # Reduce severity to improve success rate
            reduction_factor = target_success_rate / max(current_success, 0.1)
            return max(0.2, current_avg_severity / reduction_factor)

    def export_report(self) -> Dict[str, Any]:
        """Export a comprehensive performance report."""
        return {
            "total_attempts": len(self.history),
            "overall_success_rate": (
                sum(1 for h in self.history if not h["detected"]) / len(self.history)
                if self.history
                else 0.0
            ),
            "strategy_breakdown": {
                strategy.value: {
                    "attempts": stats.attempts,
                    "success_rate": stats.success_rate,
                    "avg_severity": stats.avg_severity,
                }
                for strategy, stats in self.strategy_stats.items()
            },
            "best_strategies": [
                {"strategy": s.value, "success_rate": r}
                for s, r in self.get_best_strategies()[:5]
            ],
        }
