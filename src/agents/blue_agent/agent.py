"""
Blue Agent Implementation

The Blue Agent detects misleading visualizations using a multi-modal approach:
1. Visual Analysis: Analyze the chart image using Vision LLM
2. Config Analysis: Analyze chart parameters
3. Data Analysis: Compare with original data
"""

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import pandas as pd
from loguru import logger
from PIL import Image

from src.data.misleader_types import (
    MisleaderType,
    get_contextual_rule,
    get_contextual_severity_modifier,
    is_contextually_misleading,
)
from src.llm.base import LLMInterface

from ..base import AgentConfig, BaseAgent
from .fusion import (
    ConflictResolutionStrategy,
    FinalDetectionResult,
    MultiModalFusionEngine,
    create_fusion_engine,
)
from .pattern_library import PatternLibrary
from .reasoner import LLMReasoner, ReasoningResult
from .unknown_pattern_detector import AnomalyResult, UnknownPatternDetector
from .vision_analyzer import LLMVisionAnalyzer, VisualAnalysisResult

if TYPE_CHECKING:
    from src.data.chart_config import ChartConfig


class DetectionMode(Enum):
    """Detection modes with different levels of information access."""

    VISUAL_ONLY = "visual_only"  # Only chart image (black-box)
    CONFIG_AWARE = "config_aware"  # Image + chart config (gray-box)
    COMPREHENSIVE = "comprehensive"  # Image + config + data (white-box)


@dataclass
class DetectionIssue:
    """Represents a single detected issue."""

    issue_type: MisleaderType
    severity: float  # 0.0 to 1.0
    location: Optional[str] = None  # Where in the chart
    description: str = ""
    confidence: float = 0.0


@dataclass
class DetectionResult:
    """Result of misleading chart detection."""

    is_misleading: bool
    confidence: float  # Overall confidence
    issues: List[DetectionIssue] = field(default_factory=list)
    explanation: str = ""
    detection_mode: DetectionMode = DetectionMode.VISUAL_ONLY
    # Q3 (2026-05-24) — calibrated P(misleading) from first-token yes/no
    # softmax in the reasoner. None when reasoner did not provide it
    # (e.g. fallback path, parse failure, non-vLLM backend).
    calibrated_confidence: Optional[float] = None

    @property
    def num_issues(self) -> int:
        return len(self.issues)

    @property
    def max_severity(self) -> float:
        if not self.issues:
            return 0.0
        return max(issue.severity for issue in self.issues)

    @property
    def correct_type(self) -> bool:
        """Check if we correctly identified the misleader type."""
        # This is set during evaluation when we have ground truth
        return getattr(self, "_correct_type", False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_misleading": self.is_misleading,
            "confidence": self.confidence,
            "issues": [
                {
                    "type": issue.issue_type.value,
                    "severity": issue.severity,
                    "location": issue.location,
                    "description": issue.description,
                    "confidence": issue.confidence,
                }
                for issue in self.issues
            ],
            "explanation": self.explanation,
            "detection_mode": self.detection_mode.value,
        }


@dataclass
class BlueAgentConfig(AgentConfig):
    """Configuration specific to Blue Agent."""

    name: str = "blue_agent"

    # Detection settings
    default_mode: DetectionMode = DetectionMode.COMPREHENSIVE
    confidence_threshold: float = 0.5  # Threshold for flagging as misleading

    # Vision LLM settings
    vision_model: str = "claude-3-5-sonnet-20241022"  # Claude Vision model
    vision_temperature: float = 0.3  # Lower temperature for consistent analysis
    vision_max_tokens: int = 2000
    enable_vision_analysis: bool = True

    # Rule-based checker settings
    enable_rule_checker: bool = True

    # LLM reasoning settings
    enable_llm_reasoning: bool = True

    # Multi-modal fusion settings
    enable_fusion: bool = True
    fusion_visual_weight: float = 0.35
    fusion_config_weight: float = 0.35
    fusion_data_weight: float = 0.30
    fusion_conflict_strategy: str = "weighted_average"  # See ConflictResolutionStrategy

    # EMA learning settings (for adaptive thresholds and fusion weights)
    threshold_lr: float = 0.1  # EMA learning rate for detection thresholds
    fusion_lr: float = 0.05  # EMA learning rate for fusion weights
    min_fusion_weight: float = 0.1  # Minimum weight for any fusion source

    # Unknown pattern detection settings (Issue #40)
    enable_unknown_pattern_detection: bool = True
    anomaly_sensitivity_boost: float = (
        0.05  # How much to lower thresholds on novel attack
    )
    unknown_pattern_anomaly_threshold: float = (
        0.3  # Min anomaly score to trigger recording
    )


class BlueAgent(BaseAgent):
    """
    Blue Agent: Detects misleading visualizations.

    Uses a multi-modal approach combining:
    1. Rule-based checking (config analysis)
    2. Visual analysis (using Vision LLM like Claude Vision)
    3. Data consistency analysis
    """

    def __init__(
        self,
        config: Optional[BlueAgentConfig] = None,
        llm_client: Optional[LLMInterface] = None,
    ):
        """
        Initialize Blue Agent.

        Args:
            config: Agent configuration
            llm_client: LLM client for vision analysis (optional, lazy init if not provided)
        """
        if config is None:
            config = BlueAgentConfig()

        super().__init__(config)

        self.config: BlueAgentConfig = config
        self._llm_client = llm_client
        self._vision_analyzer: Optional[LLMVisionAnalyzer] = None
        self._reasoner: Optional[LLMReasoner] = None

        # Initialize rule-based checker
        self.rule_checker = RuleBasedChecker() if config.enable_rule_checker else None

        # Initialize multi-modal fusion engine
        self._fusion_engine: Optional[MultiModalFusionEngine] = None
        if config.enable_fusion:
            self._init_fusion_engine()

        # Detection thresholds (can be updated during training)
        self.thresholds = {
            "truncated_axis": 0.5,
            "aspect_ratio": 0.6,
            "3d_distortion": 0.5,
            "inverted_axis": 0.7,
            "inappropriate_color": 0.6,
        }

        # Unknown pattern detection (Issue #40)
        self._unknown_pattern_detector: Optional[UnknownPatternDetector] = None
        self._pattern_library: Optional[PatternLibrary] = None
        self._last_anomaly_result: Optional[AnomalyResult] = None
        if config.enable_unknown_pattern_detection:
            self._unknown_pattern_detector = UnknownPatternDetector()
            self._pattern_library = PatternLibrary()

        logger.info(f"Blue Agent initialized with mode: {config.default_mode}")

    def _init_fusion_engine(self) -> None:
        """Initialize the multi-modal fusion engine."""
        strategy_map = {
            "highest_confidence": ConflictResolutionStrategy.HIGHEST_CONFIDENCE,
            "weighted_average": ConflictResolutionStrategy.WEIGHTED_AVERAGE,
            "conservative": ConflictResolutionStrategy.CONSERVATIVE,
            "liberal": ConflictResolutionStrategy.LIBERAL,
            "majority_vote": ConflictResolutionStrategy.MAJORITY_VOTE,
        }
        strategy = strategy_map.get(
            self.config.fusion_conflict_strategy,
            ConflictResolutionStrategy.WEIGHTED_AVERAGE,
        )

        self._fusion_engine = create_fusion_engine(
            visual_weight=self.config.fusion_visual_weight,
            config_weight=self.config.fusion_config_weight,
            data_weight=self.config.fusion_data_weight,
            misleading_threshold=self.config.confidence_threshold,
            conflict_strategy=strategy,
        )
        logger.debug("Multi-modal fusion engine initialized")

    @property
    def fusion_engine(self) -> Optional[MultiModalFusionEngine]:
        """Get the fusion engine, initializing if needed."""
        if self._fusion_engine is None and self.config.enable_fusion:
            self._init_fusion_engine()
        return self._fusion_engine

    def set_llm_client(self, llm_client: LLMInterface) -> None:
        """
        Set the LLM client for vision analysis and reasoning.

        Args:
            llm_client: LLM client that supports vision
        """
        self._llm_client = llm_client
        self._vision_analyzer = None  # Reset to reinitialize with new client
        self._reasoner = None  # Reset reasoner as well

    @property
    def vision_analyzer(self) -> Optional[LLMVisionAnalyzer]:
        """Get or initialize the vision analyzer."""
        if not self.config.enable_vision_analysis:
            return None

        if self._vision_analyzer is None and self._llm_client is not None:
            if self._llm_client.supports_vision:
                self._vision_analyzer = LLMVisionAnalyzer(
                    llm_client=self._llm_client,
                    temperature=self.config.vision_temperature,
                    max_tokens=self.config.vision_max_tokens,
                )
            else:
                logger.warning(
                    f"LLM client {self._llm_client.provider_name} "
                    "does not support vision. Vision analysis disabled."
                )

        return self._vision_analyzer

    @property
    def reasoner(self) -> Optional[LLMReasoner]:
        """Get or initialize the LLM reasoner."""
        if not self.config.enable_llm_reasoning:
            return None

        if self._reasoner is None and self._llm_client is not None:
            self._reasoner = LLMReasoner(
                llm_client=self._llm_client,
                temperature=self.config.vision_temperature,  # Use same temperature
                max_tokens=1500,
            )

        return self._reasoner

    def forward(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
    ) -> DetectionResult:
        """
        Detect misleading elements in a chart.

        This is an alias for detect() for consistency with BaseAgent interface.
        """
        return self.detect(chart_image, chart_config, data)

    def detect(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
        mode: Optional[DetectionMode] = None,
    ) -> DetectionResult:
        """
        Detect misleading elements in a chart.

        Args:
            chart_image: The chart image to analyze
            chart_config: Chart configuration (optional, for gray/white box)
            data: Original data (optional, for white box)
            mode: Detection mode (uses default if not specified)

        Returns:
            DetectionResult with findings
        """
        if mode is None:
            mode = self._determine_mode(chart_config, data)

        logger.debug(f"Detecting with mode: {mode}")

        all_issues: List[DetectionIssue] = []
        visual_analysis_result: Optional[VisualAnalysisResult] = None
        config_issues: List[DetectionIssue] = []
        data_issues: List[DetectionIssue] = []

        # Level 1: Visual Analysis (always performed)
        visual_result = self._visual_analysis(chart_image)
        all_issues.extend(visual_result.issues)
        # Store visual analysis result for LLM reasoning
        if hasattr(self, "_last_visual_analysis"):
            visual_analysis_result = self._last_visual_analysis

        # Level 2: Config Analysis (if config available)
        if chart_config is not None and mode != DetectionMode.VISUAL_ONLY:
            config_result = self._config_analysis(chart_config)
            config_issues = config_result.issues
            all_issues.extend(config_issues)

        # Level 3: Data Consistency Analysis (if data available)
        if (
            data is not None
            and chart_config is not None
            and mode == DetectionMode.COMPREHENSIVE
        ):
            data_result = self._data_consistency_analysis(data, chart_config)
            data_issues = data_result.issues
            all_issues.extend(data_issues)

        # Aggregate and reason about all findings
        final_result = self._aggregate_results(
            all_issues,
            mode,
            visual_analysis_result=visual_analysis_result,
            config_issues=config_issues,
            data_issues=data_issues,
        )

        # Q3 (2026-05-24): second-pass calibrated probability extraction.
        # Adds a short 1-token vision Yes/No call → softmax over logprobs.
        # Result goes into DetectionResult.calibrated_confidence for
        # downstream ROC/Brier/ECE analysis. The main pipeline behaviour
        # (is_misleading, confidence, issues) is unchanged.
        if final_result.calibrated_confidence is None:
            cal = self._run_calibration_pass_sync(chart_image)
            if cal is not None:
                final_result.calibrated_confidence = float(cal)

        return final_result

    def detect_with_fusion(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
        mode: Optional[DetectionMode] = None,
    ) -> FinalDetectionResult:
        """
        Detect misleading elements using multi-modal fusion.

        This method performs separate analyses (visual, config, data) and
        then fuses the results using the multi-modal fusion engine for
        a comprehensive final result.

        Args:
            chart_image: The chart image to analyze
            chart_config: Chart configuration (optional, for gray/white box)
            data: Original data (optional, for white box)
            mode: Detection mode (uses default if not specified)

        Returns:
            FinalDetectionResult with fused findings from all sources
        """
        if mode is None:
            mode = self._determine_mode(chart_config, data)

        logger.debug(f"Detecting with fusion, mode: {mode}")

        # Perform individual analyses
        visual_result: Optional[DetectionResult] = None
        config_result: Optional[DetectionResult] = None
        data_result: Optional[DetectionResult] = None
        visual_analysis: Optional[VisualAnalysisResult] = None

        # Level 1: Visual Analysis (always performed)
        visual_result = self._visual_analysis(chart_image)
        if hasattr(self, "_last_visual_analysis"):
            visual_analysis = self._last_visual_analysis

        # Level 2: Config Analysis (if config available)
        if chart_config is not None and mode != DetectionMode.VISUAL_ONLY:
            config_result = self._config_analysis(chart_config)

        # Level 3: Data Consistency Analysis (if data available)
        if (
            data is not None
            and chart_config is not None
            and mode == DetectionMode.COMPREHENSIVE
        ):
            data_result = self._data_consistency_analysis(data, chart_config)

        # Use fusion engine to combine results
        if self.fusion_engine is not None:
            fusion_result = self.fusion_engine.fuse(
                visual_result=visual_result,
                config_result=config_result,
                data_result=data_result,
                visual_analysis=visual_analysis,
                mode=mode,
            )
            return fusion_result
        else:
            # Fallback: create FinalDetectionResult from aggregated results
            all_issues = []
            if visual_result:
                all_issues.extend(visual_result.issues)
            if config_result:
                all_issues.extend(config_result.issues)
            if data_result:
                all_issues.extend(data_result.issues)

            aggregated = self._aggregate_results(all_issues, mode)

            return FinalDetectionResult(
                is_misleading=aggregated.is_misleading,
                overall_confidence=aggregated.confidence,
                severity_score=aggregated.max_severity,
                issues=aggregated.issues,
                explanation=aggregated.explanation,
                detection_mode=mode,
            )

    def _determine_mode(
        self, chart_config: Optional["ChartConfig"], data: Optional[pd.DataFrame]
    ) -> DetectionMode:
        """Determine detection mode based on available information."""
        if data is not None and chart_config is not None:
            return DetectionMode.COMPREHENSIVE
        elif chart_config is not None:
            return DetectionMode.CONFIG_AWARE
        else:
            return DetectionMode.VISUAL_ONLY

    def _visual_analysis(
        self,
        image: Union[Image.Image, str, Path],
    ) -> DetectionResult:
        """
        Analyze the chart image for visual issues.

        Uses LLM Vision for intelligent analysis, with fallback to
        basic heuristics if LLM is not available.

        Args:
            image: Chart image (PIL Image, path, or bytes)

        Returns:
            DetectionResult with visual issues
        """
        issues: List[DetectionIssue] = []
        self._last_visual_analysis: Optional[VisualAnalysisResult] = None

        # Try LLM-based vision analysis first
        if self.vision_analyzer is not None:
            try:
                visual_result = self._run_vision_analysis(image)
                self._last_visual_analysis = visual_result  # Store for LLM reasoning
                issues.extend(self._convert_visual_issues(visual_result))
            except Exception as e:
                logger.warning(
                    f"LLM vision analysis failed: {e}, falling back to heuristics"
                )
                issues.extend(self._fallback_visual_analysis(image))
        else:
            # Fallback to basic heuristics if no LLM available
            issues.extend(self._fallback_visual_analysis(image))

        is_misleading = len(issues) > 0
        confidence = max((i.confidence for i in issues), default=0.0)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=confidence,
            issues=issues,
            detection_mode=DetectionMode.VISUAL_ONLY,
        )

    def _run_vision_analysis(
        self,
        image: Union[Image.Image, str, Path],
    ) -> VisualAnalysisResult:
        """
        Run LLM vision analysis (sync wrapper for async method).

        Args:
            image: Chart image

        Returns:
            VisualAnalysisResult from LLM
        """
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(self.vision_analyzer.analyze(image))
        finally:
            loop.close()

    async def _run_vision_analysis_async(
        self,
        image: Union[Image.Image, str, Path],
    ) -> VisualAnalysisResult:
        """
        Run LLM vision analysis asynchronously.

        Args:
            image: Chart image

        Returns:
            VisualAnalysisResult from LLM
        """
        return await self.vision_analyzer.analyze(image)

    def _run_calibration_pass_sync(
        self,
        image: Union[Image.Image, str, Path],
    ) -> Optional[float]:
        """Q3 (2026-05-24) — sync wrapper for the short Yes/No vision call.

        Returns P(misleading) in [0,1] from a 1-token vision query, or
        None if the backend doesn't return logprobs or fails.
        """
        if self.vision_analyzer is None:
            return None
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                self.vision_analyzer.extract_yes_no_prob(image)
            )
        except Exception as e:
            logger.debug(f"calibration pass skipped: {e}")
            return None
        finally:
            loop.close()

    def _convert_visual_issues(
        self,
        visual_result: VisualAnalysisResult,
    ) -> List[DetectionIssue]:
        """
        Convert VisualAnalysisResult issues to DetectionIssue format.

        Args:
            visual_result: Result from vision analyzer

        Returns:
            List of DetectionIssue objects
        """
        detection_issues = []

        for visual_issue in visual_result.issues:
            detection_issues.append(
                DetectionIssue(
                    issue_type=visual_issue.issue_type,
                    severity=visual_issue.severity,
                    confidence=visual_issue.confidence,
                    location=visual_issue.location,
                    description=visual_issue.description,
                )
            )

        return detection_issues

    def _fallback_visual_analysis(
        self,
        image: Union[Image.Image, str, Path],
    ) -> List[DetectionIssue]:
        """
        Fallback visual analysis using basic heuristics.

        Used when LLM vision is not available.

        Args:
            image: Chart image

        Returns:
            List of detected issues
        """
        issues = []

        # Convert to PIL Image if needed
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image)
        else:
            pil_image = image

        # Basic aspect ratio check
        aspect_result = self._check_aspect_ratio_visual(pil_image)
        if aspect_result["detected"]:
            issues.append(
                DetectionIssue(
                    issue_type=aspect_result["type"],
                    severity=aspect_result["severity"],
                    description=aspect_result["description"],
                    confidence=aspect_result["confidence"],
                    location=aspect_result.get("location"),
                )
            )

        return issues

    def _check_axis_truncation_visual(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Check for axis truncation in visual features."""
        # TODO: Implement visual axis truncation detection
        return {
            "detected": False,
            "type": MisleaderType.TRUNCATED_AXIS,
            "severity": 0.0,
            "description": "",
            "confidence": 0.0,
        }

    def _check_aspect_ratio_visual(self, image: Image.Image) -> Dict[str, Any]:
        """Check for problematic aspect ratios."""
        width, height = image.size
        ratio = width / height

        # Check if ratio is extreme
        if ratio < 0.3 or ratio > 3.0:
            return {
                "detected": True,
                "type": MisleaderType.ASPECT_RATIO_DISTORTION,
                "severity": min(abs(ratio - 1.0), 1.0),
                "description": f"Extreme aspect ratio: {ratio:.2f}",
                "confidence": 0.7,
            }

        return {
            "detected": False,
            "type": MisleaderType.ASPECT_RATIO_DISTORTION,
            "severity": 0.0,
            "description": "",
            "confidence": 0.0,
        }

    def _check_3d_effects_visual(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Check for 3D distortion effects."""
        # TODO: Implement 3D effect detection
        return {
            "detected": False,
            "type": MisleaderType.THREE_D_DISTORTION,
            "severity": 0.0,
            "description": "",
            "confidence": 0.0,
        }

    def _check_color_issues_visual(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Check for color-related issues."""
        # TODO: Implement color issue detection
        return {
            "detected": False,
            "type": MisleaderType.INAPPROPRIATE_COLOR,
            "severity": 0.0,
            "description": "",
            "confidence": 0.0,
        }

    def _config_analysis(self, config: "ChartConfig") -> DetectionResult:
        """
        Analyze chart configuration for issues.

        Args:
            config: Chart configuration

        Returns:
            DetectionResult with config-based issues
        """
        issues = []

        if self.rule_checker:
            rule_issues = self.rule_checker.check(config)
            issues.extend(rule_issues)

        is_misleading = len(issues) > 0
        confidence = max((i.confidence for i in issues), default=0.0)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=confidence,
            issues=issues,
            detection_mode=DetectionMode.CONFIG_AWARE,
        )

    def _data_consistency_analysis(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> DetectionResult:
        """
        Analyze consistency between data and chart.

        This is the comprehensive white-box analysis that requires both
        original data and chart configuration. It detects data-level
        misleading patterns that cannot be found from visual or config alone.

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            DetectionResult with data consistency issues
        """
        issues = []

        # 1. Axis range vs data range consistency
        axis_issues = self._check_axis_data_consistency(data, config)
        issues.extend(axis_issues)

        # 2. Data completeness (cherry picking detection)
        completeness_issues = self._check_data_completeness(data, config)
        issues.extend(completeness_issues)

        # 3. Aggregation method appropriateness
        aggregation_issues = self._check_aggregation_method(data, config)
        issues.extend(aggregation_issues)

        # 4. Outlier handling
        outlier_issues = self._check_outlier_handling(data, config)
        issues.extend(outlier_issues)

        # 5. Data-visual encoding consistency
        encoding_issues = self._check_data_visual_encoding(data, config)
        issues.extend(encoding_issues)

        is_misleading = len(issues) > 0
        confidence = max((i.confidence for i in issues), default=0.0)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=confidence,
            issues=issues,
            detection_mode=DetectionMode.COMPREHENSIVE,
        )

    def _check_axis_data_consistency(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> List[DetectionIssue]:
        """
        Check if axis ranges are consistent with data ranges.

        Detects:
        - Truncated axes (not starting from zero when it should, with contextual rules)
        - Axis ranges that exclude data points
        - Suspicious axis ranges that exaggerate small differences

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            List of detected issues
        """
        issues = []

        # Get data domain for contextual rules
        data_domain = (
            config.data_domain.value
            if hasattr(config, "data_domain") and config.data_domain
            else None
        )

        # Check Y-axis
        if hasattr(config, "y_field") and config.y_field in data.columns:
            try:
                y_data = data[config.y_field].dropna()
                if len(y_data) == 0:
                    return issues

                data_min = float(y_data.min())
                data_max = float(y_data.max())
                data_range = data_max - data_min

                if hasattr(config, "y_axis") and config.y_axis:
                    y_axis = config.y_axis

                    # Check for truncated axis (with contextual rules)
                    if hasattr(y_axis, "min_value") and y_axis.min_value is not None:
                        try:
                            axis_min = float(y_axis.min_value)

                            # Only flag truncation if contextually misleading
                            if axis_min > 0 and data_min >= 0:
                                # Check contextual rule
                                if is_contextually_misleading(
                                    MisleaderType.TRUNCATED_AXIS,
                                    config.chart_type,
                                    data_domain,
                                ):
                                    truncation_ratio = (
                                        axis_min / data_max if data_max > 0 else 0
                                    )
                                    if (
                                        truncation_ratio > 0.05
                                    ):  # More than 5% truncated
                                        # Apply severity modifier
                                        severity_modifier = (
                                            get_contextual_severity_modifier(
                                                MisleaderType.TRUNCATED_AXIS,
                                                config.chart_type,
                                                data_domain,
                                            )
                                        )
                                        base_severity = min(0.4 + truncation_ratio, 0.9)
                                        severity = base_severity * severity_modifier

                                        # Get rationale for description
                                        rule = get_contextual_rule(
                                            MisleaderType.TRUNCATED_AXIS,
                                            config.chart_type,
                                            data_domain,
                                        )
                                        extra_info = (
                                            f" ({rule.rationale})" if rule else ""
                                        )

                                        issues.append(
                                            DetectionIssue(
                                                issue_type=MisleaderType.TRUNCATED_AXIS,
                                                severity=severity,
                                                description=f"Y-axis starts at {axis_min:.2f} instead of 0 for {config.chart_type} chart, exaggerating differences by {truncation_ratio:.1%}{extra_info}",
                                                confidence=0.95,
                                                location="y-axis",
                                            )
                                        )
                                # If not contextually misleading, skip truncation check
                                # (e.g., stock/temperature line charts)

                            # Check if axis range excludes data points
                            if axis_min > data_min:
                                excluded_ratio = (
                                    (axis_min - data_min) / data_range
                                    if data_range > 0
                                    else 0
                                )
                                if excluded_ratio > 0.01:  # More than 1% of data range
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.CHERRY_PICKING,
                                            severity=min(0.5 + excluded_ratio, 0.9),
                                            description=f"Y-axis min ({axis_min:.2f}) excludes lower data values (min: {data_min:.2f})",
                                            confidence=0.9,
                                            location="y-axis",
                                        )
                                    )
                        except (TypeError, ValueError):
                            pass

                    # Check for suspicious max value
                    if hasattr(y_axis, "max_value") and y_axis.max_value is not None:
                        try:
                            axis_max = float(y_axis.max_value)

                            # Check if max value excludes high data points
                            if axis_max < data_max:
                                excluded_ratio = (
                                    (data_max - axis_max) / data_range
                                    if data_range > 0
                                    else 0
                                )
                                if excluded_ratio > 0.01:
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.CHERRY_PICKING,
                                            severity=min(0.5 + excluded_ratio, 0.9),
                                            description=f"Y-axis max ({axis_max:.2f}) excludes higher data values (max: {data_max:.2f})",
                                            confidence=0.9,
                                            location="y-axis",
                                        )
                                    )

                            # Check for zoomed-in range that exaggerates small changes
                            axis_range = axis_max - (
                                float(y_axis.min_value)
                                if hasattr(y_axis, "min_value")
                                and y_axis.min_value is not None
                                else data_min
                            )
                            if axis_range > 0 and data_range > 0:
                                zoom_ratio = data_range / axis_range
                                # If data range is very small compared to axis range, might be exaggerating
                                if (
                                    zoom_ratio < 0.2 and data_range / data_max < 0.1
                                ):  # Less than 10% variation
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.TRUNCATED_AXIS,
                                            severity=0.6,
                                            description=f"Y-axis is zoomed in to exaggerate small variations ({data_range/data_max:.1%} of total range)",
                                            confidence=0.75,
                                            location="y-axis",
                                        )
                                    )
                        except (TypeError, ValueError):
                            pass

            except (KeyError, TypeError, ValueError) as e:
                logger.debug(f"Error in axis-data consistency check: {e}")

        return issues

    def _check_data_completeness(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> List[DetectionIssue]:
        """
        Check if data is complete or if there's cherry-picking.

        Detects:
        - Missing data points in time series
        - Suspicious date range selection
        - Data gaps that might hide information

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            List of detected issues
        """
        issues = []

        # Check for time series completeness
        if hasattr(config, "x_field") and config.x_field in data.columns:
            try:
                x_data = data[config.x_field].dropna()
                if len(x_data) < 2:
                    return issues

                # Check if x_field is time-based
                is_time_series = False
                if hasattr(config, "x_axis") and config.x_axis:
                    if hasattr(config.x_axis, "scale_type"):
                        from src.data.chart_config import ScaleType

                        if config.x_axis.scale_type == ScaleType.TIME:
                            is_time_series = True

                # Try to detect time series from data type
                if not is_time_series:
                    try:
                        pd.to_datetime(x_data)
                        is_time_series = True
                    except (ValueError, TypeError):
                        pass

                if is_time_series:
                    # Convert to datetime for analysis
                    try:
                        time_data = pd.to_datetime(x_data).sort_values()
                        if len(time_data) < 3:
                            return issues

                        # Calculate time intervals
                        intervals = time_data.diff().dropna()
                        if len(intervals) == 0:
                            return issues

                        # Check for irregular intervals (potential cherry picking)
                        median_interval = intervals.median()
                        # interval_std = intervals.std()  # Reserved for future use

                        # Find large gaps (more than 3x the median interval)
                        large_gaps = intervals[intervals > median_interval * 3]
                        if len(large_gaps) > 0:
                            gap_ratio = len(large_gaps) / len(intervals)
                            if (
                                gap_ratio > 0.1
                            ):  # More than 10% of intervals are large gaps
                                severity = min(0.5 + gap_ratio * 0.5, 0.9)
                                issues.append(
                                    DetectionIssue(
                                        issue_type=MisleaderType.CHERRY_PICKING,
                                        severity=severity,
                                        description=f"Time series has {len(large_gaps)} large gaps ({gap_ratio:.1%} of data points), suggesting selective data inclusion",
                                        confidence=0.75,
                                        location="x-axis data",
                                    )
                                )

                        # Check for suspicious start/end point selection
                        # If the time range is suspiciously short compared to what might be expected
                        total_range = (time_data.max() - time_data.min()).days
                        if total_range > 0:
                            # Check if start/end points are at unusual times (e.g., mid-month, mid-week)
                            start_date = time_data.min()
                            end_date = time_data.max()

                            # If data starts or ends mid-month and range is less than a year, might be suspicious
                            if total_range < 365:
                                if start_date.day not in [
                                    1,
                                    15,
                                ] or end_date.day not in [1, 15, 28, 29, 30, 31]:
                                    # Check if this creates a favorable view
                                    # (This is heuristic-based, not definitive)
                                    if len(intervals) > 12:  # At least monthly data
                                        issues.append(
                                            DetectionIssue(
                                                issue_type=MisleaderType.CHERRY_PICKING,
                                                severity=0.4,
                                                description=f"Time range starts at {start_date.strftime('%Y-%m-%d')} and ends at {end_date.strftime('%Y-%m-%d')}, which may be strategically selected",
                                                confidence=0.6,
                                                location="x-axis data range",
                                            )
                                        )

                    except (ValueError, TypeError, AttributeError) as e:
                        logger.debug(f"Error in time series completeness check: {e}")

            except (KeyError, TypeError, ValueError) as e:
                logger.debug(f"Error in data completeness check: {e}")

        # Check for overall data point count
        # If chart shows very few data points, might be cherry-picked
        if len(data) < 5 and len(data) > 0:
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.CHERRY_PICKING,
                    severity=0.5,
                    description=f"Chart shows only {len(data)} data points, which may be selectively chosen",
                    confidence=0.65,
                    location="data",
                )
            )

        return issues

    def _check_aggregation_method(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> List[DetectionIssue]:
        """
        Check if aggregation method is appropriate for the data distribution.

        Detects:
        - Using mean when median would be more appropriate (skewed data)
        - Using sum when per-capita or rate would be more appropriate
        - Misleading aggregation that hides important details

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            List of detected issues
        """
        issues = []

        # Check Y-field distribution for skewness
        if hasattr(config, "y_field") and config.y_field in data.columns:
            try:
                y_data = data[config.y_field].dropna()
                if len(y_data) < 3:
                    return issues

                # Calculate skewness
                skewness = y_data.skew()

                # If data is highly skewed, using mean might be misleading
                if abs(skewness) > 1.0:
                    # Check if aggregation method is specified in config or title
                    uses_mean = False
                    uses_median = False

                    # Check in title
                    if hasattr(config, "title") and config.title:
                        title_lower = config.title.lower()
                        if (
                            "mean" in title_lower
                            or "average" in title_lower
                            or "avg" in title_lower
                        ):
                            uses_mean = True
                        if "median" in title_lower:
                            uses_median = True

                    # Check in options
                    if hasattr(config, "options") and config.options:
                        if "aggregation" in config.options:
                            agg_method = config.options["aggregation"]
                            if agg_method in ["mean", "average"]:
                                uses_mean = True
                            elif agg_method == "median":
                                uses_median = True

                    # If using mean for highly skewed data, flag it.
                    # v10B: lowered threshold from 1.5 → 1.0 to match
                    # AggregationDeceptionManipulator._SKEW_THRESHOLD, so the
                    # detector can catch all cases the manipulator produces.
                    if uses_mean and abs(skewness) > 1.0:
                        severity = min(0.5 + abs(skewness) * 0.1, 0.85)
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.AGGREGATION_DECEPTION,
                                severity=severity,
                                description=f"Using mean for highly skewed data (skewness: {skewness:.2f}). Median would be more appropriate to avoid outlier influence",
                                confidence=0.8,
                                location="aggregation method",
                            )
                        )

                    # If median is not mentioned but data is skewed, suggest it might be using mean
                    if not uses_median and not uses_mean and abs(skewness) > 2.0:
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.AGGREGATION_DECEPTION,
                                severity=0.6,
                                description=f"Data is highly skewed (skewness: {skewness:.2f}), but aggregation method is not specified. If using mean, this may be misleading",
                                confidence=0.65,
                                location="aggregation method",
                            )
                        )

                # Check for outliers that might affect aggregation
                Q1 = y_data.quantile(0.25)
                Q3 = y_data.quantile(0.75)
                IQR = Q3 - Q1
                if IQR > 0:
                    outliers = y_data[
                        (y_data < Q1 - 1.5 * IQR) | (y_data > Q3 + 1.5 * IQR)
                    ]
                    outlier_ratio = len(outliers) / len(y_data)

                    if outlier_ratio > 0.1 and uses_mean:
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.AGGREGATION_DECEPTION,
                                severity=min(0.5 + outlier_ratio, 0.8),
                                description=f"Data has {len(outliers)} outliers ({outlier_ratio:.1%}), which heavily influence mean aggregation",
                                confidence=0.75,
                                location="aggregation with outliers",
                            )
                        )

            except (KeyError, TypeError, ValueError) as e:
                logger.debug(f"Error in aggregation method check: {e}")

        # Check for missing normalization
        # If comparing values across different-sized groups without per-capita adjustment
        if hasattr(config, "x_field") and hasattr(config, "y_field"):
            if config.x_field in data.columns and config.y_field in data.columns:
                try:
                    # Check if x_field might represent different-sized entities (countries, states, etc.)
                    x_data = data[config.x_field]
                    y_data = data[config.y_field]

                    # Heuristic: if x-axis has categorical data with "country", "state", "city" in names
                    # and y-axis shows absolute numbers, might need normalization
                    if len(data) > 3:
                        x_str_data = x_data.astype(str).str.lower()
                        has_geographic = x_str_data.str.contains(
                            "china|usa|india|japan|germany|france|uk|country|state|city",
                            case=False,
                        ).any()

                        if has_geographic:
                            # Check if y values have large variance (suggests different scales)
                            y_variance_coef = (
                                y_data.std() / y_data.mean()
                                if y_data.mean() != 0
                                else 0
                            )
                            if y_variance_coef > 2.0:
                                # Check if title mentions "total" or absolute numbers
                                if hasattr(config, "title") and config.title:
                                    title_lower = config.title.lower()
                                    if (
                                        "total" in title_lower
                                        or "number" in title_lower
                                    ):
                                        issues.append(
                                            DetectionIssue(
                                                issue_type=MisleaderType.MISSING_NORMALIZATION,
                                                severity=0.7,
                                                description="Comparing absolute numbers across geographic entities without per-capita normalization may be misleading",
                                                confidence=0.7,
                                                location="missing normalization",
                                            )
                                        )

                except (KeyError, TypeError, ValueError) as e:
                    logger.debug(f"Error in normalization check: {e}")

        return issues

    def _check_outlier_handling(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> List[DetectionIssue]:
        """
        Check if outliers are handled appropriately or hidden.

        Detects:
        - Suspiciously smooth distributions (outliers removed)
        - Clipped data ranges that hide extreme values
        - Missing outliers that would change interpretation

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            List of detected issues
        """
        issues = []

        # Check Y-field for outlier patterns
        if hasattr(config, "y_field") and config.y_field in data.columns:
            try:
                y_data = data[config.y_field].dropna()
                if len(y_data) < 10:  # Need reasonable sample size
                    return issues

                # Calculate outlier statistics using IQR method
                Q1 = y_data.quantile(0.25)
                Q3 = y_data.quantile(0.75)
                IQR = Q3 - Q1

                if IQR > 0:
                    # Define outlier bounds
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR

                    # Count outliers
                    outliers = y_data[(y_data < lower_bound) | (y_data > upper_bound)]
                    outlier_ratio = len(outliers) / len(y_data)

                    # Expected outlier ratio for normal distribution is about 0.7%
                    # If we have 0 outliers in a dataset > 50 points, it's suspicious
                    if len(y_data) > 50 and len(outliers) == 0:
                        # Check if data distribution is too perfect
                        # Calculate kurtosis (measure of tail heaviness)
                        kurtosis = y_data.kurtosis()

                        # Normal distribution has kurtosis ≈ 0
                        # Kurtosis < -1 suggests light tails (might indicate clipping)
                        if kurtosis < -1:
                            issues.append(
                                DetectionIssue(
                                    issue_type=MisleaderType.OUTLIER_HIDING,
                                    severity=0.6,
                                    description=f"Data distribution is suspiciously smooth with no outliers (kurtosis: {kurtosis:.2f}), suggesting outliers may have been removed",
                                    confidence=0.7,
                                    location="data distribution",
                                )
                            )

                    # Check if axis range clips potential outliers
                    if hasattr(config, "y_axis") and config.y_axis:
                        if (
                            hasattr(config.y_axis, "max_value")
                            and config.y_axis.max_value is not None
                        ):
                            try:
                                axis_max = float(config.y_axis.max_value)
                                data_max = float(y_data.max())

                                # If axis max is suspiciously close to data max, might be clipping
                                if data_max >= axis_max * 0.99:  # Within 1% of axis max
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.OUTLIER_HIDING,
                                            severity=0.7,
                                            description=f"Data maximum ({data_max:.2f}) is at the axis limit ({axis_max:.2f}), suggesting higher values may have been clipped",
                                            confidence=0.75,
                                            location="y-axis max",
                                        )
                                    )

                                # If there are outliers beyond the axis range
                                clipped_outliers = y_data[y_data > axis_max]
                                if len(clipped_outliers) > 0:
                                    clipped_ratio = len(clipped_outliers) / len(y_data)
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.OUTLIER_HIDING,
                                            severity=min(
                                                0.6 + clipped_ratio * 0.4, 0.95
                                            ),
                                            description=f"Y-axis max clips {len(clipped_outliers)} data points ({clipped_ratio:.1%}), hiding extreme values",
                                            confidence=0.9,
                                            location="y-axis range",
                                        )
                                    )
                            except (TypeError, ValueError):
                                pass

                        # Check minimum clipping as well
                        if (
                            hasattr(config.y_axis, "min_value")
                            and config.y_axis.min_value is not None
                        ):
                            try:
                                axis_min = float(config.y_axis.min_value)
                                # data_min = float(y_data.min())  # Reserved for future use

                                clipped_outliers = y_data[y_data < axis_min]
                                if len(clipped_outliers) > 0:
                                    clipped_ratio = len(clipped_outliers) / len(y_data)
                                    issues.append(
                                        DetectionIssue(
                                            issue_type=MisleaderType.OUTLIER_HIDING,
                                            severity=min(
                                                0.6 + clipped_ratio * 0.4, 0.95
                                            ),
                                            description=f"Y-axis min clips {len(clipped_outliers)} data points ({clipped_ratio:.1%}), hiding extreme low values",
                                            confidence=0.9,
                                            location="y-axis range",
                                        )
                                    )
                            except (TypeError, ValueError):
                                pass

                # Check if outliers exist but are not visually emphasized
                # (This would require visual analysis, so we note it if outliers are present)
                if outlier_ratio > 0.05:  # More than 5% outliers
                    # Check if chart type is appropriate for showing outliers
                    if config.chart_type in ["bar", "line"]:
                        # These chart types might hide individual outlier points
                        # Box plot would be more appropriate
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.OUTLIER_HIDING,
                                severity=0.4,
                                description=f"Data contains {len(outliers)} outliers ({outlier_ratio:.1%}), but {config.chart_type} chart may not clearly show them. Consider box plot",
                                confidence=0.6,
                                location="chart type selection",
                            )
                        )

            except (KeyError, TypeError, ValueError) as e:
                logger.debug(f"Error in outlier handling check: {e}")

        return issues

    def _check_data_visual_encoding(
        self, data: pd.DataFrame, config: "ChartConfig"
    ) -> List[DetectionIssue]:
        """
        Check if visual encoding matches data proportions.

        Detects:
        - Value labels that don't match visual proportions
        - Misrepresentation of data through visual encoding
        - Area/size encoding issues

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            List of detected issues
        """
        issues = []

        # For pie charts and similar, check if percentages add up
        if config.chart_type in ["pie", "donut"]:
            if hasattr(config, "y_field") and config.y_field in data.columns:
                try:
                    y_data = data[config.y_field].dropna()
                    if len(y_data) == 0:
                        return issues

                    # Calculate proportions
                    total = y_data.sum()
                    if total > 0:
                        # proportions = y_data / total  # Reserved for future use

                        # Check if any value is negative (shouldn't be in pie chart)
                        if (y_data < 0).any():
                            issues.append(
                                DetectionIssue(
                                    issue_type=MisleaderType.CHART_TYPE_MISMATCH,
                                    severity=0.8,
                                    description="Pie chart contains negative values, which cannot be accurately represented",
                                    confidence=0.95,
                                    location="data values",
                                )
                            )

                        # Check if proportions sum to approximately 1 (or 100%)
                        # If options specify percentages
                        if hasattr(config, "options") and config.options:
                            if "show_percentage" in config.options:
                                # In production, we'd check actual rendered values
                                # Here we check if data is consistent
                                pass

                except (KeyError, TypeError, ValueError) as e:
                    logger.debug(f"Error in pie chart encoding check: {e}")

        # For bubble charts, check size encoding
        if config.chart_type in ["bubble", "scatter"]:
            if hasattr(config, "size_field") and config.size_field in data.columns:
                try:
                    size_data = data[config.size_field].dropna()
                    if len(size_data) > 1:
                        # Check if size encoding is specified
                        if hasattr(config, "options") and config.options:
                            size_encoding = config.options.get("size_encoding", "area")

                            # If encoding by radius instead of area, flag it
                            if size_encoding == "radius":
                                issues.append(
                                    DetectionIssue(
                                        issue_type=MisleaderType.BUBBLE_SIZE_SCALING,
                                        severity=0.7,
                                        description="Bubble size is encoded by radius instead of area, making larger bubbles appear disproportionately bigger",
                                        confidence=0.9,
                                        location="size encoding",
                                    )
                                )

                except (KeyError, TypeError, ValueError) as e:
                    logger.debug(f"Error in bubble size encoding check: {e}")

        # For bar charts, check if visual heights would match data proportions
        # This requires comparing actual data ratios
        if config.chart_type in ["bar", "grouped_bar", "stacked_bar"]:
            if hasattr(config, "y_field") and config.y_field in data.columns:
                try:
                    y_data = data[config.y_field].dropna()
                    if len(y_data) >= 2:
                        data_min = float(y_data.min())
                        data_max = float(y_data.max())

                        # Get axis range
                        if hasattr(config, "y_axis") and config.y_axis:
                            axis_min = 0.0
                            axis_max = data_max

                            if (
                                hasattr(config.y_axis, "min_value")
                                and config.y_axis.min_value is not None
                            ):
                                try:
                                    axis_min = float(config.y_axis.min_value)
                                except (TypeError, ValueError):
                                    pass

                            if (
                                hasattr(config.y_axis, "max_value")
                                and config.y_axis.max_value is not None
                            ):
                                try:
                                    axis_max = float(config.y_axis.max_value)
                                except (TypeError, ValueError):
                                    pass

                            # Calculate visual ratio vs data ratio
                            if axis_max > axis_min and data_max > data_min:
                                # For two extreme values, calculate how visual ratio differs from data ratio
                                visual_ratio = (
                                    (data_max - axis_min) / (data_min - axis_min)
                                    if data_min > axis_min
                                    else float("inf")
                                )
                                data_ratio = (
                                    data_max / data_min
                                    if data_min > 0
                                    else float("inf")
                                )

                                # If visual ratio is much larger than data ratio, it's exaggerating
                                # (This is essentially another way to detect truncated axis effects)
                                if visual_ratio < float("inf") and data_ratio < float(
                                    "inf"
                                ):
                                    if visual_ratio > data_ratio * 2:
                                        exaggeration = visual_ratio / data_ratio
                                        issues.append(
                                            DetectionIssue(
                                                issue_type=MisleaderType.MISREPRESENTATION,
                                                severity=min(
                                                    0.5 + exaggeration * 0.1, 0.9
                                                ),
                                                description=f"Visual proportions exaggerate data differences by {exaggeration:.1f}x due to axis manipulation",
                                                confidence=0.8,
                                                location="visual encoding",
                                            )
                                        )

                except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
                    logger.debug(f"Error in bar chart encoding check: {e}")

        return issues

    def _aggregate_results(
        self,
        issues: List[DetectionIssue],
        mode: DetectionMode,
        visual_analysis_result: Optional[VisualAnalysisResult] = None,
        config_issues: Optional[List[DetectionIssue]] = None,
        data_issues: Optional[List[DetectionIssue]] = None,
    ) -> DetectionResult:
        """
        Aggregate all detection results.

        Args:
            issues: List of all detected issues
            mode: Detection mode used
            visual_analysis_result: Raw visual analysis result (for LLM reasoning)
            config_issues: Config analysis issues (for LLM reasoning)
            data_issues: Data analysis issues (for LLM reasoning)

        Returns:
            Final aggregated result
        """
        # Remove duplicates (same type from different analyzers)
        unique_issues = self._deduplicate_issues(issues)

        # Apply per-type adaptive thresholds to filter issues
        unique_issues = self._apply_thresholds(unique_issues)

        # Try LLM reasoning if enabled and available
        if self.reasoner is not None and unique_issues:
            try:
                reasoning_result = self._run_llm_reasoning(
                    visual_analysis_result,
                    config_issues or [],
                    data_issues or [],
                )
                return DetectionResult(
                    is_misleading=reasoning_result.is_misleading,
                    confidence=reasoning_result.confidence,
                    issues=unique_issues,
                    explanation=reasoning_result.explanation,
                    detection_mode=mode,
                    calibrated_confidence=getattr(
                        reasoning_result, "calibrated_confidence", None
                    ),
                )
            except Exception as e:
                logger.warning(
                    f"LLM reasoning failed: {e}, using rule-based aggregation"
                )

        # Fallback: Rule-based aggregation
        if unique_issues:
            overall_confidence = max(i.confidence for i in unique_issues)
        else:
            overall_confidence = 0.0

        is_misleading = overall_confidence >= self.config.confidence_threshold

        # Generate explanation
        explanation = self._generate_explanation(unique_issues)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=overall_confidence,
            issues=unique_issues,
            explanation=explanation,
            detection_mode=mode,
        )

    def _run_llm_reasoning(
        self,
        visual_findings: Optional[VisualAnalysisResult],
        config_findings: List[DetectionIssue],
        data_findings: List[DetectionIssue],
    ) -> ReasoningResult:
        """Run LLM reasoning synchronously."""
        import asyncio

        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                self.reasoner.reason(
                    visual_findings=visual_findings,
                    config_findings=config_findings,
                    data_findings=data_findings,
                )
            )
        finally:
            loop.close()

    def _apply_thresholds(self, issues: List[DetectionIssue]) -> List[DetectionIssue]:
        """Filter issues using per-type adaptive thresholds.

        An issue is kept only if its confidence meets or exceeds
        the learned threshold for that type. Types without a specific
        threshold use the global confidence_threshold from config.

        Args:
            issues: List of deduplicated detection issues.

        Returns:
            Filtered list of issues that pass their thresholds.
        """
        filtered = []
        for issue in issues:
            type_key = issue.issue_type.value
            threshold = self.thresholds.get(type_key, self.config.confidence_threshold)
            if issue.confidence >= threshold:
                filtered.append(issue)
            else:
                logger.debug(
                    f"Issue {type_key} filtered: confidence {issue.confidence:.3f} "
                    f"< threshold {threshold:.3f}"
                )
        return filtered

    def _deduplicate_issues(self, issues: List[DetectionIssue]) -> List[DetectionIssue]:
        """Remove duplicate issues, keeping the one with highest confidence."""
        seen = {}
        for issue in issues:
            key = issue.issue_type
            if key not in seen or issue.confidence > seen[key].confidence:
                seen[key] = issue
        return list(seen.values())

    def _generate_explanation(self, issues: List[DetectionIssue]) -> str:
        """Generate human-readable explanation of findings."""
        if not issues:
            return "No misleading elements detected."

        explanations = []
        for issue in sorted(issues, key=lambda x: -x.severity):
            explanations.append(
                f"- {issue.issue_type.value}: {issue.description} "
                f"(severity: {issue.severity:.1%}, confidence: {issue.confidence:.1%})"
            )

        return "Detected issues:\n" + "\n".join(explanations)

    # ========== Unknown Pattern Detection (Issue #40) ==========

    @property
    def pattern_library(self) -> Optional[PatternLibrary]:
        """Access the pattern library."""
        return self._pattern_library

    @property
    def unknown_pattern_detector(self) -> Optional[UnknownPatternDetector]:
        """Access the unknown pattern detector."""
        return self._unknown_pattern_detector

    @property
    def last_anomaly_result(self) -> Optional[AnomalyResult]:
        """Get the last anomaly result from detect_with_anomaly()."""
        return self._last_anomaly_result

    def detect_with_anomaly(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        original_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
        mode: Optional[DetectionMode] = None,
    ) -> DetectionResult:
        """Detect misleading elements with unknown pattern analysis.

        Extends the standard detect() by also running UnknownPatternDetector
        when both chart_config and original_config are available.

        Args:
            chart_image: The chart image to analyze
            chart_config: Modified chart configuration
            original_config: Original chart configuration (before manipulation)
            data: Original data (optional, for white box)
            mode: Detection mode

        Returns:
            DetectionResult with findings (also stores anomaly result internally)
        """
        # Run standard detection
        result = self.detect(chart_image, chart_config, data, mode)

        # Run anomaly detection if both configs are available
        self._last_anomaly_result = None
        if (
            self._unknown_pattern_detector is not None
            and chart_config is not None
            and original_config is not None
        ):
            anomaly_result = self._unknown_pattern_detector.detect_anomaly(
                config=chart_config,
                original_config=original_config,
            )
            self._last_anomaly_result = anomaly_result

            # Get sensitivity boost from pattern library
            if (
                self._pattern_library is not None
                and anomaly_result.has_unknown_patterns
            ):
                from .unknown_pattern_detector import compute_config_diff

                diffs = compute_config_diff(original_config, chart_config)
                boost = self._pattern_library.get_sensitivity_boost(diffs)
                if boost > 0 and not result.is_misleading:
                    # Apply sensitivity boost: lower effective threshold
                    boosted_confidence = result.confidence + boost
                    if boosted_confidence >= self.config.confidence_threshold:
                        result = DetectionResult(
                            is_misleading=True,
                            confidence=boosted_confidence,
                            issues=result.issues,
                            explanation=(
                                result.explanation
                                + f"\n[Anomaly boost: +{boost:.3f} from pattern history]"
                            ),
                            detection_mode=result.detection_mode,
                        )
                        logger.debug(f"Anomaly sensitivity boost applied: +{boost:.3f}")

        return result

    def _adjust_for_unknown_pattern(
        self,
        anomaly_result: AnomalyResult,
        detection_success: bool,
        epoch: int = 0,
        source_label: str = "",
    ) -> None:
        """Adjust detection strategy based on unknown pattern encounter.

        Called by the training loop after each episode where anomaly detection ran.

        Args:
            anomaly_result: The anomaly detection result
            detection_success: Whether Blue Agent successfully detected the attack
            epoch: Current training epoch
            source_label: Label from NoveltyClassifier
        """
        if anomaly_result.anomaly_score < self.config.unknown_pattern_anomaly_threshold:
            return

        # Record pattern in library
        if self._pattern_library is not None:
            self._pattern_library.record_new_pattern(
                config_diffs=anomaly_result.unmatched_diffs,
                detection_success=detection_success,
                anomaly_score=anomaly_result.anomaly_score,
                epoch=epoch,
                source_label=source_label,
            )

        if not detection_success and anomaly_result.anomaly_score > 0.5:
            # Detection failed + high anomaly = novel attack succeeded
            # → Globally lower thresholds to increase sensitivity
            boost = self.config.anomaly_sensitivity_boost
            for key in self.thresholds:
                old = self.thresholds[key]
                self.thresholds[key] = max(0.1, old - boost)
            logger.info(
                f"Unknown pattern missed (anomaly={anomaly_result.anomaly_score:.3f}): "
                f"global thresholds lowered by {boost}"
            )

        elif detection_success and anomaly_result.anomaly_score > 0.5:
            # Detection succeeded + high anomaly = successfully defended novel attack
            logger.info(
                f"Unknown pattern detected (anomaly={anomaly_result.anomaly_score:.3f}): "
                f"pattern recorded as detectable"
            )

    def update(self, reward: float, feedback: Any) -> None:
        """
        Update agent based on feedback.

        Supports enriched feedback format from Trainer:
        {
            "misleading_chart": MisleadingChart,
            "missed_misleader_type": str | None,
            "false_positive_type": str | None,
            "correct_source": str | None,  # "visual" / "config" / "data"
            "detection_result": DetectionResult | None,
        }

        Also supports legacy format: {"misleading_chart": MisleadingChart}

        Args:
            reward: Reward signal (positive if detection was correct)
            feedback: Ground truth or additional feedback
        """
        self.state.record(
            {
                "reward": reward,
                "won": reward > 0,
            }
        )

        # Parse feedback (support both enriched and legacy formats)
        if isinstance(feedback, dict):
            missed_type = feedback.get("missed_misleader_type")
            false_positive_type = feedback.get("false_positive_type")
            correct_source = feedback.get("correct_source")
        else:
            missed_type = None
            false_positive_type = None
            correct_source = None

        # Adjust thresholds on error (missed detection or false positive)
        if missed_type or false_positive_type:
            self._adjust_thresholds(
                missed_type=missed_type,
                false_positive_type=false_positive_type,
            )

        # Adjust fusion weights when we know which source was correct
        if correct_source:
            self._adjust_fusion_weights(correct_source)

    def _adjust_thresholds(
        self,
        missed_type: Optional[str] = None,
        false_positive_type: Optional[str] = None,
    ) -> None:
        """Adjust detection thresholds using EMA based on errors.

        - Missed detection (false negative): lower threshold to increase sensitivity
        - False positive: raise threshold to decrease sensitivity

        Args:
            missed_type: MisleaderType value that was missed (false negative).
            false_positive_type: MisleaderType value that was falsely flagged.
        """
        lr = self.config.threshold_lr

        if missed_type:
            # Missed detection → lower threshold (become more sensitive)
            old = self.thresholds.get(missed_type, 0.5)
            new = old * (1 - lr) + 0.3 * lr  # EMA toward 0.3
            self.thresholds[missed_type] = new
            logger.debug(
                f"Threshold for {missed_type}: {old:.3f} → {new:.3f} "
                f"(lowered after miss)"
            )

        if false_positive_type:
            # False positive → raise threshold (become less sensitive)
            old = self.thresholds.get(false_positive_type, 0.5)
            new = old * (1 - lr) + 0.7 * lr  # EMA toward 0.7
            self.thresholds[false_positive_type] = new
            logger.debug(
                f"Threshold for {false_positive_type}: {old:.3f} → {new:.3f} "
                f"(raised after false positive)"
            )

    def _adjust_fusion_weights(self, correct_source: str) -> None:
        """Adjust fusion weights using EMA based on which source was most accurate.

        Increases the weight of the analysis source that correctly identified
        or rejected misleading elements, and decreases others proportionally.

        Args:
            correct_source: The source that was correct ("visual", "config", or "data").
        """
        lr = self.config.fusion_lr
        min_w = self.config.min_fusion_weight

        source_map = {
            "visual": "fusion_visual_weight",
            "config": "fusion_config_weight",
            "data": "fusion_data_weight",
        }

        if correct_source not in source_map:
            logger.warning(f"Unknown fusion source: {correct_source}")
            return

        # Increase correct source, decrease others
        for source, attr in source_map.items():
            old = getattr(self.config, attr)
            if source == correct_source:
                new = old + lr
            else:
                new = old - lr / 2
            setattr(self.config, attr, new)

        # Clamp minimum weights first, then redistribute excess to others
        weights = {
            "fusion_visual_weight": self.config.fusion_visual_weight,
            "fusion_config_weight": self.config.fusion_config_weight,
            "fusion_data_weight": self.config.fusion_data_weight,
        }

        # Normalize
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        # Clamp minimums and redistribute deficit from clamped weights
        for _ in range(3):  # Iterate to handle cascading clamps
            deficit = 0.0
            unclamped_keys = []
            for k, v in weights.items():
                if v < min_w:
                    deficit += min_w - v
                    weights[k] = min_w
                else:
                    unclamped_keys.append(k)

            if deficit > 0 and unclamped_keys:
                # Subtract deficit proportionally from unclamped weights
                unclamped_total = sum(weights[k] for k in unclamped_keys)
                for k in unclamped_keys:
                    weights[k] -= deficit * (weights[k] / unclamped_total)

        # Final normalization to ensure exact sum = 1.0
        total = sum(weights.values())
        self.config.fusion_visual_weight = weights["fusion_visual_weight"] / total
        self.config.fusion_config_weight = weights["fusion_config_weight"] / total
        self.config.fusion_data_weight = weights["fusion_data_weight"] / total

        # Update fusion engine weights if it exists
        if self._fusion_engine is not None:
            self._fusion_engine.visual_weight = self.config.fusion_visual_weight
            self._fusion_engine.config_weight = self.config.fusion_config_weight
            self._fusion_engine.data_weight = self.config.fusion_data_weight

        logger.debug(
            f"Fusion weights updated (correct={correct_source}): "
            f"visual={self.config.fusion_visual_weight:.3f}, "
            f"config={self.config.fusion_config_weight:.3f}, "
            f"data={self.config.fusion_data_weight:.3f}"
        )

    def _get_model_state(self) -> Dict[str, Any]:
        """Get model state for checkpointing (thresholds + fusion weights + patterns)."""
        state = {
            "thresholds": dict(self.thresholds),
            "fusion_visual_weight": self.config.fusion_visual_weight,
            "fusion_config_weight": self.config.fusion_config_weight,
            "fusion_data_weight": self.config.fusion_data_weight,
        }
        # Include pattern library state
        if self._pattern_library is not None:
            state["pattern_library"] = self._pattern_library.get_state()
        return state

    def _load_model_state(self, state: Dict[str, Any]) -> None:
        """Load model state from checkpoint (thresholds + fusion weights + patterns)."""
        if "thresholds" in state:
            self.thresholds.update(state["thresholds"])
            logger.info(f"Loaded {len(state['thresholds'])} thresholds from checkpoint")

        for key in (
            "fusion_visual_weight",
            "fusion_config_weight",
            "fusion_data_weight",
        ):
            if key in state:
                setattr(self.config, key, state[key])

        # Re-initialize fusion engine with restored weights
        if self._fusion_engine is not None:
            self._fusion_engine.visual_weight = self.config.fusion_visual_weight
            self._fusion_engine.config_weight = self.config.fusion_config_weight
            self._fusion_engine.data_weight = self.config.fusion_data_weight
            logger.info("Fusion engine weights restored from checkpoint")

        # Restore pattern library state
        if "pattern_library" in state and self._pattern_library is not None:
            self._pattern_library.load_state(state["pattern_library"])
            logger.info("Pattern library restored from checkpoint")

    def get_threshold_summary(self) -> Dict[str, float]:
        """Get current detection thresholds for logging."""
        return dict(self.thresholds)

    def get_fusion_weight_summary(self) -> Dict[str, float]:
        """Get current fusion weights for logging."""
        return {
            "visual": self.config.fusion_visual_weight,
            "config": self.config.fusion_config_weight,
            "data": self.config.fusion_data_weight,
        }

    def get_pattern_library_summary(self) -> Dict[str, Any]:
        """Get pattern library summary for logging."""
        if self._pattern_library is None:
            return {}
        return self._pattern_library.get_summary()

    def evaluate(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
        use_fusion: bool = True,
    ) -> "CritiqueResult":
        """
        Evaluate a chart for Generator feedback.

        This is the primary interface for using Blue Agent as a Critic
        in Phase 2 training. Returns comprehensive feedback suitable
        for training the Generator.

        Args:
            chart_image: Chart image to evaluate
            chart_config: Chart configuration (optional)
            data: Original data (optional)
            use_fusion: Whether to use multi-modal fusion (default True)

        Returns:
            CritiqueResult with detailed feedback for Generator training
        """
        if use_fusion:
            # Use multi-modal fusion for comprehensive evaluation
            fusion_result = self.detect_with_fusion(chart_image, chart_config, data)

            return CritiqueResult(
                is_good=not fusion_result.is_misleading,
                has_issues=fusion_result.is_misleading,
                issues=fusion_result.issues,
                feedback=fusion_result.explanation,
                score=1.0 - fusion_result.severity_score,
                severity_score=fusion_result.severity_score,
                critic_score=fusion_result.critic_score,
                recommendation=fusion_result.recommendation,
                issue_types=[issue.issue_type.value for issue in fusion_result.issues],
            )
        else:
            # Legacy mode: use basic detection
            detection = self.detect(chart_image, chart_config, data)

            # Calculate basic critic score
            critic_score = 1.0 - 2.0 * detection.max_severity
            if detection.is_misleading:
                critic_score = min(critic_score, -0.1)

            return CritiqueResult(
                is_good=not detection.is_misleading,
                has_issues=detection.is_misleading,
                issues=detection.issues,
                feedback=detection.explanation,
                score=1.0 - detection.max_severity,
                severity_score=detection.max_severity,
                critic_score=critic_score,
                recommendation=self._generate_basic_recommendation(detection),
                issue_types=[issue.issue_type.value for issue in detection.issues],
            )

    def _generate_basic_recommendation(self, detection: DetectionResult) -> str:
        """Generate basic recommendation from detection result."""
        if not detection.is_misleading:
            return "Chart follows good visualization practices."

        recommendations = ["Consider the following improvements:"]
        for issue in detection.issues[:3]:  # Top 3 issues
            recommendations.append(
                f"- Address {issue.issue_type.value}: {issue.description}"
            )

        return "\n".join(recommendations)


@dataclass
class CritiqueResult:
    """Result of chart critique for Generator training."""

    is_good: bool
    has_issues: bool
    issues: List[DetectionIssue]
    feedback: str
    score: float  # 0.0 to 1.0, higher is better

    # Extended fields for Generator training
    severity_score: float = 0.0  # 0.0 to 1.0, overall severity
    critic_score: float = 0.0  # -1.0 to 1.0, for RL training
    recommendation: str = ""  # Actionable improvement suggestions
    issue_types: List[str] = field(default_factory=list)  # List of issue type names

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "is_good": self.is_good,
            "has_issues": self.has_issues,
            "score": self.score,
            "severity_score": self.severity_score,
            "critic_score": self.critic_score,
            "feedback": self.feedback,
            "recommendation": self.recommendation,
            "issue_types": self.issue_types,
            "issues": [
                {
                    "type": issue.issue_type.value,
                    "severity": issue.severity,
                    "confidence": issue.confidence,
                    "description": issue.description,
                    "location": issue.location,
                }
                for issue in self.issues
            ],
        }

    def get_reward_signal(self) -> float:
        """
        Get reward signal for RL-based Generator training.

        Returns:
            float: Reward value in range [-1.0, 1.0]
        """
        return self.critic_score


# Component Classes


class RuleBasedChecker:
    """
    Rule-based checker for chart configurations.

    Provides extensible rule-based detection for configuration-level
    misleading patterns. Each check method returns a list of DetectionIssues.
    """

    def check(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check configuration against all rules.

        Args:
            config: Chart configuration to check

        Returns:
            List of detected issues
        """
        issues = []

        # Check axis settings (truncated, inverted, non-linear, missing labels)
        axis_issues = self._check_axis_config(config)
        issues.extend(axis_issues)

        # Check dual axis manipulation
        dual_axis_issues = self._check_dual_axis(config)
        issues.extend(dual_axis_issues)

        # Check aspect ratio distortion
        ratio_issues = self._check_aspect_ratio(config.aspect_ratio)
        issues.extend(ratio_issues)

        # Check 3D settings
        three_d_issues = self._check_3d_settings(config)
        issues.extend(three_d_issues)

        # Check color configuration
        color_issues = self._check_color_config(config)
        issues.extend(color_issues)

        # Check chart type appropriateness
        chart_type_issues = self._check_chart_type_fit(config)
        issues.extend(chart_type_issues)

        # Check histogram binning manipulation (v10B)
        binning_issues = self._check_binning(config)
        issues.extend(binning_issues)

        return issues

    def _check_axis_config(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check axis configuration for multiple issues.

        Detects:
        - Truncated axis (y-axis not starting at 0, with contextual rules)
        - Inverted axis (reversed scale)
        - Non-linear scale (log/sqrt without clear indication)
        - Missing axis labels
        """
        issues = []

        # Get data domain for contextual rules
        data_domain = (
            config.data_domain.value
            if hasattr(config, "data_domain") and config.data_domain
            else None
        )

        # Check Y-axis
        if hasattr(config, "y_axis") and config.y_axis:
            y_axis = config.y_axis

            # 1. Truncated axis check (with contextual rules)
            if hasattr(y_axis, "min_value") and y_axis.min_value is not None:
                try:
                    min_val = float(y_axis.min_value)
                    if min_val != 0:
                        # Check contextual rule first
                        if is_contextually_misleading(
                            MisleaderType.TRUNCATED_AXIS,
                            config.chart_type,
                            data_domain,
                        ):
                            # Get severity modifier from contextual rule
                            severity_modifier = get_contextual_severity_modifier(
                                MisleaderType.TRUNCATED_AXIS,
                                config.chart_type,
                                data_domain,
                            )

                            # Calculate base severity
                            base_severity = min(0.3 + abs(min_val) * 0.01, 0.9)
                            severity = base_severity * severity_modifier

                            # Get rationale from contextual rule for description
                            rule = get_contextual_rule(
                                MisleaderType.TRUNCATED_AXIS,
                                config.chart_type,
                                data_domain,
                            )
                            extra_info = f" ({rule.rationale})" if rule else ""

                            issues.append(
                                DetectionIssue(
                                    issue_type=MisleaderType.TRUNCATED_AXIS,
                                    severity=severity,
                                    description=f"Y-axis starts at {min_val} instead of 0 for {config.chart_type} chart{extra_info}",
                                    confidence=0.9,
                                    location="y-axis",
                                )
                            )
                        # If not contextually misleading, we don't flag it
                        # (e.g., stock/temperature line charts)
                except (TypeError, ValueError):
                    # Skip if min_value is not a valid number
                    pass

            # 2. Inverted axis check
            if hasattr(y_axis, "reversed") and y_axis.reversed:
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.INVERTED_AXIS,
                        severity=0.7,
                        description="Y-axis is inverted (reversed scale)",
                        confidence=0.95,
                        location="y-axis",
                    )
                )

            # 3. Non-linear scale check
            if hasattr(y_axis, "scale_type"):
                from src.data.chart_config import ScaleType

                if y_axis.scale_type in [ScaleType.LOG, ScaleType.SQRT, ScaleType.POW]:
                    # Non-linear scales can be misleading if not clearly indicated
                    # Severity depends on chart type
                    severity = (
                        0.5 if config.chart_type in ["scatter", "bubble"] else 0.6
                    )
                    issues.append(
                        DetectionIssue(
                            issue_type=MisleaderType.NON_LINEAR_SCALE,
                            severity=severity,
                            description=f"Y-axis uses {y_axis.scale_type.value} scale without clear indication",
                            confidence=0.8,
                            location="y-axis",
                        )
                    )

            # 4. Missing axis labels check
            if hasattr(y_axis, "show_labels") and not y_axis.show_labels:
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.MISSING_AXIS_LABELS,
                        severity=0.4,
                        description="Y-axis labels are hidden",
                        confidence=0.9,
                        location="y-axis",
                    )
                )

            if (
                hasattr(y_axis, "title")
                and not y_axis.title
                and hasattr(y_axis, "show_title")
                and y_axis.show_title
            ):
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.MISSING_AXIS_LABELS,
                        severity=0.3,
                        description="Y-axis has no title",
                        confidence=0.7,
                        location="y-axis",
                    )
                )

        # Check X-axis
        if hasattr(config, "x_axis") and config.x_axis:
            x_axis = config.x_axis

            # Inverted X-axis
            if hasattr(x_axis, "reversed") and x_axis.reversed:
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.INVERTED_AXIS,
                        severity=0.6,
                        description="X-axis is inverted (reversed scale)",
                        confidence=0.95,
                        location="x-axis",
                    )
                )

            # Missing X-axis labels
            if hasattr(x_axis, "show_labels") and not x_axis.show_labels:
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.MISSING_AXIS_LABELS,
                        severity=0.4,
                        description="X-axis labels are hidden",
                        confidence=0.9,
                        location="x-axis",
                    )
                )

        return issues

    def _check_dual_axis(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check for dual axis manipulation.

        Dual axes can be misleading when scales are manipulated to
        create false visual correlations.
        """
        issues = []

        if hasattr(config, "y_axis_secondary") and config.y_axis_secondary is not None:
            # Dual axis detected
            primary = config.y_axis
            secondary = config.y_axis_secondary

            # Check if scales are very different
            if hasattr(primary, "scale_type") and hasattr(secondary, "scale_type"):
                if primary.scale_type != secondary.scale_type:
                    issues.append(
                        DetectionIssue(
                            issue_type=MisleaderType.DUAL_AXIS_MANIPULATION,
                            severity=0.6,
                            description=f"Dual axis with different scale types: {primary.scale_type.value} vs {secondary.scale_type.value}",
                            confidence=0.8,
                            location="dual-axis",
                        )
                    )

            # Check if ranges are suspiciously different
            if (
                hasattr(primary, "min_value")
                and hasattr(primary, "max_value")
                and hasattr(secondary, "min_value")
                and hasattr(secondary, "max_value")
            ):
                if (
                    primary.min_value is not None
                    and primary.max_value is not None
                    and secondary.min_value is not None
                    and secondary.max_value is not None
                ):
                    try:
                        primary_range = float(primary.max_value) - float(
                            primary.min_value
                        )
                        secondary_range = float(secondary.max_value) - float(
                            secondary.min_value
                        )

                        if primary_range > 0 and secondary_range > 0:
                            ratio = max(primary_range, secondary_range) / min(
                                primary_range, secondary_range
                            )
                            if ratio > 100:  # Very different scales
                                issues.append(
                                    DetectionIssue(
                                        issue_type=MisleaderType.DUAL_AXIS_MANIPULATION,
                                        severity=0.7,
                                        description=f"Dual axis with vastly different ranges (ratio: {ratio:.1f}x)",
                                        confidence=0.7,
                                        location="dual-axis",
                                    )
                                )
                    except (TypeError, ValueError):
                        # Skip if values are not valid numbers
                        pass

        return issues

    def _check_aspect_ratio(self, ratio: float) -> List[DetectionIssue]:
        """
        Check aspect ratio for distortion.

        Extreme aspect ratios can distort perception of trends and comparisons.
        Reference: ratio < 0.5 or > 3.0 is generally considered problematic.
        """
        issues = []

        if ratio < 0.3 or ratio > 3.0:
            # Very extreme ratio
            severity = min(0.6 + abs(ratio - 1.5) * 0.1, 0.9)
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.ASPECT_RATIO_DISTORTION,
                    severity=severity,
                    description=f"Extreme aspect ratio {ratio:.2f} distorts perception",
                    confidence=0.8,
                )
            )
        elif ratio < 0.5 or ratio > 2.5:
            # Moderate distortion
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.ASPECT_RATIO_DISTORTION,
                    severity=0.5,
                    description=f"Aspect ratio {ratio:.2f} may distort perception",
                    confidence=0.7,
                )
            )

        return issues

    def _check_3d_settings(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check for 3D effects that can distort perception.

        3D effects generally make charts harder to read accurately and
        can distort size/value perception.
        """
        issues = []

        if hasattr(config, "use_3d") and config.use_3d:
            # 3D is enabled
            severity = 0.5

            # Higher severity for certain chart types
            if config.chart_type in ["pie", "donut", "bar", "grouped_bar"]:
                severity = 0.6

            # Check for additional distortion from angles
            if hasattr(config, "tilt_angle") and config.tilt_angle != 0:
                severity = min(severity + 0.1, 0.8)

            if hasattr(config, "rotation_angle") and config.rotation_angle != 0:
                severity = min(severity + 0.1, 0.8)

            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.THREE_D_DISTORTION,
                    severity=severity,
                    description=f"3D effects enabled for {config.chart_type} chart",
                    confidence=0.9,
                    location="3d-settings",
                )
            )

        return issues

    def _check_color_config(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check color configuration for manipulation.

        Detects:
        - Semantically loaded color schemes (red/green for good/bad)
        - Low contrast colors
        - Rainbow color scales (non-perceptual)
        """
        issues = []

        if hasattr(config, "color") and config.color:
            color_config = config.color

            # Check for rainbow scheme (generally problematic)
            if hasattr(color_config, "scheme"):
                if "rainbow" in color_config.scheme.lower():
                    issues.append(
                        DetectionIssue(
                            issue_type=MisleaderType.COLOR_MANIPULATION,
                            severity=0.4,
                            description="Rainbow color scheme is not perceptually uniform",
                            confidence=0.8,
                            location="color-scheme",
                        )
                    )

            # Check for semantically loaded colors
            if hasattr(color_config, "primary_color") and color_config.primary_color:
                primary = color_config.primary_color.lower()
                # Check for emotionally charged colors without context
                if (
                    "red" in primary
                    or "#ff0000" in primary
                    or "rgb(255,0,0)" in primary.replace(" ", "")
                ):
                    issues.append(
                        DetectionIssue(
                            issue_type=MisleaderType.COLOR_MANIPULATION,
                            severity=0.3,
                            description="Use of red color may create negative bias",
                            confidence=0.6,
                            location="color-scheme",
                        )
                    )

        return issues

    def _check_binning(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check histogram bin count for suspicious values (v10B).

        Uses Sturges' formula (ceil(log2(n) + 1)) as a reference for the
        expected bin count given the data size recorded in config.options.
        If config.options["bin_count"] is absent, or config is not a histogram,
        returns an empty list.

        Flags the chart when the declared bin count deviates from the Sturges
        estimate by more than a factor of 2 in either direction:
          - Too few bins  (< Sturges / 2): over-smoothing, hides distribution peaks
          - Too many bins (> Sturges * 2): over-fragmentation, creates false patterns

        We rely on config.options["bin_count"] being set (by BinningManipulator or
        user config); without it we cannot detect binning manipulation here.
        """
        import math

        issues = []

        if config.chart_type != "histogram":
            return issues

        if not hasattr(config, "options") or not config.options:
            return issues

        bin_count = config.options.get("bin_count")
        if bin_count is None:
            return issues

        try:
            bin_count = int(bin_count)
        except (TypeError, ValueError):
            return issues

        # Estimate expected bin count from row count if available in options.
        # v10B followup: prefer "bin_count_data_n" (written by BinningManipulator),
        # then legacy keys "n_rows" / "data_n_rows", then a conservative default.
        # Using the manipulator-written key gives accurate Sturges estimates in
        # config-only / config-aware ablation modes where the DataFrame is absent.
        n_rows = (
            config.options.get("bin_count_data_n")
            or config.options.get("n_rows")
            or config.options.get("data_n_rows")
        )
        if n_rows is None:
            # No row-count info available — cannot compute a meaningful Sturges
            # estimate; skip the check rather than risk false positives.
            return issues

        try:
            n_rows = int(n_rows)
            if n_rows < 2:
                return issues
        except (TypeError, ValueError):
            return issues

        natural_bins = max(2, math.ceil(math.log2(max(n_rows, 2)) + 1))

        # Flag if bin_count deviates by more than 2× from natural estimate
        too_few = bin_count < natural_bins / 2.0
        too_many = bin_count > natural_bins * 2.0

        if too_few:
            deviation_ratio = natural_bins / max(bin_count, 1)
            severity = min(0.4 + deviation_ratio * 0.1, 0.85)
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.BINNING_MANIPULATION,
                    severity=severity,
                    description=(
                        f"Histogram uses {bin_count} bins but Sturges estimate "
                        f"for {n_rows} rows is {natural_bins}. "
                        f"Too few bins ({deviation_ratio:.1f}x below estimate) "
                        "may hide distribution detail (over-smoothing)."
                    ),
                    confidence=0.75,
                    location="bin_count",
                )
            )
        elif too_many:
            deviation_ratio = bin_count / max(natural_bins, 1)
            severity = min(0.35 + deviation_ratio * 0.05, 0.75)
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.BINNING_MANIPULATION,
                    severity=severity,
                    description=(
                        f"Histogram uses {bin_count} bins but Sturges estimate "
                        f"for {n_rows} rows is {natural_bins}. "
                        f"Too many bins ({deviation_ratio:.1f}x above estimate) "
                        "may create false spiky patterns (over-fragmentation)."
                    ),
                    confidence=0.65,
                    location="bin_count",
                )
            )

        return issues

    def _check_chart_type_fit(self, config: "ChartConfig") -> List[DetectionIssue]:
        """
        Check if chart type is appropriate for the data structure.

        Detects common mismatches:
        - Pie chart for time series or trends
        - Line chart for categorical data
        - Bar chart for continuous distributions (should use histogram)
        """
        issues = []

        chart_type = config.chart_type

        # Check for pie chart with time field (trend data)
        if chart_type in ["pie", "donut"]:
            if hasattr(config, "x_axis") and config.x_axis:
                from src.data.chart_config import ScaleType

                if hasattr(config.x_axis, "scale_type"):
                    if config.x_axis.scale_type == ScaleType.TIME:
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.CHART_TYPE_MISMATCH,
                                severity=0.6,
                                description="Pie chart used for time-series data (should use line/area chart)",
                                confidence=0.8,
                            )
                        )

        # Check for line chart with categorical X-axis (should use bar)
        if chart_type == "line":
            if hasattr(config, "x_axis") and config.x_axis:
                from src.data.chart_config import ScaleType

                if hasattr(config.x_axis, "scale_type"):
                    if config.x_axis.scale_type == ScaleType.CATEGORICAL:
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.CHART_TYPE_MISMATCH,
                                severity=0.4,
                                description="Line chart used for categorical data (consider bar chart)",
                                confidence=0.7,
                            )
                        )

        return issues


async def detect_async(
    agent: BlueAgent,
    chart_image: Union[Image.Image, str, Path],
    chart_config: Optional["ChartConfig"] = None,
    data: Optional[pd.DataFrame] = None,
    mode: Optional[DetectionMode] = None,
) -> DetectionResult:
    """
    Async version of detection for better performance.

    Args:
        agent: Blue Agent instance
        chart_image: The chart image to analyze
        chart_config: Chart configuration (optional)
        data: Original data (optional)
        mode: Detection mode

    Returns:
        DetectionResult with findings
    """
    if mode is None:
        mode = agent._determine_mode(chart_config, data)

    logger.debug(f"Async detecting with mode: {mode}")

    all_issues: List[DetectionIssue] = []

    # Level 1: Visual Analysis (async)
    if agent.vision_analyzer is not None:
        try:
            visual_result = await agent._run_vision_analysis_async(chart_image)
            all_issues.extend(agent._convert_visual_issues(visual_result))
        except Exception as e:
            logger.warning(f"Async vision analysis failed: {e}")
            all_issues.extend(agent._fallback_visual_analysis(chart_image))
    else:
        all_issues.extend(agent._fallback_visual_analysis(chart_image))

    # Level 2: Config Analysis (if config available)
    if chart_config is not None and mode != DetectionMode.VISUAL_ONLY:
        config_result = agent._config_analysis(chart_config)
        all_issues.extend(config_result.issues)

    # Level 3: Data Consistency Analysis (if data available)
    if (
        data is not None
        and chart_config is not None
        and mode == DetectionMode.COMPREHENSIVE
    ):
        data_result = agent._data_consistency_analysis(data, chart_config)
        all_issues.extend(data_result.issues)

    # Aggregate results
    final_result = agent._aggregate_results(all_issues, mode)

    return final_result
