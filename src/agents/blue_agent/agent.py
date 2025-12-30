"""
Blue Agent Implementation

The Blue Agent detects misleading visualizations using a multi-modal approach:
1. Visual Analysis: Analyze the chart image
2. Config Analysis: Analyze chart parameters
3. Data Analysis: Compare with original data
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import pandas as pd
from loguru import logger
from PIL import Image

from src.data.misleader_types import MisleaderType

from ..base import AgentConfig, BaseAgent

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

    # Vision model settings
    vision_model: str = "gpt-4-vision-preview"
    use_local_vision: bool = False
    local_vision_model: str = "qwen-vl-chat"

    # Rule-based checker settings
    enable_rule_checker: bool = True

    # LLM reasoning settings
    enable_llm_reasoning: bool = True


class BlueAgent(BaseAgent):
    """
    Blue Agent: Detects misleading visualizations.

    Uses a multi-modal approach combining:
    1. Rule-based checking
    2. Visual analysis (using vision models)
    3. LLM reasoning
    """

    def __init__(self, config: Optional[BlueAgentConfig] = None):
        """
        Initialize Blue Agent.

        Args:
            config: Agent configuration
        """
        if config is None:
            config = BlueAgentConfig()

        super().__init__(config)

        self.config: BlueAgentConfig = config

        # Initialize components
        self.rule_checker = RuleBasedChecker() if config.enable_rule_checker else None
        self.vision_analyzer = VisionAnalyzer(
            model=config.vision_model, use_local=config.use_local_vision
        )
        self.llm_reasoner = (
            LLMReasoner(model=config.llm_model) if config.enable_llm_reasoning else None
        )

        # Detection thresholds (can be updated during training)
        self.thresholds = {
            "truncated_axis": 0.5,
            "aspect_ratio": 0.6,
            "3d_distortion": 0.5,
            "inverted_axis": 0.7,
            "inappropriate_color": 0.6,
        }

        logger.info(f"Blue Agent initialized with mode: {config.default_mode}")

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

        # Level 1: Visual Analysis (always performed)
        visual_result = self._visual_analysis(chart_image)
        all_issues.extend(visual_result.issues)

        # Level 2: Config Analysis (if config available)
        if chart_config is not None and mode != DetectionMode.VISUAL_ONLY:
            config_result = self._config_analysis(chart_config)
            all_issues.extend(config_result.issues)

        # Level 3: Data Consistency Analysis (if data available)
        if (
            data is not None
            and chart_config is not None
            and mode == DetectionMode.COMPREHENSIVE
        ):
            data_result = self._data_consistency_analysis(data, chart_config)
            all_issues.extend(data_result.issues)

        # Aggregate and reason about all findings
        final_result = self._aggregate_results(all_issues, mode)

        return final_result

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

    def _visual_analysis(self, image: Image.Image) -> DetectionResult:
        """
        Analyze the chart image for visual issues.

        Args:
            image: Chart image

        Returns:
            DetectionResult with visual issues
        """
        issues = []

        # Use vision analyzer
        visual_features = self.vision_analyzer.analyze(image)

        # Check for common visual issues
        checks = {
            "axis_truncation": self._check_axis_truncation_visual(visual_features),
            "aspect_ratio": self._check_aspect_ratio_visual(image),
            "3d_effects": self._check_3d_effects_visual(visual_features),
            "color_issues": self._check_color_issues_visual(visual_features),
        }

        for _check_name, result in checks.items():
            if result["detected"]:
                issues.append(
                    DetectionIssue(
                        issue_type=result["type"],
                        severity=result["severity"],
                        description=result["description"],
                        confidence=result["confidence"],
                        location=result.get("location"),
                    )
                )

        is_misleading = len(issues) > 0
        confidence = max((i.confidence for i in issues), default=0.0)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=confidence,
            issues=issues,
            detection_mode=DetectionMode.VISUAL_ONLY,
        )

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

        Args:
            data: Original data
            config: Chart configuration

        Returns:
            DetectionResult with data consistency issues
        """
        issues = []

        # Check if data range matches axis settings
        if hasattr(config, "y_field") and config.y_field in data.columns:
            data_min = data[config.y_field].min()
            data_max = data[config.y_field].max()

            # Check for truncated axis
            if hasattr(config, "y_axis") and hasattr(config.y_axis, "min"):
                if config.y_axis.min > 0 and data_min >= 0:
                    # Axis is truncated
                    truncation_ratio = config.y_axis.min / data_max
                    if truncation_ratio > 0.1:  # More than 10% truncated
                        issues.append(
                            DetectionIssue(
                                issue_type=MisleaderType.TRUNCATED_AXIS,
                                severity=min(truncation_ratio * 2, 1.0),
                                description=f"Y-axis starts at {config.y_axis.min} instead of 0",
                                confidence=0.95,
                                location="y-axis",
                            )
                        )

        is_misleading = len(issues) > 0
        confidence = max((i.confidence for i in issues), default=0.0)

        return DetectionResult(
            is_misleading=is_misleading,
            confidence=confidence,
            issues=issues,
            detection_mode=DetectionMode.COMPREHENSIVE,
        )

    def _aggregate_results(
        self, issues: List[DetectionIssue], mode: DetectionMode
    ) -> DetectionResult:
        """
        Aggregate all detection results.

        Args:
            issues: List of all detected issues
            mode: Detection mode used

        Returns:
            Final aggregated result
        """
        # Remove duplicates (same type from different analyzers)
        unique_issues = self._deduplicate_issues(issues)

        # Calculate overall confidence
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

    def update(self, reward: float, feedback: Any) -> None:
        """
        Update agent based on feedback.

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

        if reward <= 0:
            # Failed to detect or false positive
            logger.debug("Adjusting detection thresholds")
            self._adjust_thresholds(feedback)

    def _adjust_thresholds(self, feedback: Any) -> None:
        """Adjust detection thresholds based on errors."""
        # TODO: Implement adaptive threshold adjustment
        pass

    def evaluate(
        self,
        chart_image: Image.Image,
        chart_config: Optional["ChartConfig"] = None,
        data: Optional[pd.DataFrame] = None,
    ) -> "CritiqueResult":
        """
        Evaluate a chart for Generator feedback.

        This is a wrapper around detect() that returns feedback
        suitable for training the Generator.

        Returns:
            CritiqueResult with detailed feedback
        """
        detection = self.detect(chart_image, chart_config, data)

        return CritiqueResult(
            is_good=not detection.is_misleading,
            has_issues=detection.is_misleading,
            issues=detection.issues,
            feedback=detection.explanation,
            score=1.0 - detection.max_severity,
        )


@dataclass
class CritiqueResult:
    """Result of chart critique for Generator training."""

    is_good: bool
    has_issues: bool
    issues: List[DetectionIssue]
    feedback: str
    score: float  # 0.0 to 1.0, higher is better


# Component Classes


class RuleBasedChecker:
    """Rule-based checker for chart configurations."""

    def check(self, config: "ChartConfig") -> List[DetectionIssue]:
        """Check configuration against rules."""
        issues = []

        # Check axis settings
        if hasattr(config, "y_axis"):
            axis_issues = self._check_axis(config.y_axis, config.chart_type)
            issues.extend(axis_issues)

        # Check aspect ratio
        if hasattr(config, "aspect_ratio"):
            ratio_issues = self._check_aspect_ratio(config.aspect_ratio)
            issues.extend(ratio_issues)

        return issues

    def _check_axis(self, axis_config: Any, chart_type: str) -> List[DetectionIssue]:
        """Check axis configuration."""
        issues = []

        # Check for truncated axis in bar charts
        if chart_type in ["bar", "area"]:
            if hasattr(axis_config, "min") and axis_config.min != 0:
                issues.append(
                    DetectionIssue(
                        issue_type=MisleaderType.TRUNCATED_AXIS,
                        severity=0.6,
                        description="Y-axis does not start at 0",
                        confidence=0.9,
                        location="y-axis",
                    )
                )

        return issues

    def _check_aspect_ratio(self, ratio: float) -> List[DetectionIssue]:
        """Check aspect ratio."""
        issues = []

        if ratio < 0.4 or ratio > 2.5:
            issues.append(
                DetectionIssue(
                    issue_type=MisleaderType.ASPECT_RATIO_DISTORTION,
                    severity=0.5,
                    description=f"Aspect ratio {ratio:.2f} may distort perception",
                    confidence=0.7,
                )
            )

        return issues


class VisionAnalyzer:
    """Vision-based analyzer for chart images."""

    def __init__(self, model: str, use_local: bool = False):
        self.model = model
        self.use_local = use_local
        self.client = None  # Initialize when needed

    def analyze(self, image: Image.Image) -> Dict[str, Any]:
        """
        Analyze chart image using vision model.

        Args:
            image: Chart image

        Returns:
            Dictionary of extracted features
        """
        # TODO: Implement vision model analysis
        # This would involve:
        # 1. Encoding the image
        # 2. Sending to vision model (GPT-4V or local)
        # 3. Parsing the response

        return {
            "has_3d": False,
            "axis_visible": True,
            "color_scheme": "unknown",
            "chart_type_detected": "unknown",
        }


class LLMReasoner:
    """LLM-based reasoner for final decision making."""

    def __init__(self, model: str):
        self.model = model
        self.client = None  # Initialize when needed

    def reason(
        self,
        visual_findings: Dict[str, Any],
        rule_findings: List[DetectionIssue],
        data_findings: List[DetectionIssue],
    ) -> str:
        """
        Use LLM to reason about all findings and generate explanation.

        Args:
            visual_findings: Findings from visual analysis
            rule_findings: Findings from rule checking
            data_findings: Findings from data consistency check

        Returns:
            Reasoned explanation
        """
        # TODO: Implement LLM reasoning
        return ""
