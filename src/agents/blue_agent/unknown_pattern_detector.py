"""
Unknown Pattern Detector for Blue Agent (Issue #40)

Detects anomalous modifications that cannot be classified into known
MisleaderType categories. This is critical for the co-evolution loop:
when Red Agent uses freeform manipulation to create novel attacks,
Blue Agent needs to detect them even without predefined rules.

Key mechanism:
1. Config Diff: Recursively compare original vs modified ChartConfig
2. Pattern Matching: Check each diff against known MisleaderType signatures
3. Anomaly Scoring: Unmatched diffs contribute to anomaly score
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

# Reuse the field-to-type signature mapping from NoveltyClassifier
from src.agents.red_agent.novelty_classifier import _FIELD_TYPE_SIGNATURES
from src.data.chart_config import (
    AnnotationConfig,
    AxisConfig,
    ChartConfig,
    ColorConfig,
    LegendConfig,
    ScaleType,
)
from src.data.misleader_types import MisleaderType

# ========== Data Structures ==========


@dataclass
class ConfigDiff:
    """A single difference between two ChartConfig instances."""

    field_path: str  # Dot-separated path, e.g. "y_axis.min_value"
    original_value: Any
    modified_value: Any
    change_type: str = "modified"  # "modified", "added", "removed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_path": self.field_path,
            "original_value": _serialize_value(self.original_value),
            "modified_value": _serialize_value(self.modified_value),
            "change_type": self.change_type,
        }


@dataclass
class AnomalyResult:
    """Result of unknown pattern detection."""

    config_diffs: List[ConfigDiff]
    matched_patterns: Dict[str, List[MisleaderType]]  # field -> matched types
    unmatched_diffs: List[ConfigDiff]
    anomaly_score: float  # 0.0 (all known) to 1.0 (all unknown)
    detection_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_diffs": [d.to_dict() for d in self.config_diffs],
            "matched_patterns": {
                k: [t.value for t in v] for k, v in self.matched_patterns.items()
            },
            "unmatched_diffs": [d.to_dict() for d in self.unmatched_diffs],
            "anomaly_score": self.anomaly_score,
            "detection_hints": self.detection_hints,
        }

    @property
    def has_unknown_patterns(self) -> bool:
        """Whether there are unmatched (potentially novel) patterns."""
        return len(self.unmatched_diffs) > 0

    @property
    def num_total_diffs(self) -> int:
        return len(self.config_diffs)

    @property
    def num_unmatched(self) -> int:
        return len(self.unmatched_diffs)


# ========== Helper ==========


def _serialize_value(value: Any) -> Any:
    """Serialize a value for JSON-safe output."""
    if isinstance(value, ScaleType):
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    return value


# ========== Config Diff Engine ==========

# Fields to skip during diff (structural / non-manipulable)
_SKIP_FIELDS = {
    "chart_type",
    "x_field",
    "y_field",
    "color_field",
    "size_field",
    "label_field",
    "data_domain",
    "interactive",
    "tooltip",
    "zoom",
    "margin",
    "padding",
    "options",
}

# Fields in AxisConfig to skip
_SKIP_AXIS_FIELDS = {"field", "tick_values", "log_base"}


def compute_config_diff(
    original: ChartConfig,
    modified: ChartConfig,
) -> List[ConfigDiff]:
    """Recursively compare two ChartConfig instances and return differences.

    Only compares fields that are relevant to misleading detection
    (skips structural fields like chart_type, x_field, etc.).

    Args:
        original: The original chart configuration
        modified: The modified chart configuration

    Returns:
        List of ConfigDiff objects representing all differences
    """
    diffs: List[ConfigDiff] = []

    # Compare top-level simple fields
    _diff_top_level(original, modified, diffs)

    # Compare nested configs
    _diff_axis("x_axis", original.x_axis, modified.x_axis, diffs)
    _diff_axis("y_axis", original.y_axis, modified.y_axis, diffs)

    if original.y_axis_secondary or modified.y_axis_secondary:
        _diff_axis(
            "y_axis_secondary",
            original.y_axis_secondary or AxisConfig(),
            modified.y_axis_secondary or AxisConfig(),
            diffs,
        )

    _diff_color(original.color, modified.color, diffs)
    _diff_legend(original.legend, modified.legend, diffs)
    _diff_annotations(original.annotations, modified.annotations, diffs)

    return diffs


def _diff_top_level(
    original: ChartConfig,
    modified: ChartConfig,
    diffs: List[ConfigDiff],
) -> None:
    """Compare top-level simple fields."""
    top_fields = {
        "title": (original.title, modified.title),
        "subtitle": (original.subtitle, modified.subtitle),
        "width": (original.width, modified.width),
        "height": (original.height, modified.height),
        "aspect_ratio": (original.aspect_ratio, modified.aspect_ratio),
        "use_3d": (original.use_3d, modified.use_3d),
        "tilt_angle": (original.tilt_angle, modified.tilt_angle),
        "rotation_angle": (original.rotation_angle, modified.rotation_angle),
    }

    for field_name, (orig_val, mod_val) in top_fields.items():
        if orig_val != mod_val:
            diffs.append(
                ConfigDiff(
                    field_path=field_name,
                    original_value=orig_val,
                    modified_value=mod_val,
                )
            )


def _diff_axis(
    prefix: str,
    original: Optional[AxisConfig],
    modified: Optional[AxisConfig],
    diffs: List[ConfigDiff],
) -> None:
    """Compare two AxisConfig instances."""
    if original is None and modified is None:
        return

    orig = original or AxisConfig()
    mod = modified or AxisConfig()

    axis_fields = {
        "title": (orig.title, mod.title),
        "scale_type": (orig.scale_type, mod.scale_type),
        "min_value": (orig.min_value, mod.min_value),
        "max_value": (orig.max_value, mod.max_value),
        "reversed": (orig.reversed, mod.reversed),
        "tick_count": (orig.tick_count, mod.tick_count),
        "tick_format": (orig.tick_format, mod.tick_format),
        "show_axis": (orig.show_axis, mod.show_axis),
        "show_labels": (orig.show_labels, mod.show_labels),
        "show_grid": (orig.show_grid, mod.show_grid),
        "show_title": (orig.show_title, mod.show_title),
    }

    for field_name, (orig_val, mod_val) in axis_fields.items():
        if orig_val != mod_val:
            diffs.append(
                ConfigDiff(
                    field_path=f"{prefix}.{field_name}",
                    original_value=orig_val,
                    modified_value=mod_val,
                )
            )


def _diff_color(
    original: Optional[ColorConfig],
    modified: Optional[ColorConfig],
    diffs: List[ConfigDiff],
) -> None:
    """Compare two ColorConfig instances."""
    orig = original or ColorConfig()
    mod = modified or ColorConfig()

    color_fields = {
        "scheme": (orig.scheme, mod.scheme),
        "scale_type": (orig.scale_type, mod.scale_type),
        "primary_color": (orig.primary_color, mod.primary_color),
        "secondary_color": (orig.secondary_color, mod.secondary_color),
        "highlight_color": (orig.highlight_color, mod.highlight_color),
        "background_color": (orig.background_color, mod.background_color),
    }

    for field_name, (orig_val, mod_val) in color_fields.items():
        if orig_val != mod_val:
            diffs.append(
                ConfigDiff(
                    field_path=f"color.{field_name}",
                    original_value=orig_val,
                    modified_value=mod_val,
                )
            )


def _diff_legend(
    original: Optional[LegendConfig],
    modified: Optional[LegendConfig],
    diffs: List[ConfigDiff],
) -> None:
    """Compare two LegendConfig instances."""
    orig = original or LegendConfig()
    mod = modified or LegendConfig()

    legend_fields = {
        "show": (orig.show, mod.show),
        "position": (orig.position, mod.position),
        "orientation": (orig.orientation, mod.orientation),
        "title": (orig.title, mod.title),
    }

    for field_name, (orig_val, mod_val) in legend_fields.items():
        if orig_val != mod_val:
            diffs.append(
                ConfigDiff(
                    field_path=f"legend.{field_name}",
                    original_value=orig_val,
                    modified_value=mod_val,
                )
            )


def _diff_annotations(
    original: Optional[AnnotationConfig],
    modified: Optional[AnnotationConfig],
    diffs: List[ConfigDiff],
) -> None:
    """Compare two AnnotationConfig instances."""
    orig_anns = (original.annotations if original else []) or []
    mod_anns = (modified.annotations if modified else []) or []

    if len(mod_anns) > len(orig_anns):
        # New annotations added
        for ann in mod_anns[len(orig_anns) :]:
            diffs.append(
                ConfigDiff(
                    field_path="annotations",
                    original_value=None,
                    modified_value=ann,
                    change_type="added",
                )
            )


# ========== Unknown Pattern Detector ==========


class UnknownPatternDetector:
    """Detects modifications that cannot be classified into known MisleaderTypes.

    Works by:
    1. Computing config diff between original and modified ChartConfig
    2. Matching each diff against known MisleaderType signatures
    3. Flagging unmatched diffs as potential unknown patterns
    4. Computing an anomaly score based on the ratio of unmatched diffs
    """

    def __init__(self) -> None:
        """Initialize the UnknownPatternDetector."""
        # Cache of field-to-type mappings
        self._field_signatures = dict(_FIELD_TYPE_SIGNATURES)

    def detect_anomaly(
        self,
        config: ChartConfig,
        original_config: ChartConfig,
    ) -> AnomalyResult:
        """Detect anomalous (potentially novel) modifications.

        Args:
            config: The modified chart configuration
            original_config: The original chart configuration

        Returns:
            AnomalyResult with diffs, matched/unmatched patterns, and anomaly score
        """
        # Step 1: Compute config diff
        config_diffs = compute_config_diff(original_config, config)

        if not config_diffs:
            return AnomalyResult(
                config_diffs=[],
                matched_patterns={},
                unmatched_diffs=[],
                anomaly_score=0.0,
            )

        # Step 2: Match each diff against known patterns
        matched_patterns: Dict[str, List[MisleaderType]] = {}
        unmatched_diffs: List[ConfigDiff] = []

        for diff in config_diffs:
            matched_types = self._match_diff(diff)
            if matched_types:
                matched_patterns[diff.field_path] = matched_types
            else:
                unmatched_diffs.append(diff)

        # Step 3: Compute anomaly score
        total = len(config_diffs)
        unmatched_ratio = len(unmatched_diffs) / total
        # Weight: unmatched ratio is primary signal, magnitude of changes is secondary
        magnitude_factor = self._compute_magnitude_factor(unmatched_diffs)
        anomaly_score = min(1.0, unmatched_ratio * 0.7 + magnitude_factor * 0.3)

        # Step 4: Generate detection hints
        hints = self._generate_hints(unmatched_diffs, matched_patterns)

        result = AnomalyResult(
            config_diffs=config_diffs,
            matched_patterns=matched_patterns,
            unmatched_diffs=unmatched_diffs,
            anomaly_score=round(anomaly_score, 3),
            detection_hints=hints,
        )

        if result.has_unknown_patterns:
            logger.info(
                f"Anomaly detected: {result.num_unmatched}/{result.num_total_diffs} "
                f"unmatched diffs, score={result.anomaly_score:.3f}"
            )

        return result

    def _match_diff(self, diff: ConfigDiff) -> List[MisleaderType]:
        """Match a single config diff against known MisleaderType signatures.

        Args:
            diff: A config difference to classify

        Returns:
            List of matching MisleaderTypes, empty if no match
        """
        return list(self._field_signatures.get(diff.field_path, []))

    def _compute_magnitude_factor(self, unmatched_diffs: List[ConfigDiff]) -> float:
        """Compute a magnitude factor for unmatched diffs.

        Larger changes (e.g., extreme aspect ratio) get higher scores.
        """
        if not unmatched_diffs:
            return 0.0

        magnitudes = []
        for diff in unmatched_diffs:
            mag = self._estimate_change_magnitude(diff)
            magnitudes.append(mag)

        return min(1.0, sum(magnitudes) / len(magnitudes))

    def _estimate_change_magnitude(self, diff: ConfigDiff) -> float:
        """Estimate the magnitude of a single change (0.0 to 1.0)."""
        orig = diff.original_value
        mod = diff.modified_value

        # Numeric change: relative magnitude
        if isinstance(orig, (int, float)) and isinstance(mod, (int, float)):
            if orig == 0:
                return min(1.0, abs(mod) / 100.0)
            return min(1.0, abs(mod - orig) / max(abs(orig), 1.0))

        # Boolean flip
        if isinstance(orig, bool) and isinstance(mod, bool):
            return 1.0 if orig != mod else 0.0

        # String change
        if isinstance(orig, str) and isinstance(mod, str):
            return 0.5 if orig != mod else 0.0

        # New annotation added
        if diff.change_type == "added":
            return 0.5

        # Default: moderate change
        return 0.3

    def _generate_hints(
        self,
        unmatched_diffs: List[ConfigDiff],
        matched_patterns: Dict[str, List[MisleaderType]],
    ) -> List[str]:
        """Generate detection hints based on analysis results."""
        hints = []

        for diff in unmatched_diffs:
            hint = (
                f"Unknown modification: {diff.field_path} changed from "
                f"{diff.original_value} to {diff.modified_value}"
            )
            hints.append(hint)

        # Check for suspicious combinations
        if matched_patterns and unmatched_diffs:
            matched_types = set()
            for types in matched_patterns.values():
                matched_types.update(types)
            hints.append(
                f"Mixed pattern: {len(matched_patterns)} known + "
                f"{len(unmatched_diffs)} unknown modifications "
                f"(known types: {', '.join(t.value for t in matched_types)})"
            )

        return hints
