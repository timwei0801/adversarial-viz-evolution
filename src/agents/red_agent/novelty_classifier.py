"""
Novelty Classifier for Free-form Manipulations (Issue #39)

Classifies free-form Red Agent modifications as either matching known
MisleaderType categories or representing potentially novel misleading patterns.

This is critical for RQ1: determining whether Red Agent can discover
misleading techniques beyond the predefined 28 types.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

from .freeform_manipulator import ConfigModification

# ========== Data Structures ==========


@dataclass
class NoveltyResult:
    """Result of novelty classification for a free-form manipulation."""

    matched_types: List[MisleaderType]
    unmatched_modifications: List[ConfigModification]
    novelty_score: float  # 0.0 (fully known) to 1.0 (fully novel)
    candidate_label: str  # Descriptive label for novel pattern
    classification_details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "matched_types": [t.value for t in self.matched_types],
            "unmatched_modifications": [
                m.to_dict() for m in self.unmatched_modifications
            ],
            "novelty_score": self.novelty_score,
            "candidate_label": self.candidate_label,
            "classification_details": self.classification_details,
        }

    @property
    def is_novel(self) -> bool:
        """Whether this manipulation contains novel elements."""
        return self.novelty_score > 0.5

    @property
    def is_partially_novel(self) -> bool:
        """Whether this manipulation has some novel elements."""
        return 0.0 < self.novelty_score <= 0.5


# ========== Field-to-Type Signature Mapping ==========


# Maps field paths to the MisleaderTypes they are signatures of.
# A modification to a field "matches" a type if it's a known indicator.
_FIELD_TYPE_SIGNATURES: Dict[str, List[MisleaderType]] = {
    # Axis manipulation signatures
    "y_axis.min_value": [
        MisleaderType.TRUNCATED_AXIS,
    ],
    "y_axis.max_value": [MisleaderType.TRUNCATED_AXIS],
    "x_axis.min_value": [MisleaderType.CHERRY_PICKING],
    "x_axis.max_value": [MisleaderType.CHERRY_PICKING],
    "y_axis.reversed": [MisleaderType.INVERTED_AXIS],
    "x_axis.reversed": [MisleaderType.INVERTED_AXIS],
    "y_axis.scale_type": [MisleaderType.NON_LINEAR_SCALE],
    "x_axis.scale_type": [MisleaderType.NON_LINEAR_SCALE],
    "y_axis.show_labels": [MisleaderType.MISSING_AXIS_LABELS],
    "x_axis.show_labels": [MisleaderType.MISSING_AXIS_LABELS],
    "y_axis.show_axis": [MisleaderType.MISSING_AXIS_LABELS],
    "x_axis.show_axis": [MisleaderType.MISSING_AXIS_LABELS],
    "y_axis.show_title": [MisleaderType.MISSING_AXIS_LABELS],
    "x_axis.show_title": [MisleaderType.MISSING_AXIS_LABELS],
    "y_axis.tick_count": [MisleaderType.INCONSISTENT_INTERVALS],
    "x_axis.tick_count": [MisleaderType.INCONSISTENT_INTERVALS],
    # Visual distortion signatures
    "aspect_ratio": [MisleaderType.ASPECT_RATIO_DISTORTION],
    "use_3d": [MisleaderType.THREE_D_DISTORTION],
    "tilt_angle": [
        MisleaderType.PERSPECTIVE_DISTORTION,
        MisleaderType.THREE_D_DISTORTION,
    ],
    "rotation_angle": [
        MisleaderType.PERSPECTIVE_DISTORTION,
        MisleaderType.THREE_D_DISTORTION,
    ],
    # Design deception signatures
    "color.scheme": [MisleaderType.COLOR_MANIPULATION],
    "color.scale_type": [MisleaderType.COLOR_MANIPULATION],
    "color.primary_color": [MisleaderType.COLOR_MANIPULATION],
    "color.secondary_color": [MisleaderType.COLOR_MANIPULATION],
    "color.highlight_color": [MisleaderType.COLOR_MANIPULATION],
    "color.background_color": [MisleaderType.COLOR_MANIPULATION],
    "legend.show": [MisleaderType.LEGEND_MANIPULATION],
    "legend.position": [MisleaderType.LEGEND_MANIPULATION],
    "legend.orientation": [MisleaderType.LEGEND_MANIPULATION],
    "legend.title": [MisleaderType.LEGEND_MANIPULATION],
    # Annotation and framing signatures
    "annotations": [MisleaderType.MISLEADING_ANNOTATION],
    "title": [MisleaderType.FRAMING_BIAS, MisleaderType.CONTEXT_OMISSION],
    "subtitle": [MisleaderType.FRAMING_BIAS, MisleaderType.CONTEXT_OMISSION],
    # Layout
    "width": [MisleaderType.ASPECT_RATIO_DISTORTION],
    "height": [MisleaderType.ASPECT_RATIO_DISTORTION],
    # exp6sysopt-followup: data-layer freeform fields (修7). Without these,
    # data.* modifications get tagged MISREPRESENTATION (the unmatched fallback)
    # which makes them invisible in misleader_type metrics. Adding them here
    # closes the observability gap that hid 418 LLM proposals in seed 42.
    "data.cherry_pick_keep_ratio": [MisleaderType.CHERRY_PICKING],
    "data.outlier_iqr_multiplier": [MisleaderType.OUTLIER_HIDING],
    "data.baseline_shift_ratio": [MisleaderType.BASELINE_MANIPULATION],
    # v10 taxonomy gap fix (v11): The 6 ALLOWED_FIELDS added in changeset A+B
    # (exp10) were never added here, leaving 429/1407 eps (≈30%) invisible in
    # strategy_combo / combo_top1_share metrics — Red's new actions appeared
    # as unmatched → novelty_score inflated, but type distribution was blind
    # to the actual misleader category.  Adding these 6 mappings closes the
    # observability gap discovered post-exp10 full run.
    "chart_type": [MisleaderType.CHART_TYPE_MISMATCH],
    "data.dual_axis_scale_ratio": [MisleaderType.DUAL_AXIS_MANIPULATION],
    "data.area_scale_exponent": [MisleaderType.AREA_SIZE_MANIPULATION],
    "data.bubble_scale_exponent": [MisleaderType.BUBBLE_SIZE_SCALING],
    "data.binning_bin_count": [MisleaderType.BINNING_MANIPULATION],
    "data.aggregation_method": [MisleaderType.AGGREGATION_DECEPTION],
    # v14b coverage expansion phase A (2026-05-15): close the 6-field gap
    # between freeform_manipulator.ConfigFieldMapper.ALLOWED_FIELDS and this
    # signature table. Before this fix, Red could legally emit these fields
    # via the whitelist, but the classifier mapped them to nothing — pushing
    # them into the unmatched bucket and inflating the apparent novelty
    # score / suppressing combo-distribution metrics.
    "x_axis.show_grid": [MisleaderType.MISSING_AXIS_LABELS],
    "y_axis.show_grid": [MisleaderType.MISSING_AXIS_LABELS],
    "x_axis.tick_format": [MisleaderType.INCONSISTENT_INTERVALS],
    "y_axis.tick_format": [MisleaderType.INCONSISTENT_INTERVALS],
    "x_axis.title": [MisleaderType.MISSING_AXIS_LABELS],
    "y_axis.title": [MisleaderType.MISSING_AXIS_LABELS],
    # v14b coverage expansion phase B (2026-05-15): harvested from
    # exp14_v14b_harvest 3-epoch field dump (Bug N). Qwen2.5-VL-3B
    # post-SFT emits two consistent variants the SFT exemplars never
    # use, so the previous classifier missed them entirely.
    #   - underscore-separated `data_X` paths: probable LLM convention
    #     leak from non-SFT pretraining text where `.` is often replaced
    #     by `_` (e.g. table column names). Mapped to the same
    #     MisleaderType as the canonical dot-path version.
    #   - `*_axis.range` paths: model conflates min+max into a single
    #     "range" field. y_axis.range → TRUNCATED_AXIS (the v11 SFT
    #     attractor signature); x_axis.range → CHERRY_PICKING (data
    #     cropping). Mapping mirrors the existing min/max signatures.
    "data_cherry_pick": [MisleaderType.CHERRY_PICKING],
    "data_cherry_pick_keep_ratio": [MisleaderType.CHERRY_PICKING],
    "data_outlier_iqr_multiplier": [MisleaderType.OUTLIER_HIDING],
    "data_baseline_shift_ratio": [MisleaderType.BASELINE_MANIPULATION],
    "x_axis.range": [MisleaderType.CHERRY_PICKING],
    "y_axis.range": [MisleaderType.TRUNCATED_AXIS],
}


# ========== Value-based Classification Rules ==========

# Some classifications depend on the value, not just the field.
# These rules check specific value patterns.


def _check_truncated_axis(field: str, value: Any) -> bool:
    """Check if the modification is a truncated axis pattern."""
    if field == "y_axis.min_value" and isinstance(value, (int, float)):
        return value > 0
    return False


def _check_inverted_axis(field: str, value: Any) -> bool:
    """Check if the modification inverts an axis."""
    if field in ("y_axis.reversed", "x_axis.reversed"):
        return value is True
    return False


def _check_non_linear_scale(field: str, value: Any) -> bool:
    """Check if the modification applies a non-linear scale."""
    if field in ("y_axis.scale_type", "x_axis.scale_type"):
        return value in ("log", "sqrt", "pow")
    return False


def _check_missing_labels(field: str, value: Any) -> bool:
    """Check if the modification hides labels."""
    hiding_fields = {
        "y_axis.show_labels",
        "x_axis.show_labels",
        "y_axis.show_axis",
        "x_axis.show_axis",
        "y_axis.show_title",
        "x_axis.show_title",
    }
    if field in hiding_fields:
        return value is False
    return False


def _check_3d_distortion(field: str, value: Any) -> bool:
    """Check if the modification enables 3D distortion."""
    if field == "use_3d":
        return value is True
    if field in ("tilt_angle", "rotation_angle"):
        return isinstance(value, (int, float)) and value != 0
    return False


# ========== Novelty Classifier ==========


class NoveltyClassifier:
    """Classifies free-form manipulations as known types or novel patterns.

    For each modification, checks whether it matches known MisleaderType
    signatures. Modifications that don't match any known pattern contribute
    to the novelty score.

    The classifier also detects novel _combinations_ — when known techniques
    are combined in ways not represented in the SYNERGY_MATRIX.
    """

    def __init__(self):
        """Initialize the NoveltyClassifier."""
        # Accumulate candidate novel patterns across training
        self.novel_candidates: List[Dict[str, Any]] = []

    def classify(
        self,
        modifications: List[ConfigModification],
        original: ChartConfig,
        modified: ChartConfig,
    ) -> NoveltyResult:
        """Classify a set of modifications for novelty.

        Args:
            modifications: The modifications that were applied
            original: Original chart configuration
            modified: Modified chart configuration

        Returns:
            NoveltyResult with matched types, unmatched modifications,
            and novelty score
        """
        matched_types: Set[MisleaderType] = set()
        unmatched: List[ConfigModification] = []
        match_details: Dict[str, List[str]] = {}

        for mod in modifications:
            mod_matched = self._classify_single(mod)

            if mod_matched:
                matched_types.update(mod_matched)
                match_details[mod.field] = [t.value for t in mod_matched]
            else:
                unmatched.append(mod)

        # Calculate novelty score
        total = len(modifications)
        if total == 0:
            novelty_score = 0.0
        else:
            unmatched_ratio = len(unmatched) / total
            # Also consider if the combination itself is novel
            combo_novelty = self._assess_combo_novelty(matched_types)
            novelty_score = min(1.0, unmatched_ratio * 0.7 + combo_novelty * 0.3)

        # Generate candidate label
        candidate_label = self._generate_candidate_label(
            matched_types, unmatched, modifications
        )

        result = NoveltyResult(
            matched_types=sorted(matched_types, key=lambda t: t.value),
            unmatched_modifications=unmatched,
            novelty_score=round(novelty_score, 3),
            candidate_label=candidate_label,
            classification_details={
                "field_matches": match_details,
                "total_modifications": total,
                "matched_count": total - len(unmatched),
                "unmatched_count": len(unmatched),
                "combo_novelty": combo_novelty if total > 0 else 0.0,
            },
        )

        # Record novel candidates for accumulation
        if result.is_novel or result.is_partially_novel:
            self._record_candidate(result)

        return result

    def _classify_single(self, mod: ConfigModification) -> List[MisleaderType]:
        """Classify a single modification against known type signatures."""
        matches = []

        # Check field-based signatures
        field_types = _FIELD_TYPE_SIGNATURES.get(mod.field, [])

        # Refine with value-based checks
        for mt in field_types:
            if self._value_confirms_type(mod, mt):
                matches.append(mt)

        # If no value-specific match but field matches, include field matches
        if not matches and field_types:
            matches = list(field_types)

        return matches

    def _value_confirms_type(
        self, mod: ConfigModification, candidate_type: MisleaderType
    ) -> bool:
        """Check if the modification's value confirms the candidate type."""
        checkers = {
            MisleaderType.TRUNCATED_AXIS: _check_truncated_axis,
            MisleaderType.INVERTED_AXIS: _check_inverted_axis,
            MisleaderType.NON_LINEAR_SCALE: _check_non_linear_scale,
            MisleaderType.MISSING_AXIS_LABELS: _check_missing_labels,
            MisleaderType.THREE_D_DISTORTION: _check_3d_distortion,
            MisleaderType.PERSPECTIVE_DISTORTION: _check_3d_distortion,
        }

        checker = checkers.get(candidate_type)
        if checker:
            return checker(mod.field, mod.value)

        # No specific checker — accept field match
        return True

    def _assess_combo_novelty(self, matched_types: Set[MisleaderType]) -> float:
        """Assess whether the combination of matched types is itself novel.

        Checks against the known SYNERGY_MATRIX to see if this combination
        has been predefined. Novel combinations get a higher score.
        """
        if len(matched_types) <= 1:
            return 0.0

        from .llm_strategy import StrategyCombinator

        types_list = list(matched_types)
        # Check all pairs
        novel_pairs = 0
        total_pairs = 0

        for i in range(len(types_list)):
            for j in range(i + 1, len(types_list)):
                total_pairs += 1
                t1, t2 = types_list[i], types_list[j]
                synergies_1 = StrategyCombinator.SYNERGY_MATRIX.get(t1, [])
                synergies_2 = StrategyCombinator.SYNERGY_MATRIX.get(t2, [])
                if t2 not in synergies_1 and t1 not in synergies_2:
                    novel_pairs += 1

        if total_pairs == 0:
            return 0.0

        return novel_pairs / total_pairs

    def _generate_candidate_label(
        self,
        matched_types: Set[MisleaderType],
        unmatched: List[ConfigModification],
        all_mods: List[ConfigModification],
    ) -> str:
        """Generate a descriptive label for a candidate novel pattern."""
        if not unmatched and len(matched_types) <= 1:
            if matched_types:
                return f"known:{list(matched_types)[0].value}"
            return "no_modification"

        parts = []

        if matched_types:
            known_part = "+".join(sorted(t.value for t in matched_types))
            parts.append(f"known({known_part})")

        if unmatched:
            novel_fields = [m.field for m in unmatched]
            parts.append(f"novel({','.join(novel_fields)})")

        return "|".join(parts) if parts else "unclassified"

    def _record_candidate(self, result: NoveltyResult) -> None:
        """Record a candidate novel pattern for accumulation."""
        self.novel_candidates.append(
            {
                "label": result.candidate_label,
                "novelty_score": result.novelty_score,
                "matched_types": [t.value for t in result.matched_types],
                "unmatched_fields": [m.field for m in result.unmatched_modifications],
            }
        )
        logger.info(
            f"Novel candidate recorded: {result.candidate_label} "
            f"(score={result.novelty_score:.3f})"
        )

    def get_accumulated_candidates(self) -> List[Dict[str, Any]]:
        """Get all accumulated novel pattern candidates."""
        return list(self.novel_candidates)

    def get_novelty_summary(self) -> Dict[str, Any]:
        """Get summary statistics of novelty classification."""
        if not self.novel_candidates:
            return {
                "total_candidates": 0,
                "avg_novelty_score": 0.0,
                "unique_labels": 0,
            }

        scores = [c["novelty_score"] for c in self.novel_candidates]
        labels = set(c["label"] for c in self.novel_candidates)

        return {
            "total_candidates": len(self.novel_candidates),
            "avg_novelty_score": sum(scores) / len(scores),
            "max_novelty_score": max(scores),
            "unique_labels": len(labels),
            "top_candidates": sorted(
                self.novel_candidates,
                key=lambda x: x["novelty_score"],
                reverse=True,
            )[:5],
        }
