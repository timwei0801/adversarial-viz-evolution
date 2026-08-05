"""Red mixed-architecture pipeline (Step B of red-combo evolution).

The project's core deadlock: good labels require knowing the answer in advance,
which kills the adversarial game. The resolution is a **two-layer attack**:

* **Bottom layer — fixed functions.** *How* each misleading type is produced is
  a deterministic, known-correct transformation: the existing severity-based
  manipulators (``src/agents/red_agent/manipulators/``). Because we know which
  manipulator we invoked, the **label is guaranteed correct** and the chart is
  **guaranteed to actually exhibit that misleading** (validated in Step C).

* **Top layer — RL (Step D, NOT here).** The Red policy learns *which* misleaders
  to combine, at *what severity*, and *targeted to the input chart*. That RL is
  attached later; this module only wires the bottom layer so it is callable.

This module turns a Red *decision*::

    [(MisleaderType.TRUNCATED_AXIS, 0.8), (MisleaderType.FRAMING_BIAS, 0.5)]

into a **modified ChartConfig (+ possibly modified DataFrame) and a guaranteed
multi-label** aligned to the v25cls 28-head label space. An **applicability
gate** (each manipulator's own ``validate()``, with the input-relative-severity
oracle available as a cross-check) drops nonsensical combos (e.g. pie + truncated
axis) as *not-applicable* without generating them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from src.agents.red_agent.manipulators.registry import get_manipulator
from src.data.baseline_chart import normalize_chart_type
from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

# Canonical 28-label ordering the v25cls multi-label head emits. This MIRRORS
# ``MisleaderClassifierHead.TYPE_NAMES`` (both derive from the MisleaderType enum
# declaration order); computed here directly so the Red path stays torch-free.
# ``test_red_combo_pipeline`` asserts the two stay byte-identical.
TYPE_NAMES: List[str] = [t.value for t in MisleaderType]
_TYPE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(TYPE_NAMES)}


# ---------------------------------------------------------------------------
# Step C usable-manipulator action space (single source of truth)
# ---------------------------------------------------------------------------
# Manipulators the Step C validation matrix confirmed RENDER-EFFECTIVE +
# label-correct on >= 1 chart type. Originally 12 (see
# docs/analysis/2026-06-02-red-combo-stepABC-result.md); expanded to 20 on
# 2026-07-06 after renderer-gap fixes verified by the local synthetic matrix
# (docs/analysis/2026-07-06-combo-vocab-expansion-local.md). The remaining 2
# (3d_distortion, perspective_distortion) stay excluded — matplotlib 2D backend
# cannot render them. RE-CONFIRMED 2026-07-06 on the server's real Misviz pool
# (experiments/results/red_combo_stepC_matrix_realpool_vocab20.json): all 20
# usable, original 12 cell-identical (zero regression, 42 cells), +16 new cells
# (total 58). Only per-chart trim: color_manipulation dropped from scatter
# (CONFIG-ONLY on the real pool) — the type itself stays (usable bar/line/pie).
USABLE_COMBO_TYPES: List[str] = [
    # -- original 12 (unchanged) --
    "truncated_axis",
    "inverted_axis",
    "non_linear_scale",
    "aspect_ratio_distortion",
    "chart_type_mismatch",
    "cherry_picking",
    "outlier_hiding",
    "baseline_manipulation",
    "binning_manipulation",
    "aggregation_deception",
    "framing_bias",
    "misleading_annotation",
    # -- added 2026-07-06 (renderer-gap fixes) --
    "missing_axis_labels",
    "inconsistent_intervals",
    "color_manipulation",
    "dual_axis_manipulation",
    "area_size_manipulation",
    "bubble_size_scaling",
    "legend_manipulation",
    "misrepresentation",
]

# Per canonical chart-type, which of the 12 are usable+applicable there (from the
# Step C matrix's effective+label_ok cells). The manipulator's own validate()
# remains the runtime gate inside RedComboPipeline — this map just keeps Red's
# advertised vocabulary mostly-applicable so rollouts aren't wasted on combos the
# gate will reject. Chart types beyond the Misviz pool (area/histogram) included
# for completeness.
USABLE_MANIPULATORS_BY_CHART_TYPE: Dict[str, List[str]] = {
    "bar": [
        "truncated_axis",
        "inverted_axis",
        "non_linear_scale",
        "aspect_ratio_distortion",
        "chart_type_mismatch",
        "cherry_picking",
        "outlier_hiding",
        "baseline_manipulation",
        "aggregation_deception",
        "framing_bias",
        "misleading_annotation",
        # added 2026-07-06 (renderer-gap fixes; local synthetic matrix)
        "missing_axis_labels",
        "inconsistent_intervals",
        "color_manipulation",
        "dual_axis_manipulation",
        "misrepresentation",
    ],
    "line": [
        "truncated_axis",
        "inverted_axis",
        "non_linear_scale",
        "aspect_ratio_distortion",
        "chart_type_mismatch",
        "cherry_picking",
        "outlier_hiding",
        "baseline_manipulation",
        "aggregation_deception",
        "framing_bias",
        "misleading_annotation",
        # added 2026-07-06
        "missing_axis_labels",
        "inconsistent_intervals",
        "color_manipulation",
        "dual_axis_manipulation",
    ],
    "scatter": [
        "inverted_axis",
        "non_linear_scale",
        "aspect_ratio_distortion",
        "chart_type_mismatch",
        "cherry_picking",
        "framing_bias",
        "misleading_annotation",
        # added 2026-07-06; color_manipulation dropped from scatter on
        # 2026-07-06 real-pool re-check (GATE 1): CONFIG-ONLY there
        # (render_frac 0.0028 < threshold) — the type stays usable on
        # bar/line/pie, just not scatter. area_size/bubble confirmed usable.
        "missing_axis_labels",
        "area_size_manipulation",
        "bubble_size_scaling",
    ],
    "pie": [
        "chart_type_mismatch",
        "cherry_picking",
        "outlier_hiding",
        "aggregation_deception",
        "framing_bias",
        # added 2026-07-06
        "color_manipulation",
        "legend_manipulation",
    ],
    "area": [
        "truncated_axis",
        "inverted_axis",
        "non_linear_scale",
        "aspect_ratio_distortion",
        "baseline_manipulation",
        "misleading_annotation",
        # added 2026-07-06 (dual_axis theoretically applicable — confirm on
        # the server's real pool before adding; no 2-numeric-column area case
        # in the local synthetic tables)
        "inconsistent_intervals",
    ],
    "histogram": ["binning_manipulation"],
}


def usable_manipulators_for(chart_type: Optional[str]) -> List[str]:
    """Usable manipulator names for a (possibly Misviz-styled) chart type.

    Falls back to the union of the bar/line set for unknown types so Red still
    has a sensible vocabulary."""
    ct = normalize_chart_type(chart_type) or ""
    if ct in USABLE_MANIPULATORS_BY_CHART_TYPE:
        return list(USABLE_MANIPULATORS_BY_CHART_TYPE[ct])
    return list(USABLE_MANIPULATORS_BY_CHART_TYPE["bar"])


# ---------------------------------------------------------------------------
# Spec / result dataclasses
# ---------------------------------------------------------------------------

SpecLike = Union[
    "ComboSpec",
    Tuple[Union[MisleaderType, str], float],
    Tuple[Union[MisleaderType, str]],
]


@dataclass
class ComboSpec:
    """One element of a Red decision: which misleader, at what severity."""

    misleader_type: MisleaderType
    severity: float = 0.6

    @staticmethod
    def coerce(spec: SpecLike) -> "ComboSpec":
        if isinstance(spec, ComboSpec):
            return spec
        if isinstance(spec, (tuple, list)):
            mt = spec[0]
            sev = float(spec[1]) if len(spec) > 1 else 0.6
            return ComboSpec(misleader_type=_coerce_type(mt), severity=sev)
        return ComboSpec(misleader_type=_coerce_type(spec))


def _coerce_type(mt: Union[MisleaderType, str]) -> MisleaderType:
    if isinstance(mt, MisleaderType):
        return mt
    return MisleaderType(str(mt))


@dataclass
class AppliedManip:
    misleader_type: str
    severity_requested: float
    severity_applied: float
    success: bool
    mutated_data: bool
    description: str


@dataclass
class SkippedManip:
    misleader_type: str
    severity_requested: float
    reason: str  # not_applicable | manipulation_failed | no_manipulator | no_change


@dataclass
class ComboResult:
    chart_type: str
    baseline_config: ChartConfig
    modified_config: ChartConfig
    modified_data: pd.DataFrame
    data_mutated: bool
    applied: List[AppliedManip] = field(default_factory=list)
    skipped: List[SkippedManip] = field(default_factory=list)
    labels: List[str] = field(default_factory=list)  # multi-label (canonical .value)
    label_vector: List[float] = field(default_factory=list)  # 28-dim multi-hot
    oracle: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chart_type": self.chart_type,
            "labels": self.labels,
            "label_vector": self.label_vector,
            "data_mutated": self.data_mutated,
            "applied": [a.__dict__ for a in self.applied],
            "skipped": [s.__dict__ for s in self.skipped],
            "oracle": self.oracle,
            "modified_config": self.modified_config.to_dict(),
        }


def label_vector(labels: Sequence[str]) -> List[float]:
    """Multi-hot 28-dim vector aligned to the v25cls head's label ordering."""
    vec = [0.0] * len(TYPE_NAMES)
    for lab in labels:
        idx = _TYPE_INDEX.get(lab)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def _data_changed(before: pd.DataFrame, after: pd.DataFrame) -> bool:
    if after is before:
        return False
    if after.shape != before.shape:
        return True
    try:
        return not after.equals(before)
    except Exception:  # noqa: BLE001
        return True


# ---------------------------------------------------------------------------
# config-diff -> oracle modification adapter (shared with Step C)
# ---------------------------------------------------------------------------


def oracle_mods_from_manipulation(
    baseline_config: ChartConfig,
    final_config: ChartConfig,
    *,
    applied: Optional[List[Tuple[MisleaderType, Any]]] = None,
    orig_data: Optional[pd.DataFrame] = None,
    final_data: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:
    """Translate a manipulator's effect into the field-path ``modifications``
    the input-relative-severity oracle understands.

    Covers config-field attacks via a baseline->final diff, plus the data-layer
    manipulators' parameters read from their ``ManipulationResult.modified_values``
    (``applied`` is a list of ``(MisleaderType, ManipulationResult)``). Cosmetic
    attacks the oracle cannot grade (color/legend/annotation/framing/missing
    labels/visual-misrepresentation) are intentionally omitted.
    """
    mods: List[Dict[str, Any]] = []
    b, f = baseline_config, final_config

    by = b.y_axis
    fy = f.y_axis
    if fy is not None:
        b_min = by.min_value if by else None
        b_max = by.max_value if by else None
        if fy.min_value != b_min and fy.min_value is not None:
            mods.append({"field": "y_axis.min_value", "value": fy.min_value})
        if fy.max_value != b_max and fy.max_value is not None:
            mods.append({"field": "y_axis.max_value", "value": fy.max_value})
        if fy.scale_type and (by is None or fy.scale_type != by.scale_type):
            mods.append({"field": "y_axis.scale_type", "value": fy.scale_type.value})
        if fy.reversed and not (by and by.reversed):
            mods.append({"field": "y_axis.reversed", "value": True})
        if fy.tick_values and not (by and by.tick_values):
            mods.append({"field": "x_axis.inconsistent_intervals", "value": True})
    if (
        f.x_axis is not None
        and f.x_axis.reversed
        and not (b.x_axis and b.x_axis.reversed)
    ):
        mods.append({"field": "x_axis.reversed", "value": True})
    if (
        f.x_axis is not None
        and f.x_axis.tick_values
        and not (b.x_axis and b.x_axis.tick_values)
    ):
        mods.append({"field": "x_axis.inconsistent_intervals", "value": True})
    if f.use_3d and not b.use_3d:
        mods.append({"field": "use_3d", "value": True})
        if f.tilt_angle:
            mods.append({"field": "tilt_angle", "value": f.tilt_angle})
    if f.aspect_ratio != b.aspect_ratio:
        mods.append({"field": "aspect_ratio", "value": f.aspect_ratio})
    if f.chart_type != b.chart_type:
        mods.append({"field": "chart_type", "value": f.chart_type})
    if (
        f.color is not None
        and f.color.discretize_continuous
        and not (b.color and b.color.discretize_continuous)
    ):
        mods.append(
            {"field": "color.discretize_n_bins", "value": f.color.discretize_n_bins}
        )

    # data-layer manipulator parameters from their results
    for mt, result in applied or []:
        mv = getattr(result, "modified_values", {}) or {}
        if mt == MisleaderType.DUAL_AXIS_MANIPULATION and "scale_factor" in mv:
            mods.append(
                {"field": "data.dual_axis_scale_ratio", "value": mv["scale_factor"]}
            )
        elif mt == MisleaderType.BINNING_MANIPULATION and "bin_count" in mv:
            mods.append({"field": "data.binning_bin_count", "value": mv["bin_count"]})
        elif mt == MisleaderType.OUTLIER_HIDING and "iqr_multiplier" in mv:
            mods.append(
                {"field": "data.outlier_iqr_multiplier", "value": mv["iqr_multiplier"]}
            )
        elif mt == MisleaderType.BASELINE_MANIPULATION and "shift_ratio" in mv:
            mods.append(
                {"field": "data.baseline_shift_ratio", "value": mv["shift_ratio"]}
            )
        elif (
            mt == MisleaderType.CHERRY_PICKING
            and orig_data is not None
            and final_data is not None
        ):
            keep = len(final_data) / max(1, len(orig_data))
            mods.append({"field": "data.cherry_pick_keep_ratio", "value": keep})
    return mods


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class RedComboPipeline:
    """Bottom-layer Red attack pipeline: decision -> (config, data, labels)."""

    TYPE_NAMES = TYPE_NAMES

    def __init__(self, *, use_oracle: bool = True) -> None:
        self.use_oracle = use_oracle

    @staticmethod
    def label_vector(labels: Sequence[str]) -> List[float]:
        return label_vector(labels)

    def generate(
        self,
        baseline_config: ChartConfig,
        data: pd.DataFrame,
        specs: Sequence[SpecLike],
    ) -> ComboResult:
        """Apply the chosen misleaders (with severity) through the fixed
        manipulator functions, gated by applicability, and return the modified
        chart + guaranteed multi-label.
        """
        chart_type = (
            normalize_chart_type(baseline_config.chart_type)
            or baseline_config.chart_type
        )
        current_config = baseline_config.copy()
        current_data = data
        data_mutated = False

        applied: List[AppliedManip] = []
        skipped: List[SkippedManip] = []
        labels: List[str] = []
        applied_results: List[Tuple[MisleaderType, Any]] = []

        for raw in specs:
            spec = ComboSpec.coerce(raw)
            mt = spec.misleader_type
            manip = get_manipulator(mt)
            if manip is None:
                skipped.append(SkippedManip(mt.value, spec.severity, "no_manipulator"))
                continue

            # ---- applicability gate (per-manipulator validate) ----
            try:
                ok = manip.validate(current_config, current_data)
            except Exception as e:  # noqa: BLE001
                skipped.append(
                    SkippedManip(mt.value, spec.severity, f"validate_error: {e}")
                )
                continue
            if not ok:
                skipped.append(SkippedManip(mt.value, spec.severity, "not_applicable"))
                continue

            # ---- fixed-function generation ----
            try:
                new_config, new_data, result = manip.apply_with_data(
                    current_config, current_data, spec.severity
                )
            except Exception as e:  # noqa: BLE001
                skipped.append(
                    SkippedManip(mt.value, spec.severity, f"apply_error: {e}")
                )
                continue

            if not result.success:
                skipped.append(
                    SkippedManip(
                        mt.value,
                        spec.severity,
                        f"manipulation_failed: {result.description}",
                    )
                )
                continue

            # No-op guard (label-correctness): some manipulators report
            # success even when applying to an input that already carries the
            # effect (e.g. inverting an already-reversed axis, re-truncating an
            # already-truncated axis, re-framing an already-framed title). The
            # "label is guaranteed correct" contract requires the chart actually
            # changed, so we drop a manipulation that altered neither config nor
            # data — no label is assigned for it.
            mutated = _data_changed(current_data, new_data)
            config_changed = new_config.to_dict() != current_config.to_dict()
            if not config_changed and not mutated:
                skipped.append(SkippedManip(mt.value, spec.severity, "no_change"))
                continue

            data_mutated = data_mutated or mutated
            current_config = new_config
            current_data = new_data
            applied_results.append((mt, result))
            applied.append(
                AppliedManip(
                    misleader_type=mt.value,
                    severity_requested=spec.severity,
                    severity_applied=result.severity_applied,
                    success=True,
                    mutated_data=mutated,
                    description=result.description,
                )
            )
            if mt.value not in labels:  # multi-label, de-duped, order-preserving
                labels.append(mt.value)

        oracle = None
        if self.use_oracle and applied:
            oracle = self._oracle_severity(
                baseline_config,
                current_config,
                applied_results,
                data,
                current_data,
                chart_type,
            )

        return ComboResult(
            chart_type=chart_type,
            baseline_config=baseline_config,
            modified_config=current_config,
            modified_data=current_data,
            data_mutated=data_mutated,
            applied=applied,
            skipped=skipped,
            labels=labels,
            label_vector=label_vector(labels),
            oracle=oracle,
        )

    @staticmethod
    def _oracle_severity(
        baseline_config: ChartConfig,
        final_config: ChartConfig,
        applied_results: List[Tuple[MisleaderType, Any]],
        orig_data: pd.DataFrame,
        final_data: pd.DataFrame,
        chart_type: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            from src.evaluation.input_relative_severity import (
                build_data_stats_from_df,
                combo_severity,
            )

            mods = oracle_mods_from_manipulation(
                baseline_config,
                final_config,
                applied=applied_results,
                orig_data=orig_data,
                final_data=final_data,
            )
            if not mods:
                return {
                    "severity": 0.0,
                    "n_mods": 0,
                    "note": "no oracle-gradeable mods",
                }
            ds = build_data_stats_from_df(
                orig_data,
                x_field=baseline_config.x_field,
                y_field=baseline_config.y_field,
                chart_type=chart_type,
            )
            res = combo_severity(mods, ds, chart_type)
            out = res.to_dict()
            out["n_mods"] = len(mods)
            return out
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}
