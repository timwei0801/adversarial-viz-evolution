"""ChartConfig linter — rule-based misleader detection from structured chart specs.

Port of the 6 high-precision rules from the Misviz 2025 paper
(arXiv:2508.21675, §3.2 ChartConfig Linter) + 2 deletion-type rules added
in the Blue R4 upgrade (2026-06-13): missing_axis_labels / missing_legend,
covering the "remove-ink" blind spots the frozen critic could not see
(blindspot17 scout). Inputs a structured
:class:`ChartConfig` (typically Red's emitted attack config or a Phase 2
generator output) and returns a list of triggered misleader rules with
confidence scores.

Scope (Stage C, 2026-05-27):
- Training-time: gates Red's reward / Phase 2 generator critic
- Eval-time: useful when the test set includes the original chart spec.
  Misviz-synth ships only PNG images in our extraction (axis_data /
  code_snippets sub-trees are missing), so this linter cannot directly
  score Misviz BalAcc — it requires structured config input.

Each rule returns ``(triggered, confidence, MisleaderType, evidence)``.
Confidence values follow the Misviz paper's reported per-rule precisions
(0.95-1.00 for most; lower for dual-axis where false-positives on
secondary scales of legitimate dual-encoding charts can occur).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Sequence

from src.data.misleader_types import MisleaderType

if TYPE_CHECKING:
    from src.data.chart_config import ChartConfig


@dataclass
class LinterFinding:
    """One rule's detection result."""

    rule_name: str
    triggered: bool
    misleader_type: MisleaderType
    confidence: float
    evidence: str = ""

    def to_dict(self) -> dict:
        return {
            "rule_name": self.rule_name,
            "triggered": self.triggered,
            "misleader_type": self.misleader_type.value,
            "confidence": float(self.confidence),
            "evidence": self.evidence,
        }


@dataclass
class LinterReport:
    """Aggregate of all rule firings on a single ChartConfig."""

    findings: List[LinterFinding] = field(default_factory=list)

    @property
    def triggered_findings(self) -> List[LinterFinding]:
        return [f for f in self.findings if f.triggered]

    @property
    def is_misleading(self) -> bool:
        return len(self.triggered_findings) > 0

    @property
    def main_issues(self) -> List[str]:
        """Lowercase MisleaderType values for matching Blue's eval schema."""
        return sorted({f.misleader_type.value for f in self.triggered_findings})

    @property
    def max_confidence(self) -> float:
        if not self.triggered_findings:
            return 0.0
        return max(f.confidence for f in self.triggered_findings)

    def to_dict(self) -> dict:
        return {
            "is_misleading": self.is_misleading,
            "main_issues": self.main_issues,
            "max_confidence": self.max_confidence,
            "findings": [f.to_dict() for f in self.findings],
        }


_BAR_LIKE_CHART_TYPES = {
    "bar",
    "grouped_bar",
    "stacked_bar",
    "area",
    "histogram",
}


def _rule_truncated_axis(config: "ChartConfig") -> LinterFinding:
    """R1 — Y-axis baseline > 0 on bar/area chart.

    Misviz paper: precision ~1.00. Bar/area charts visually encode value
    via length-from-baseline; a non-zero min_value exaggerates differences.
    Line and scatter charts are excluded — non-zero baselines are acceptable
    in those (e.g. stock prices).
    """
    triggered = False
    evidence = ""
    chart_type = (config.chart_type or "").lower()
    y_axis = config.y_axis
    if y_axis is not None and chart_type in _BAR_LIKE_CHART_TYPES:
        min_value = y_axis.min_value
        if min_value is not None and min_value > 0:
            triggered = True
            evidence = (
                f"chart_type={chart_type!r} y_axis.min_value={min_value} "
                f"(baseline above zero on bar-like chart)"
            )

    return LinterFinding(
        rule_name="truncated_axis",
        triggered=triggered,
        misleader_type=MisleaderType.TRUNCATED_AXIS,
        confidence=0.99 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_inverted_axis(config: "ChartConfig") -> LinterFinding:
    """R2 — Y-axis (or X-axis) reversed.

    Misviz paper: precision ~1.00. Y-axis reversed flips the visual
    direction of magnitude; X-axis reversed flips temporal/categorical
    order. Both can be legitimate (e.g. golf scores) but rarely so.
    """
    triggered = False
    evidence = ""
    if config.y_axis is not None and getattr(config.y_axis, "reversed", False):
        triggered = True
        evidence = "y_axis.reversed=True (axis direction flipped)"
    elif config.x_axis is not None and getattr(config.x_axis, "reversed", False):
        triggered = True
        evidence = "x_axis.reversed=True (axis direction flipped)"

    return LinterFinding(
        rule_name="inverted_axis",
        triggered=triggered,
        misleader_type=MisleaderType.INVERTED_AXIS,
        confidence=0.98 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_dual_axis(config: "ChartConfig") -> LinterFinding:
    """R3 — Secondary Y-axis present.

    Misviz paper: precision ~0.92 (lower than other rules because
    legitimate dual-encoding charts exist, e.g. temperature + humidity).
    We still flag it because the eval set treats it as a misleader by
    default.
    """
    triggered = False
    evidence = ""
    if config.y_axis_secondary is not None:
        triggered = True
        evidence = "y_axis_secondary is not None (two y-axes compared visually)"

    return LinterFinding(
        rule_name="dual_axis",
        triggered=triggered,
        misleader_type=MisleaderType.DUAL_AXIS_MANIPULATION,
        confidence=0.92 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_non_linear_scale(config: "ChartConfig") -> LinterFinding:
    """R4 — Logarithmic / power scale without explicit indication.

    We always flag log/sqrt/pow scales as a candidate misleader; whether
    the chart actually misleads is context-dependent (a log scale is
    legitimate on stock prices, but rare on bar counts). The reasoner
    can downweight based on domain.
    """
    triggered = False
    evidence = ""
    y_axis = config.y_axis
    scale_type = None
    if y_axis is not None and y_axis.scale_type is not None:
        scale_type_val = getattr(y_axis.scale_type, "value", str(y_axis.scale_type))
        scale_type = str(scale_type_val).lower()
    if scale_type in {"log", "sqrt", "pow"}:
        triggered = True
        evidence = f"y_axis.scale_type={scale_type!r} (non-linear scale)"

    return LinterFinding(
        rule_name="non_linear_scale",
        triggered=triggered,
        misleader_type=MisleaderType.NON_LINEAR_SCALE,
        confidence=0.85 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_inconsistent_tick_intervals(config: "ChartConfig") -> LinterFinding:
    """R5 — Tick spacing non-uniform on a linear-scale axis.

    Misviz paper: precision ~0.99 when tick_values list is provided.
    We compute coefficient-of-variation of consecutive deltas. CV > 0.05
    indicates non-uniform spacing on a scale where it should be uniform.

    Uses y_axis.tick_values when available; falls back to scale_warp_threshold
    (Q4 misrepresentation injection) which by construction warps the axis.
    """
    triggered = False
    evidence = ""

    y_axis = config.y_axis
    if y_axis is not None:
        # Q4 scale-warp injection is always a misrepresentation when active
        warp_thr = getattr(y_axis, "scale_warp_threshold", None)
        warp_mul = getattr(y_axis, "scale_warp_multiplier", 1.0)
        if warp_thr is not None and warp_mul not in (None, 1.0):
            triggered = True
            evidence = (
                f"y_axis.scale_warp_threshold={warp_thr} "
                f"multiplier={warp_mul} (piecewise warped axis)"
            )

        # Explicit tick_values non-uniform spacing
        if (
            not triggered
            and isinstance(y_axis.tick_values, list)
            and len(y_axis.tick_values) >= 3
        ):
            ticks = sorted(float(t) for t in y_axis.tick_values)
            deltas = [b - a for a, b in zip(ticks[:-1], ticks[1:])]
            if all(d > 0 for d in deltas):
                mean_d = sum(deltas) / len(deltas)
                if mean_d > 0:
                    var_d = sum((d - mean_d) ** 2 for d in deltas) / len(deltas)
                    cv = math.sqrt(var_d) / mean_d
                    if cv > 0.05:
                        triggered = True
                        evidence = (
                            f"y_axis.tick_values has CV={cv:.3f} > 0.05 "
                            f"(non-uniform spacing)"
                        )

    return LinterFinding(
        rule_name="inconsistent_tick_intervals",
        triggered=triggered,
        misleader_type=MisleaderType.INCONSISTENT_INTERVALS,
        confidence=0.95 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_inconsistent_binning(config: "ChartConfig") -> LinterFinding:
    """R6 — Histogram with non-uniform bin edges.

    Misviz paper: precision ~1.00 when binning_intervals is set.
    """
    triggered = False
    evidence = ""
    chart_type = (config.chart_type or "").lower()
    intervals = getattr(config, "binning_intervals", None)

    if (
        chart_type in {"histogram", "bar", "grouped_bar", "stacked_bar"}
        and isinstance(intervals, list)
        and len(intervals) >= 2
    ):
        widths: List[float] = []
        for pair in intervals:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                try:
                    lo, hi = float(pair[0]), float(pair[1])
                    if hi > lo:
                        widths.append(hi - lo)
                except (TypeError, ValueError):
                    continue

        if len(widths) >= 2:
            mean_w = sum(widths) / len(widths)
            if mean_w > 0:
                var_w = sum((w - mean_w) ** 2 for w in widths) / len(widths)
                cv = math.sqrt(var_w) / mean_w
                if cv > 0.05:
                    triggered = True
                    evidence = (
                        f"binning_intervals has CV={cv:.3f} > 0.05 "
                        f"(non-uniform bin widths)"
                    )

    return LinterFinding(
        rule_name="inconsistent_binning",
        triggered=triggered,
        misleader_type=MisleaderType.BINNING_MANIPULATION,
        confidence=0.97 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_missing_axis_labels(config: "ChartConfig") -> LinterFinding:
    """R7 (Blue R4, deletion-type) — axis tick labels / titles / axis line
    deliberately hidden on a chart that encodes magnitude by an x/y axis.

    Deletion-type blind spot (blindspot17 scout 2026-06-12): stripping the
    axis labels is a CONFIG-deterministic misleader the frozen critic could
    not see (p_mis DROPS when information is removed — the "add-ink bias").
    A reader cannot recover the values without the scale. Fires only on the
    EXPLICIT removal flags (show_labels / show_axis / show_title == False),
    so an honest config (all default True) never trips it — zero-FP by
    construction. Pie/donut/treemap have no value axis and are exempt.
    """
    triggered = False
    evidence = ""
    chart_type = (config.chart_type or "").lower()
    axis_charts = {
        "bar",
        "grouped_bar",
        "stacked_bar",
        "line",
        "area",
        "scatter",
        "bubble",
        "histogram",
        "box",
        "violin",
    }
    if chart_type in axis_charts and config.y_field is not None:
        hidden = []
        for name, ax in (("x", config.x_axis), ("y", config.y_axis)):
            if ax is None:
                continue
            if getattr(ax, "show_labels", True) is False:
                hidden.append(f"{name}_axis.show_labels=False")
            if getattr(ax, "show_axis", True) is False:
                hidden.append(f"{name}_axis.show_axis=False")
            if getattr(ax, "show_title", True) is False:
                hidden.append(f"{name}_axis.show_title=False")
        if hidden:
            triggered = True
            evidence = (
                f"chart_type={chart_type!r} hides the value scale: "
                f"{', '.join(hidden)} (reader cannot recover magnitudes)"
            )

    return LinterFinding(
        rule_name="missing_axis_labels",
        triggered=triggered,
        misleader_type=MisleaderType.MISSING_AXIS_LABELS,
        confidence=0.9 if triggered else 0.0,
        evidence=evidence,
    )


def _rule_missing_legend(config: "ChartConfig") -> LinterFinding:
    """R8 (Blue R4, deletion-type) — colour/category encoding present but the
    legend is switched off.

    Deletion-type blind spot: if ``color_field`` splits the data into series
    but ``legend.show=False`` the reader cannot tell the series apart — the
    encoding is unreadable. Fires only on the explicit ``legend.show=False``
    flag, so an honest multi-series config (legend.show default True) never
    trips it.
    """
    triggered = False
    evidence = ""
    legend = config.legend
    if (
        config.color_field is not None
        and legend is not None
        and getattr(legend, "show", True) is False
    ):
        triggered = True
        evidence = (
            f"color_field={config.color_field!r} encodes series but "
            f"legend.show=False (series are indistinguishable)"
        )

    return LinterFinding(
        rule_name="missing_legend",
        triggered=triggered,
        misleader_type=MisleaderType.LEGEND_MANIPULATION,
        confidence=0.9 if triggered else 0.0,
        evidence=evidence,
    )


_ALL_RULES = (
    _rule_truncated_axis,
    _rule_inverted_axis,
    _rule_dual_axis,
    _rule_non_linear_scale,
    _rule_inconsistent_tick_intervals,
    _rule_inconsistent_binning,
    _rule_missing_axis_labels,
    _rule_missing_legend,
)


def lint_chart_config(config: "ChartConfig") -> LinterReport:
    """Run all six rules against a ChartConfig and return a report.

    Args:
        config: Structured chart specification (typically Red's emitted
            attack config). ``None`` returns an empty report.

    Returns:
        :class:`LinterReport` containing all findings (triggered + clean).
    """
    if config is None:
        return LinterReport()

    findings = [rule(config) for rule in _ALL_RULES]
    return LinterReport(findings=findings)


def main_issues_from_config(
    config: "ChartConfig",
    confidence_floor: float = 0.85,
) -> List[str]:
    """Convenience helper — return main_issues vocabulary labels.

    Filters findings whose confidence is below ``confidence_floor`` so
    that callers (e.g. Red-side reward gates) can use a high-precision
    subset. Default 0.85 matches the lowest confidence non_linear_scale
    rule — set higher for tighter precision.
    """
    report = lint_chart_config(config)
    return sorted(
        {
            f.misleader_type.value
            for f in report.triggered_findings
            if f.confidence >= confidence_floor
        }
    )
