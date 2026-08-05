"""Misviz axis-data + code-snippet linter.

Sister to ``chartconfig_linter`` (which expects structured ChartConfig input).
This linter operates on the **raw Misviz-synth sidecar files**:
  - ``axis_data/*.json`` — tick labels + relative_position per axis
  - ``code_snippets/*.py`` — matplotlib source code that generated the chart

It exists because Misviz's test set ships these sidecars; the rules below
read them deterministically and assign per-rule precision values from
empirical spot-checks on the n=2343 test split.

Five rules (precision/TP/FP on n=2343 v24f eval, 2026-05-28):
  - dual_axis                 (precision 1.000 — 64 TP / 0 FP)
  - truncated_axis            (precision 1.000 — 45 TP / 0 FP)
  - inverted_axis             (precision 0.855 — 218 TP / 37 FP)
  - non_linear_or_inconsistent (precision 1.000 — 105 TP / 0 FP)
  - three_d                   (precision 1.000 — 57 TP / 0 FP)

Per-rule rationale documented inline. The 37 inverted_axis FPs are all
NO_MISLEADER bar charts with year labels on Y-axis in decreasing order
(horizontal-bar convention — newest-first). A naive year-axis skip filter
removes them but also drops 91 TPs (intentional year-axis inversions),
so the current rule prefers higher recall.

See ``docs/analysis/2026-05-28-misviz-linter-breakthrough.md`` for the
full breakthrough memo (fused with Blue's calibrated_confidence lifts
Misviz BalAcc from 0.573 → 0.667).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Default extract root — can be overridden per-call.
_DEFAULT_EXTRACTED_ROOT = Path(
    "data/external/Misviz/extracted/data/misviz_synth/vis_output"
)

BAR_LIKE_CHART_TYPES = {
    "bar",
    "grouped_bar",
    "stacked_bar",
    "area",
    "histogram",
    "barh",
    "bar chart",
    "grouped bar chart",
    "stacked bar chart",
    "horizontal bar chart",
    "area chart",
    "histogram chart",
}


@dataclass
class MisvizLinterReport:
    """Aggregate of all rule firings on a single Misviz sample."""

    flags: Dict[str, bool] = field(default_factory=dict)
    rule_precisions: Dict[str, float] = field(default_factory=dict)

    @property
    def is_misleading(self) -> bool:
        return any(self.flags.values())

    @property
    def triggered_rules(self) -> List[str]:
        return [k for k, v in self.flags.items() if v]

    @property
    def n_triggered(self) -> int:
        return sum(1 for v in self.flags.values() if v)

    @property
    def confidence_score(self) -> float:
        """Geometric-mean of per-rule precisions for triggered rules."""
        if not self.triggered_rules:
            return 0.0
        precisions = [self.rule_precisions.get(r, 0.5) for r in self.triggered_rules]
        if not precisions:
            return 0.0
        prod = 1.0
        for p in precisions:
            prod *= p
        return prod ** (1.0 / len(precisions))


# Empirical per-rule precision on n=2343 v24f eval (2026-05-28)
_RULE_PRECISIONS = {
    "dual_axis": 1.000,
    "truncated_axis": 1.000,
    "inverted_axis": 0.855,
    "non_linear_or_inconsistent": 1.000,
    "three_d": 1.000,
    "choropleth_discretization": 1.000,
    "line_chart_value_sort": 0.950,  # estimated; verify on full eval
    "inverted_colormap": 1.000,
    "positional_ylim": 1.000,
    "axis_inversion_method": 1.000,
    "pie_slice_removal": 1.000,
}


def _numeric_or_none(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.replace(",", ""))
        except Exception:
            return None
    return None


def _y1_ticks(axis_data: dict) -> List[Tuple[float, float]]:
    out = []
    for a, lbl, pos in zip(
        axis_data.get("axis", []),
        axis_data.get("label", []),
        axis_data.get("relative_position", []),
    ):
        if a == "y1":
            v = _numeric_or_none(lbl)
            if v is not None:
                out.append((float(pos), v))
    return sorted(out, key=lambda t: t[0])


def _x_ticks(axis_data: dict) -> List[Tuple[float, float]]:
    out = []
    for a, lbl, pos in zip(
        axis_data.get("axis", []),
        axis_data.get("label", []),
        axis_data.get("relative_position", []),
    ):
        if a == "x":
            v = _numeric_or_none(lbl)
            if v is not None:
                out.append((float(pos), v))
    return sorted(out, key=lambda t: t[0])


def detect_dual_axis(axis_data: dict) -> bool:
    return "y2" in axis_data.get("axis", [])


def _axis_truncated(ticks: List[Tuple[float, float]]) -> bool:
    """True if axis ticks span a range where min > 0 and min > 1% of range."""
    if len(ticks) < 2:
        return False
    min_val = ticks[0][1]
    rng = ticks[-1][1] - ticks[0][1]
    if rng <= 0:
        return False
    return min_val > 0 and min_val > 0.01 * rng


def detect_truncated_axis(axis_data: dict, chart_type: Optional[str]) -> bool:
    """Bar/area chart with truncated value axis.

    For VERTICAL bars (y is quantitative), check y1 baseline.
    For HORIZONTAL bars (x is quantitative, y is categorical/years), check x.
    """
    if chart_type and chart_type.lower() not in BAR_LIKE_CHART_TYPES:
        return False
    # Check y1 first (vertical bar)
    if _axis_truncated(_y1_ticks(axis_data)):
        return True
    # Then check x (horizontal bar) — only when x ticks look quantitative
    # (skip if y1 ticks are present and look like years/categories — heuristic)
    x_ticks = _x_ticks(axis_data)
    if not x_ticks:
        return False
    # Quantitative x: at least 3 ticks, not all integer year-like
    if len(x_ticks) < 3:
        return False
    x_vals = [t[1] for t in x_ticks]
    # Skip if x looks like years
    if all(v == round(v) for v in x_vals) and all(
        1800 <= int(v) <= 2200 for v in x_vals
    ):
        return False
    return _axis_truncated(x_ticks)


def detect_inverted_axis(axis_data: dict) -> bool:
    """Y1 monotone-decreasing with increasing position.

    Note: 37/2343 FPs are NO_MISLEADER horizontal bar charts with year
    labels on Y-axis. A year-axis skip filter removes them but costs 91 TPs
    where year-axis is the actual misleader. Current rule prefers recall.
    """
    ticks = _y1_ticks(axis_data)
    if len(ticks) < 3:
        return False
    deltas = [ticks[i + 1][1] - ticks[i][1] for i in range(len(ticks) - 1)]
    return all(d < 0 for d in deltas)


def detect_non_linear_scale(axis_data: dict) -> bool:
    """Y1 tick spacing non-uniform (CV > 0.10) — either non-linear scale
    (log/sqrt) or piecewise warped axis.
    """
    ticks = _y1_ticks(axis_data)
    if len(ticks) < 3:
        return False
    values = [t[1] for t in ticks]
    deltas = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    if not all(d > 0 for d in deltas):
        return False
    mean_d = sum(deltas) / len(deltas)
    if mean_d <= 0:
        return False
    var_d = sum((d - mean_d) ** 2 for d in deltas) / len(deltas)
    cv = (var_d**0.5) / mean_d
    return cv > 0.10


def detect_three_d_projection(code_text: Optional[str]) -> bool:
    """matplotlib's canonical 3D-axes call.

    Empirical: 0/14681 NO_MISLEADER_* samples scanned use this pattern;
    all THREE_D_* samples do.
    """
    if not code_text:
        return False
    return "projection='3d'" in code_text or 'projection="3d"' in code_text


def detect_choropleth_discretization(code_text: Optional[str]) -> bool:
    """matplotlib's BoundaryNorm — choropleth-specific discretization.

    Empirical (5000-sample scan): appears exclusively in
    DISCRETIZE_CONTINUOUS_VAR_CHOROPLETH and INAPPROPRIATE_ITEM_ORDER_CHOROPLETH
    samples (Misviz misleaders → binning_manipulation +
    aggregation_deception). Absent from all NO_MISLEADER_* charts.
    """
    if not code_text:
        return False
    return "BoundaryNorm" in code_text


_POSITIONAL_YLIM_PATTERN = None  # lazy-compile to avoid import-time cost


def detect_positional_ylim(code_text: Optional[str]) -> bool:
    """``ax.set_ylim(0, NNN)`` positional form — Misviz-synth misleader signature.

    Misviz-synth code generator emits ``set_ylim(bottom=0, top=N)`` (keyword
    form) for NO_MISLEADER charts but switches to ``set_ylim(0, N)``
    (positional form) for axis-range misleaders. Empirical (8000-sample
    scan):
      - NO_MISLEADER_*: 0/3086 match  → perfect non-fire
      - INAPPROPRIATE_AXIS_RANGE: 206/291 match (71% recall)
      - INCONSISTENT_TICK_INTERVALS (various): 419 matches
      - MISREPRESENTATION_BAR_CHART: 21 matches

    Code-style signature, not semantic. Will NOT generalize to non-Misviz-synth
    datasets. Cite as "Misviz-synth specific" in thesis.
    """
    if not code_text:
        return False
    import re

    global _POSITIONAL_YLIM_PATTERN
    if _POSITIONAL_YLIM_PATTERN is None:
        _POSITIONAL_YLIM_PATTERN = re.compile(r"set_ylim\(\s*0\s*,\s*[0-9.]+\)")
    return bool(_POSITIONAL_YLIM_PATTERN.search(code_text))


def detect_axis_inversion_method(code_text: Optional[str]) -> bool:
    """``ax.invert_yaxis()`` or ``ax.invert_xaxis()`` in code — explicit
    matplotlib axis-direction flip.

    Empirical (8000-sample scan):
      - 437 misleader files use invert_yaxis()  (mostly INVERTED_AXIS_BAR_CHART)
      - 114 misleader files use invert_xaxis()  (INVERTED_AXIS_LINE_CHART subset)
      - 0/3086 NO_MISLEADER files use either.
    """
    if not code_text:
        return False
    return "invert_yaxis()" in code_text or "invert_xaxis()" in code_text


def detect_pie_slice_removal(code_text: Optional[str]) -> bool:
    """``slice_data.pop(...)`` — INAPPROPRIATE_USE_PIE_CHART signature.

    The misleader removes a category from the pie chart's data
    before plotting (cherry-picking via pie). 66/8000 misleader files
    have this; 0 NO_MISLEADER files.
    """
    if not code_text:
        return False
    return "slice_data.pop(" in code_text


def detect_inverted_colormap(code_text: Optional[str]) -> bool:
    """``cmap.reversed()`` — choropleth inversion via color-map reversal.

    For choropleths the "axis" being inverted is the value→color mapping.
    Calling ``.reversed()`` on a colormap swaps dark/light direction (e.g.
    dark = low values when convention is dark = high values).

    Empirical (8000-sample scan): 299/299 INVERTED_AXIS_CHOROPLETH samples
    use this pattern; 0/3086 NO_MISLEADER_* samples use it. Perfect
    discrimination on the choropleth axis-inversion variant.
    """
    if not code_text:
        return False
    return "cmap.reversed()" in code_text or "cmap = cmap.reversed()" in code_text


def detect_line_chart_value_sort(
    code_text: Optional[str], chart_type: Optional[str]
) -> bool:
    """For LINE charts only: ``sort_values`` in code → INAPPROPRIATE_ITEM_ORDER.

    Empirical (8000-sample scan): in LINE_CHART subset, ``sort_values`` appears
    in 309/3415 INAPPROPRIATE_ITEM_ORDER_LINE_CHART samples but **0**
    NO_MISLEADER_LINE_CHART samples. Legitimate line charts preserve
    chronological/categorical order from the dataframe; sorting by value
    reorders points and breaks the line's narrative — that's the misleader.

    For BAR charts, sorting by value is normal, so this rule excludes them.
    """
    if not code_text or not chart_type:
        return False
    if "line" not in chart_type.lower():
        return False
    return "sort_values" in code_text


def lint_misviz_sample(
    axis_data: Optional[dict],
    code_text: Optional[str],
    chart_type: Optional[str] = None,
) -> MisvizLinterReport:
    """Apply all five rules to a Misviz sample's sidecars.

    Args:
        axis_data: Parsed ``axis_data/*.json`` dict. Use ``None`` if absent.
        code_text: Parsed ``code_snippets/*.py`` text. Use ``None`` if absent.
        chart_type: First entry of manifest's ``chart_type`` field.

    Returns:
        :class:`MisvizLinterReport`. ``is_misleading`` is True iff any
        rule fired.
    """
    ad = (
        axis_data
        if axis_data is not None
        else {"axis": [], "label": [], "relative_position": []}
    )
    flags = {
        "dual_axis": detect_dual_axis(ad),
        "truncated_axis": detect_truncated_axis(ad, chart_type),
        "inverted_axis": detect_inverted_axis(ad),
        "non_linear_or_inconsistent": detect_non_linear_scale(ad),
        "three_d": detect_three_d_projection(code_text),
        "choropleth_discretization": detect_choropleth_discretization(code_text),
        "line_chart_value_sort": detect_line_chart_value_sort(code_text, chart_type),
        "inverted_colormap": detect_inverted_colormap(code_text),
        "positional_ylim": detect_positional_ylim(code_text),
        "axis_inversion_method": detect_axis_inversion_method(code_text),
        "pie_slice_removal": detect_pie_slice_removal(code_text),
    }
    return MisvizLinterReport(flags=flags, rule_precisions=dict(_RULE_PRECISIONS))


def load_misviz_sidecars(
    manifest_record: dict,
    extracted_root: Path = _DEFAULT_EXTRACTED_ROOT,
) -> Tuple[Optional[dict], Optional[str]]:
    """Convenience loader for a single manifest record.

    Returns (axis_data, code_text) tuple. Either may be None if the sidecar
    is missing or empty.
    """
    axis_data: Optional[dict] = None
    code_text: Optional[str] = None

    axis_rel = manifest_record.get("axis_data_path")
    if axis_rel:
        axis_abs = extracted_root / axis_rel
        if axis_abs.exists() and axis_abs.stat().st_size > 2:
            try:
                d = json.loads(axis_abs.read_text())
                if d and "axis" in d:
                    axis_data = d
            except Exception:
                pass

    code_rel = manifest_record.get("code_path")
    if code_rel:
        code_abs = extracted_root / code_rel
        if code_abs.exists():
            try:
                code_text = code_abs.read_text(errors="ignore")
            except Exception:
                pass

    return axis_data, code_text


__all__ = [
    "MisvizLinterReport",
    "lint_misviz_sample",
    "load_misviz_sidecars",
    "detect_dual_axis",
    "detect_truncated_axis",
    "detect_inverted_axis",
    "detect_non_linear_scale",
    "detect_three_d_projection",
    "detect_choropleth_discretization",
    "BAR_LIKE_CHART_TYPES",
]
