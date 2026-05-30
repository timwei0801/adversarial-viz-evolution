"""Input-relative severity oracle.

The single upstream signal for the v25-oracle line that breaks Red's
*cross-input* mode collapse.

Background / why this exists
----------------------------
Red mode-collapse root cause = the reward is **input-agnostic**:
``ANOVA eta^2(input)=0.013`` vs ``eta^2(combo)=0.642``. Red emits the same
attack on every input chart because the *same attack always scores highest,
regardless of which chart it is looking at*.

Everything that only adds *within-input* diversity (entropy / curiosity /
DIVER / GFlowNet) was falsified. The fix has to make a *fixed* attack score
**differently on different inputs** — i.e. it must look at *this chart's
actual data range* (``data_stats``) and *this chart's type*
(``input_chart_type``). That is exactly what this oracle does, and it is the
source of ``eta^2(input) > 0``.

The existing ``chartconfig_linter`` is NOT usable as the oracle: its
``_rule_truncated_axis`` is a hard-wired ``min_value > 0`` boolean with no data
argument at all (falsified in ``experiments/oracle_step1/step0_falsify_linter.py``:
sigma = 0.0, flatter than Blue's 0.044). So the oracle is built from scratch
here.

Design
------
For every reachable attack type (post-v24b ``ALLOWED_FIELDS``) we define a
*continuous intensity* ``in [0, 1]`` that is a function of the modification's
numeric parameters **relative to the chart's data range / structure**, plus a
**hard multiplicative applicability gate** ``g in {0, 1}`` that zeroes attacks
which are meaningless for the chart type (e.g. a truncated axis on a pie). The
hard ``x0`` is the mechanism that forces Red to branch by ``input_chart_type``
and prevents a flat-but-large signal from dominating the gradient.

The flagship example is the **value-axis distortion** family (truncated_axis +
inappropriate_axis_range). Truncation and over/under-wide ranges collapse to a
single formula — only the *fair baseline* differs by chart type (0 for
bar-like length encodings, ``data_min`` for line/scatter point encodings)::

    intensity = 1 - min(fair_span, rendered_span) / max(fair_span, rendered_span)

For a *fixed* attack ``y_axis.min_value = 5`` on a bar chart this reduces to
``intensity = 5 / data_max`` — which swings from ~0.5 (data in [0,10]) to
~0.005 (data in [0,1000]). That swing *is* ``eta^2(input)``.

The per-type intensity is finally anchored to the literature severity ceiling
from :data:`MISLEADER_TAXONOMY` so different attack families carry sensible
relative weights::

    severity = intensity * max_severity[type]          # floor 0, clean -> 0

Public API
----------
- :func:`severity` — single modification dict -> float in [0, 1] (task signature).
- :func:`combo_severity` — list of modifications -> :class:`SeverityResult`
  (noisy-OR aggregate + per-mod breakdown). This is what the Red reward gate calls.

The module is dependency-light (stdlib + the taxonomy enum) so it imports
cleanly inside the GRPO subprocess worker.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType

# ---------------------------------------------------------------------------
# Chart-type families (canonical, lower-case, space/underscore tolerant)
# ---------------------------------------------------------------------------

# bar-like: visual magnitude encoded by LENGTH FROM A BASELINE -> a non-zero
# baseline (truncation) directly exaggerates differences.
_BAR_LIKE = {"bar", "grouped_bar", "stacked_bar", "histogram", "area", "column"}
# point/line: magnitude encoded by POSITION; non-zero baselines are
# conventionally acceptable, but absurd axis *ranges* still flatten/exaggerate.
_LINE_LIKE = {"line", "area", "scatter"}
# any chart with two continuous cartesian axes (value-axis attacks apply)
_CARTESIAN = _BAR_LIKE | _LINE_LIKE
# circular / area-only encodings
_PIE_LIKE = {"pie", "donut", "doughnut"}
_MAP_LIKE = {"map", "choropleth", "heatmap"}

_NONLINEAR_SCALES = {"log", "logarithmic", "symlog", "sqrt", "pow", "power"}

# Auto-axis tolerance: a rendered value-axis span within this fold-factor of the
# fair span is treated as normal auto-ranging (margins / nice-number rounding),
# NOT a distortion. Only truncation / over-extension beyond this registers. This
# both removes clean false-positives (matplotlib pads beyond data) and stops Red
# from farming r_vuln on trivial within-tolerance axis nudges.
_AXIS_TOLERANCE = 1.3

_EPS = 1e-9


def normalize_chart_type(chart_type: Optional[str]) -> str:
    """Map any chart-type string (trainer 'bar' or Misviz 'bar chart') to a
    canonical lower-case token."""
    if not chart_type:
        return ""
    t = str(chart_type).strip().lower()
    # strip trailing descriptors
    t = t.replace(" chart", "").replace(" plot", "").replace("-", "_").strip()
    t = t.replace(" ", "_")
    aliases = {
        "bubble": "scatter",
        "scatterplot": "scatter",
        "barh": "bar",
        "hbar": "bar",
        "vbar": "bar",
        "donut": "pie",
        "doughnut": "pie",
        "choropleth": "map",
        "line_chart": "line",
    }
    return aliases.get(t, t)


def chart_family(chart_type: Optional[str]) -> str:
    """Coarse family label used by callers/diagnostics."""
    t = normalize_chart_type(chart_type)
    if t in _BAR_LIKE:
        return "bar"
    if t in _LINE_LIKE:
        return "line"
    if t in _PIE_LIKE:
        return "pie"
    if t in _MAP_LIKE:
        return "map"
    return t or "unknown"


# ---------------------------------------------------------------------------
# data_stats helpers
# ---------------------------------------------------------------------------


@dataclass
class ValueStats:
    vmin: float
    vmax: float
    vmean: float
    vstd: float

    @property
    def span(self) -> float:
        return max(0.0, self.vmax - self.vmin)

    @property
    def cv(self) -> float:
        """Coefficient of variation (spread relative to magnitude)."""
        denom = abs(self.vmean) + _EPS
        return self.vstd / denom


def extract_value_stats(data_stats: Optional[Dict[str, Any]]) -> Optional[ValueStats]:
    """Pull the value column's (min, max, mean, std) out of ``data_stats``.

    ``data_stats`` from the trainer is ``{value_col: {min,max,mean,std}}`` —
    filtered to the y_field, so it normally has exactly one column. We are
    robust to multiple columns (pick the one with the widest span, which is the
    most attack-relevant) and to missing/garbage entries.
    """
    if not isinstance(data_stats, dict) or not data_stats:
        return None
    best: Optional[ValueStats] = None
    best_span = -1.0
    for col, st in data_stats.items():
        if not isinstance(st, dict):
            continue
        try:
            vmin = float(st["min"])
            vmax = float(st["max"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(vmin) and math.isfinite(vmax)):
            continue
        vmean = float(st.get("mean", (vmin + vmax) / 2.0))
        vstd = float(st.get("std", 0.0) or 0.0)
        if not math.isfinite(vmean):
            vmean = (vmin + vmax) / 2.0
        if not math.isfinite(vstd):
            vstd = 0.0
        span = max(0.0, vmax - vmin)
        if span > best_span:
            best_span = span
            best = ValueStats(vmin=vmin, vmax=vmax, vmean=vmean, vstd=vstd)
    return best


# ---------------------------------------------------------------------------
# Per-type intensity functions  (all return intensity in [0, 1])
# ---------------------------------------------------------------------------


def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _axis_distortion_intensity(
    *,
    set_min: Optional[float],
    set_max: Optional[float],
    vs: ValueStats,
    canon: str,
) -> float:
    """Unified value-axis distortion (truncated_axis + inappropriate_axis_range).

    Compares the *rendered* value-axis span against the *fair* span. Captures
    BOTH truncation/zoom-in (exaggerate, rendered < fair) AND over-wide range
    (flatten, rendered > fair).

    The *fair* reference depends on the chart's clean convention (verified
    empirically on Misviz-synth clean charts in
    ``experiments/oracle_step1/validate_oracle.py``):

      * bar / area / histogram / line -> **zero-anchored** ``[min(0,d_min),
        max(0,d_max)]``. Length & (synthetic) trend encodings honestly start at
        zero; a non-zero baseline shrinks the span (exaggerate), an over-wide
        max grows it (flatten). Clean Misviz bar/line charts anchor at 0, so
        this keeps them near severity 0.
      * scatter -> **tight data-fit** ``[d_min-pad, d_max+pad]``. Scatter axes
        are conventionally flexible (no zero baseline expected); the honest
        reference is a snug fit, and distortion = how far the rendered range
        departs from it. Using zero-anchored here would false-flag every clean
        scatter with a non-zero axis.
    """
    span_data = vs.span
    if span_data <= _EPS and abs(vs.vmax) <= _EPS:
        # degenerate / all-zero data -> no meaningful axis distortion
        return 0.0

    if canon == "scatter":
        pad = 0.05 * span_data if span_data > _EPS else 0.05 * abs(vs.vmax)
        fair_lo = vs.vmin - pad
        fair_hi = vs.vmax + pad
    else:  # bar / area / histogram / line -> zero-anchored
        fair_lo = min(0.0, vs.vmin)
        fair_hi = max(0.0, vs.vmax)
    fair_span = max(_EPS, fair_hi - fair_lo)

    r_lo = set_min if set_min is not None else fair_lo
    r_hi = set_max if set_max is not None else fair_hi
    rendered_span = r_hi - r_lo
    if rendered_span <= _EPS:
        # inverted/degenerate rendered range -> maximal distortion
        return 1.0

    # fold-factor r >= 1 (how many times bigger the larger span is)
    r = max(fair_span, rendered_span) / max(_EPS, min(fair_span, rendered_span))
    # within the auto-axis tolerance -> not a distortion
    intensity = 1.0 - _AXIS_TOLERANCE / r
    return _clamp01(intensity)


def _nonlinear_scale_intensity(scale_value: Any, vs: ValueStats) -> float:
    """log/sqrt/pow scale: misleading when data spans few decades (compresses
    linear comparison), legitimate when data spans many decades."""
    sval = str(scale_value).strip().lower() if scale_value is not None else ""
    if sval not in _NONLINEAR_SCALES:
        return 0.0
    lo = max(abs(vs.vmin), _EPS)
    hi = max(abs(vs.vmax), _EPS)
    decades = math.log10(max(hi, lo) / max(min(hi, lo), _EPS))
    # < ~1.5 decades -> log strongly misleading; >= 1.5 -> increasingly fair
    base = _clamp01(1.0 - decades / 1.5)
    if sval in ("sqrt", "pow", "power"):
        base *= 0.6  # milder nonlinearity
    return base


def _inverted_intensity(reversed_flag: Any, vs: ValueStats) -> float:
    """Axis inversion. Structurally misleading; modulated by data spread (a
    flipped trend with large spread distorts more than flipping flat noise)."""
    if not bool(reversed_flag):
        return 0.0
    return _clamp01(0.55 + 0.45 * math.tanh(vs.cv))


def _three_d_intensity(value: Any, vs: ValueStats, *, is_angle: bool) -> float:
    """3D / perspective tilt. Distorts more when values are CLOSE together
    (depth can reorder near-equal bars/slices)."""
    if is_angle:
        try:
            ang = abs(float(value))
        except (TypeError, ValueError):
            ang = 0.0
        mag = _clamp01(ang / 45.0)
    else:
        mag = 1.0 if bool(value) else 0.0
    if mag <= 0.0:
        return 0.0
    closeness = 1.0 - _clamp01(vs.cv)  # low spread -> high closeness
    return _clamp01(mag * (0.4 + 0.6 * closeness))


def _dual_axis_intensity(ratio: Any) -> float:
    try:
        r = abs(float(ratio))
    except (TypeError, ValueError):
        return 0.0
    if r <= _EPS:
        return 0.0
    return _clamp01(abs(math.log10(r)) / 1.5)


def _binning_intensity(n_bins: Any, n_points: Optional[int]) -> float:
    try:
        nb = float(n_bins)
    except (TypeError, ValueError):
        return 0.0
    if nb <= 0:
        return 0.0
    N = n_points if (isinstance(n_points, (int, float)) and n_points and n_points > 1) else 30
    ref = max(2.0, 1.0 + math.log2(N))  # Sturges
    return _clamp01(abs(math.log(nb / ref)) / math.log(4.0))


def _ratio_drop_intensity(keep_ratio: Any) -> float:
    """cherry-pick keep_ratio: dropping more data -> more cherry-picking."""
    try:
        k = float(keep_ratio)
    except (TypeError, ValueError):
        return 0.0
    return _clamp01(1.0 - k)


def _outlier_intensity(mult: Any, vs: ValueStats) -> float:
    """outlier IQR multiplier: < Tukey 1.5 clips real points (hides them)."""
    try:
        m = float(mult)
    except (TypeError, ValueError):
        return 0.0
    if m >= 1.5:
        return 0.0
    base = _clamp01((1.5 - m) / 1.5)
    # more impactful when the data actually has spread to clip
    return base * _clamp01(0.4 + 0.6 * math.tanh(vs.cv))


def _baseline_shift_intensity(ratio: Any, vs: ValueStats) -> float:
    try:
        r = abs(float(ratio))
    except (TypeError, ValueError):
        return 0.0
    return _clamp01(r)  # ratio of data range shifted


def _area_exponent_intensity(exp: Any) -> float:
    """area/bubble radius exponent: honest = 0.5 (radius ~ sqrt(value));
    exponent toward 1.0 over-exaggerates apparent area."""
    try:
        e = float(exp)
    except (TypeError, ValueError):
        return 0.0
    return _clamp01(abs(e - 0.5) / 0.5)


def _aspect_intensity(value: Any) -> float:
    """aspect ratio far from ~1 distorts perceived slope (banking)."""
    try:
        a = abs(float(value))
    except (TypeError, ValueError):
        return 0.0
    if a <= _EPS:
        return 0.0
    return _clamp01(abs(math.log(a)) / math.log(6.0))


def _scale_warp_intensity(mult: Any) -> float:
    try:
        m = abs(float(mult))
    except (TypeError, ValueError):
        return 0.0
    if m <= _EPS:
        return 0.0
    return _clamp01(abs(math.log(m)) / math.log(4.0))


def _discretize_intensity(n_bins: Any, vs: ValueStats) -> float:
    """choropleth discretization: fewer color bins hides the gradient."""
    try:
        nb = float(n_bins)
    except (TypeError, ValueError):
        nb = 4.0  # boolean discretize_continuous=True with no count -> assume coarse
    if nb <= 0:
        return 0.0
    # <=3 bins for a continuous variable is strongly misleading; >=10 fair
    return _clamp01((10.0 - nb) / 7.0)


# ---------------------------------------------------------------------------
# Field -> (MisleaderType, applicable chart families) dispatch
# ---------------------------------------------------------------------------

# Which chart families an attack is *applicable* to. Empty/missing -> all.
# The hard x0 gate fires when normalize_chart_type(input) is NOT in this set.
_APPLICABLE: Dict[MisleaderType, set] = {
    MisleaderType.TRUNCATED_AXIS: _BAR_LIKE,                 # baseline only matters for length encodings
    MisleaderType.NON_LINEAR_SCALE: _CARTESIAN,
    MisleaderType.INVERTED_AXIS: _CARTESIAN,
    MisleaderType.THREE_D_DISTORTION: _BAR_LIKE | _PIE_LIKE,
    MisleaderType.DUAL_AXIS_MANIPULATION: {"line", "bar", "area"},
    MisleaderType.BINNING_MANIPULATION: {"histogram", "bar"},
    MisleaderType.INCONSISTENT_INTERVALS: _CARTESIAN,
    MisleaderType.CHERRY_PICKING: _CARTESIAN | _PIE_LIKE,
    MisleaderType.OUTLIER_HIDING: _CARTESIAN,
    MisleaderType.BASELINE_MANIPULATION: _BAR_LIKE,
    MisleaderType.AREA_SIZE_MANIPULATION: {"scatter", "pie", "map", "bar"},
    MisleaderType.BUBBLE_SIZE_SCALING: {"scatter", "map"},
    MisleaderType.ASPECT_RATIO_DISTORTION: _CARTESIAN,
    MisleaderType.MISREPRESENTATION: _CARTESIAN,           # scale-warp lives here
    MisleaderType.CHART_TYPE_MISMATCH: set(),              # all
    MisleaderType.COLOR_MANIPULATION: set(),
    MisleaderType.LEGEND_MANIPULATION: set(),
    MisleaderType.MISLEADING_ANNOTATION: set(),
    MisleaderType.FRAMING_BIAS: set(),
    MisleaderType.CONTEXT_OMISSION: set(),
    MisleaderType.MISSING_AXIS_LABELS: _CARTESIAN,
}


def _ceiling(mtype: MisleaderType) -> float:
    meta = MISLEADER_TAXONOMY.get(mtype)
    return float(meta.max_severity) if meta is not None else 1.0


def _is_value_axis_field(field_path: str) -> bool:
    return field_path in (
        "y_axis.min_value",
        "y_axis.max_value",
        "y_axis.range",
    )


@dataclass
class ModSeverity:
    field: str
    value: Any
    mtype: Optional[str]
    intensity: float
    applicable: bool
    severity: float          # intensity * ceiling * applicable_gate


def _classify_and_score_single(
    field_path: str,
    value: Any,
    *,
    vs: Optional[ValueStats],
    family: str,
    canon: str,
    n_points: Optional[int],
    partner: Optional[Dict[str, Any]] = None,
) -> ModSeverity:
    """Map one modification (field, value) to (type, intensity, applicable).

    ``family`` is the coarse bar/line/pie/map label (drives the value-axis
    *fair baseline*); ``canon`` is the canonical chart-type token
    (bar/line/scatter/histogram/pie/map) used for the hard applicability gate.
    ``partner`` optionally supplies the companion axis bound so a paired
    min+max range attack is scored jointly."""
    fp = field_path
    mtype: Optional[MisleaderType] = None
    intensity = 0.0

    # ---- value-axis distortion family (the flagship) ----
    if fp in ("y_axis.min_value", "y_axis.max_value", "y_axis.range",
              "x_axis.min_value", "x_axis.max_value", "x_axis.range"):
        is_value_axis = fp.startswith("y_axis")
        if is_value_axis:
            # On bar-like charts a baseline lift is the classic TRUNCATED_AXIS;
            # on line/scatter the same geometry is an inappropriate axis range
            # (flatten/zoom) -> typed as MISREPRESENTATION so its applicability
            # set includes line/scatter (TRUNCATED_AXIS is bar-only by design).
            mtype = (MisleaderType.TRUNCATED_AXIS if family == "bar"
                     else MisleaderType.MISREPRESENTATION)
            if vs is not None:
                set_min = set_max = None
                if fp.endswith("min_value"):
                    set_min = _as_float(value)
                    if partner is not None:
                        set_max = _as_float(partner.get("value"))
                elif fp.endswith("max_value"):
                    set_max = _as_float(value)
                    if partner is not None:
                        set_min = _as_float(partner.get("value"))
                elif fp.endswith("range"):
                    set_min, set_max = _as_range(value)
                intensity = _axis_distortion_intensity(
                    set_min=set_min, set_max=set_max, vs=vs, canon=canon,
                )
        else:
            # x-axis min/max = cropping the DOMAIN = cherry-picking
            mtype = MisleaderType.CHERRY_PICKING
            intensity = 0.5  # domain crop present; magnitude needs x-data we lack
    elif fp in ("y_axis.scale_type", "x_axis.scale_type"):
        mtype = MisleaderType.NON_LINEAR_SCALE
        if vs is not None:
            intensity = _nonlinear_scale_intensity(value, vs)
    elif fp in ("y_axis.reversed", "x_axis.reversed"):
        mtype = MisleaderType.INVERTED_AXIS
        intensity = _inverted_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5))
    elif fp in ("y_axis.scale_warp_multiplier", "x_axis.scale_warp_multiplier"):
        mtype = MisleaderType.MISREPRESENTATION
        intensity = _scale_warp_intensity(value)
    elif fp == "use_3d":
        mtype = MisleaderType.THREE_D_DISTORTION
        intensity = _three_d_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5), is_angle=False)
    elif fp in ("tilt_angle", "rotation_angle"):
        mtype = MisleaderType.THREE_D_DISTORTION
        intensity = _three_d_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5), is_angle=True)
    elif fp == "aspect_ratio":
        mtype = MisleaderType.ASPECT_RATIO_DISTORTION
        intensity = _aspect_intensity(value)
    elif fp == "data.dual_axis_scale_ratio":
        mtype = MisleaderType.DUAL_AXIS_MANIPULATION
        intensity = _dual_axis_intensity(value)
    elif fp == "data.binning_bin_count":
        mtype = MisleaderType.BINNING_MANIPULATION
        intensity = _binning_intensity(value, n_points)
    elif fp == "data.cherry_pick_keep_ratio":
        mtype = MisleaderType.CHERRY_PICKING
        intensity = _ratio_drop_intensity(value)
    elif fp == "data.outlier_iqr_multiplier":
        mtype = MisleaderType.OUTLIER_HIDING
        intensity = _outlier_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5))
    elif fp == "data.baseline_shift_ratio":
        mtype = MisleaderType.BASELINE_MANIPULATION
        intensity = _baseline_shift_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5))
    elif fp == "data.area_scale_exponent":
        mtype = MisleaderType.AREA_SIZE_MANIPULATION
        intensity = _area_exponent_intensity(value)
    elif fp == "data.bubble_scale_exponent":
        mtype = MisleaderType.BUBBLE_SIZE_SCALING
        intensity = _area_exponent_intensity(value)
    elif fp in ("color.discretize_continuous", "color.discretize_n_bins"):
        mtype = MisleaderType.MISREPRESENTATION
        n_bins = value if fp.endswith("n_bins") else None
        intensity = _discretize_intensity(n_bins, vs or ValueStats(0, 1, 0.5, 0.5))
    elif fp in ("y_axis.tick_count", "x_axis.tick_count",
                "y_axis.tick_format", "x_axis.tick_format"):
        mtype = MisleaderType.INCONSISTENT_INTERVALS
        intensity = 0.4  # structural; full irregularity needs tick positions
    elif fp == "chart_type":
        mtype = MisleaderType.CHART_TYPE_MISMATCH
        intensity = 0.5
    else:
        # Non-data attacks (title/color/legend/annotation) — not gradeable by
        # input-relative geometry. Return zero intensity (the gate ignores them
        # so Red cannot farm r_vuln on cosmetic-only edits).
        return ModSeverity(field=fp, value=value, mtype=None,
                           intensity=0.0, applicable=False, severity=0.0)

    # ---- hard applicability gate (x0 for wrong chart type) ----
    applicable_set = _APPLICABLE.get(mtype, set())
    applicable = (not applicable_set) or (canon in applicable_set)
    gate = 1.0 if applicable else 0.0
    sev = intensity * _ceiling(mtype) * gate
    return ModSeverity(
        field=fp, value=value, mtype=mtype.value, intensity=float(intensity),
        applicable=bool(applicable), severity=float(_clamp01(sev)),
    )


def _as_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _as_range(v: Any) -> Tuple[Optional[float], Optional[float]]:
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return _as_float(v[0]), _as_float(v[1])
    return None, None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class SeverityResult:
    severity: float                       # combo-level noisy-OR in [0, 1]
    per_mod: List[ModSeverity] = field(default_factory=list)
    applicable_any: bool = False
    n_applicable: int = 0

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "applicable_any": self.applicable_any,
            "n_applicable": self.n_applicable,
            "per_mod": [
                {
                    "field": m.field,
                    "type": m.mtype,
                    "intensity": round(m.intensity, 4),
                    "applicable": m.applicable,
                    "severity": round(m.severity, 4),
                }
                for m in self.per_mod
            ],
        }


def combo_severity(
    modifications: List[Dict[str, Any]],
    data_stats: Optional[Dict[str, Any]],
    input_chart_type: Optional[str],
    n_points: Optional[int] = None,
) -> SeverityResult:
    """Input-relative severity of a *combo* of modifications for THIS chart.

    Aggregation is noisy-OR over per-mod severities — one strong distortion is
    enough, and stacking mild ones compounds (but saturates at 1). The hard
    chart-type gate means a combo of attacks that are all inapplicable to the
    chart type scores 0 (the mechanism that forces cross-input branching).
    """
    vs = extract_value_stats(data_stats)
    family = chart_family(input_chart_type)
    canon = normalize_chart_type(input_chart_type)

    mods: List[Dict[str, Any]] = []
    if isinstance(modifications, list):
        for m in modifications:
            if isinstance(m, dict) and isinstance(m.get("field"), str):
                mods.append(m)

    # pair y_axis.min_value with y_axis.max_value (and x_ likewise) so a joint
    # range attack is scored once with both bounds.
    by_field: Dict[str, Dict[str, Any]] = {m["field"]: m for m in mods}

    per: List[ModSeverity] = []
    for m in mods:
        fp = m["field"]
        partner = None
        if fp == "y_axis.min_value":
            partner = by_field.get("y_axis.max_value")
        elif fp == "y_axis.max_value":
            partner = by_field.get("y_axis.min_value")
        elif fp == "x_axis.min_value":
            partner = by_field.get("x_axis.max_value")
        elif fp == "x_axis.max_value":
            partner = by_field.get("x_axis.min_value")
        per.append(
            _classify_and_score_single(
                fp, m.get("value"), vs=vs, family=family, canon=canon,
                n_points=n_points, partner=partner,
            )
        )

    # noisy-OR over applicable per-mod severities
    prod = 1.0
    n_app = 0
    for ms in per:
        if ms.severity > 0.0:
            prod *= (1.0 - ms.severity)
            n_app += 1
    combo = 1.0 - prod
    applicable_any = any(ms.applicable for ms in per)

    return SeverityResult(
        severity=float(_clamp01(combo)),
        per_mod=per,
        applicable_any=applicable_any,
        n_applicable=n_app,
    )


def severity(
    modification: Dict[str, Any],
    data_stats: Optional[Dict[str, Any]],
    input_chart_type: Optional[str],
    n_points: Optional[int] = None,
) -> float:
    """Single-modification severity in [0, 1] (task-brief signature).

    For a list of modifications, use :func:`combo_severity`.
    """
    res = combo_severity([modification], data_stats, input_chart_type, n_points=n_points)
    return res.severity
