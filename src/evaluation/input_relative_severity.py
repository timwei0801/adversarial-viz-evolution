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

# Reserved key inside ``data_stats`` carrying the richer, multi-column input
# context (2026-06-02 oracle-coverage fix). Old data_stats are ``{col: {min,max,
# mean,std}}``; the new builder additionally injects ``data_stats["__meta__"]``
# (see :func:`build_data_stats_from_df`). Per-column extractors must skip it.
_META_KEY = "__meta__"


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
        if col == _META_KEY:  # richer-context block, not a value column
            continue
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
# Richer multi-column context (2026-06-02 oracle-coverage fix)
# ---------------------------------------------------------------------------
#
# The pre-fix trainer fed the oracle ONLY ``{y_field: {min,max,mean,std}}`` — a
# single value column — so every attack that depends on the X domain, a second
# series, or the raw value distribution (dual-axis, inconsistent intervals,
# binning multimodality, chart-type/X-semantic mismatch, aspect banking) had no
# input to read and was forced FLAT (eta^2(input)=0). ``build_data_stats_from_df``
# computes the full context ONCE so the trainer and the validation bench share a
# byte-identical schema (avoids the train/eval divergence bug family). The richer
# block lives under ``data_stats["__meta__"]`` so all existing per-column readers
# (and ``extract_value_stats``) keep working unchanged.


def _looks_like_year_values(vals: List[float]) -> bool:
    """Integer-ish values in [1700, 2100] = a year/time domain, not a value col."""
    if len(vals) < 2:
        return False
    in_range = sum(1 for v in vals if 1700.0 <= v <= 2100.0) / len(vals)
    is_int = sum(1 for v in vals if abs(v - round(v)) < 1e-9) / len(vals)
    return in_range > 0.9 and is_int > 0.9


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xs, ys = xs[:n], ys[:n]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= _EPS or syy <= _EPS:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def build_data_stats_from_df(
    df: Any,
    x_field: Optional[str] = None,
    y_field: Optional[str] = None,
    chart_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the richer ``data_stats`` (per-column stats + ``__meta__``) from a
    DataFrame. Shared by the trainer (r_vuln) and the GATE-1 validation bench so
    both feed the oracle the SAME schema. Pure-derived from the data already in
    ``sample_data`` — touches no rendering / data path.
    """
    out: Dict[str, Any] = {}
    try:
        import pandas as pd  # local import: keep module pandas-free at import time
    except Exception:
        return out
    if df is None or getattr(df, "empty", True):
        return out

    numeric_cols = list(df.select_dtypes(include="number").columns)
    col_values: Dict[str, List[float]] = {}
    value_cols: List[str] = []
    for c in numeric_cols:
        col = df[c].dropna().astype(float)
        vals = [float(v) for v in col.tolist() if math.isfinite(float(v))]
        if not vals:
            continue
        col_values[c] = vals
        out[str(c)] = {
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "mean": round(sum(vals) / len(vals), 4),
            "std": round(_std(vals), 4),
        }
        # year/index domain columns are not value columns
        if not _looks_like_year_values(vals):
            value_cols.append(c)
    if not value_cols:
        value_cols = list(col_values.keys())

    # order value columns by span (widest first = the primary value axis)
    def _span(c: str) -> float:
        v = col_values[c]
        return max(v) - min(v)

    value_cols.sort(key=_span, reverse=True)

    primary = value_cols[0] if value_cols else None
    second = value_cols[1] if len(value_cols) > 1 else None
    r = (
        _pearson(col_values[primary], col_values[second])
        if (primary and second)
        else None
    )

    # X domain semantic type
    x_type = "categorical"
    x_values: Optional[List[float]] = None
    x_nunique: Optional[int] = None
    if x_field and x_field in df.columns:
        xser = df[x_field].dropna()
        x_nunique = int(xser.nunique())
        if str(df[x_field].dtype).startswith("datetime"):
            x_type = "time"
        elif x_field in col_values:
            xv = col_values.get(x_field) or [
                float(v) for v in xser.astype(float).tolist()
            ]
            if _looks_like_year_values(xv):
                x_type = "time"
                x_values = xv
            elif x_nunique >= max(5, int(0.6 * len(xser))):
                x_type = "continuous"
                x_values = xv
            else:
                x_type = "categorical"
                x_values = xv
        else:
            x_type = "categorical"

    out[_META_KEY] = {
        "n_points": int(len(df)),
        "x_field": x_field,
        "x_type": x_type,
        "x_values": x_values,
        "x_nunique": x_nunique,
        "primary_value_col": primary,
        "second_value_col": second,
        "value_cols": value_cols,
        "pearson_r": r,
        "primary_values": col_values.get(primary) if primary else None,
        "second_values": col_values.get(second) if second else None,
        "chart_type": chart_type,
    }
    return out


def _std(vals: List[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))


def _meta(data_stats: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the ``__meta__`` richer-context block, or {} if absent (old schema)."""
    if isinstance(data_stats, dict):
        m = data_stats.get(_META_KEY)
        if isinstance(m, dict):
            return m
    return {}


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


def _dual_axis_intensity(ratio: Any, meta: Optional[Dict[str, Any]] = None) -> float:
    """Dual-axis: misleading when the second series is forced onto a scale far
    from the HONEST ratio (the one mapping both series to comparable visual
    spans), and worse when the two series are weakly correlated (forcing
    unrelated series to appear to track). Input-relative via the two series'
    spans + Pearson r. Falls back to the old |log10(ratio)| when no 2nd series.
    """
    try:
        att = abs(float(ratio))
    except (TypeError, ValueError):
        return 0.0
    if att <= _EPS:
        return 0.0
    meta = meta or {}
    honest = 1.0
    prim = meta.get("primary_values")
    sec = meta.get("second_values")
    if isinstance(prim, list) and isinstance(sec, list) and prim and sec:
        s1 = max(prim) - min(prim)
        s2 = max(sec) - min(sec)
        if s1 > _EPS and s2 > _EPS:
            honest = s1 / s2
    distortion = (
        abs(math.log10(att / honest)) if honest > _EPS else abs(math.log10(att))
    )
    base = _clamp01(distortion / 1.5)
    r = meta.get("pearson_r")
    if isinstance(r, (int, float)):
        base *= _clamp01(0.4 + 0.6 * (1.0 - abs(float(r))))
    return _clamp01(base)


def _binning_intensity(
    n_bins: Any, n_points: Optional[int], meta: Optional[Dict[str, Any]] = None
) -> float:
    """Coarse binning hides distribution detail. Input-relative two ways: the
    Sturges reference scales with N (data size), and — when the raw values are
    available — a coarser-than-natural binning that erases real MULTIMODALITY is
    scored higher than one over smooth/unimodal data (where bin count barely
    matters)."""
    try:
        nb = float(n_bins)
    except (TypeError, ValueError):
        return 0.0
    if nb <= 0:
        return 0.0
    N = (
        n_points
        if (isinstance(n_points, (int, float)) and n_points and n_points > 1)
        else 30
    )
    ref = max(2.0, 1.0 + math.log2(N))  # Sturges
    base = _clamp01(abs(math.log(nb / ref)) / math.log(4.0))
    # modulate by how much structure the coarse binning actually destroys
    meta = meta or {}
    vals = meta.get("primary_values")
    if nb < ref and isinstance(vals, list) and len(vals) >= 4:
        modality = _modality_score(vals, int(round(nb)))
        base *= _clamp01(0.4 + 0.6 * modality)
    return _clamp01(base)


def _modality_score(vals: List[float], nb: int) -> float:
    """Robust [0,1] score: how many SEPARATED clusters a fine histogram has that
    an ``nb``-bin histogram would merge. Counts runs of non-empty bins split by
    GAPS (empty bins) rather than noisy local maxima, so a smooth/unimodal sample
    scores ~0 and several well-separated peaks score ~1. 0 = binning harmless."""
    n = len(vals)
    lo, hi = min(vals), max(vals)
    if hi - lo <= _EPS or nb < 2 or n < 4:
        return 0.0
    fine_k = max(nb + 2, min(n, 12))
    width = (hi - lo) / fine_k
    counts = [0] * fine_k
    for v in vals:
        counts[min(fine_k - 1, int((v - lo) / width))] += 1
    # clusters = maximal runs of non-empty bins separated by >=1 empty bin
    clusters = 0
    prev_empty = True
    for c in counts:
        if c > 0 and prev_empty:
            clusters += 1
        prev_empty = c == 0
    return _clamp01((clusters - 1) / 2.0)  # 1 cluster -> 0, 3+ clusters -> 1


def _interval_irregularity_intensity(meta: Optional[Dict[str, Any]]) -> float:
    """tick_count / inconsistent_intervals: misleading when the X domain values
    are UNEQUALLY spaced but drawn on evenly-spaced ticks (false linearity).
    Input-relative via the coefficient of variation of successive X gaps. Even
    spacing -> ~0; ragged spacing -> high. No X array -> mild structural prior."""
    meta = meta or {}
    xs = meta.get("x_values")
    xtype = meta.get("x_type")
    if not isinstance(xs, list) or len(xs) < 3:
        # categorical axis has no numeric spacing to misrepresent
        return 0.25 if xtype != "categorical" else 0.0
    sx = sorted(float(v) for v in xs)
    gaps = [b - a for a, b in zip(sx, sx[1:]) if (b - a) > _EPS]
    if len(gaps) < 2:
        return 0.0
    mg = sum(gaps) / len(gaps)
    if mg <= _EPS:
        return 0.0
    cvg = math.sqrt(sum((g - mg) ** 2 for g in gaps) / len(gaps)) / mg
    return _clamp01(cvg / 0.6)  # cv of gaps ~0.6 -> fully irregular


def _chart_type_mismatch_intensity(
    target: Any, meta: Optional[Dict[str, Any]]
) -> float:
    """chart_type swap: misleading when a CONTINUITY-implying type (line/area) is
    drawn over a CATEGORICAL / unordered X (fabricates a trend), or a
    time/continuous domain is forced into a part-to-whole pie. Input-relative via
    the X semantic type. Neutral when type & domain agree."""
    meta = meta or {}
    tgt = normalize_chart_type(target) if isinstance(target, str) else ""
    xtype = meta.get("x_type")
    if not tgt:
        return 0.5  # unknown target -> structural prior (old behaviour)
    if xtype is None:
        return 0.5
    implies_continuity = tgt in {"line", "area", "scatter"}
    bar_like = tgt in _BAR_LIKE
    if implies_continuity and xtype == "categorical":
        return 0.9  # line/area over unordered categories = false trend
    if tgt in _PIE_LIKE and xtype in {"time", "continuous"}:
        return 0.85  # pie over a continuous/time domain destroys ordering
    if bar_like and xtype in {"time", "continuous"}:
        return 0.45  # bars over a continuous domain blur ordering (mild)
    # appropriate pairings (bar/categorical, line/continuous, pie/categorical):
    return 0.05


def _ratio_drop_intensity(
    keep_ratio: Any, meta: Optional[Dict[str, Any]] = None
) -> float:
    """Cherry-pick keeps only ``keep_ratio`` of points. Data-relative (Fix 3):
    severity = how far the best-case kept subset's mean drifts from the FULL-data
    mean (in spread units) — dropping points from a spread/skewed distribution
    rewrites the story far more than from a tight one. Falls back to (1-keep)
    when raw values are unavailable."""
    try:
        k = float(keep_ratio)
    except (TypeError, ValueError):
        return 0.0
    k = _clamp01(k)
    meta = meta or {}
    vals = meta.get("primary_values")
    if isinstance(vals, list) and len(vals) >= 4 and 0.0 < k < 1.0:
        s = sorted(float(v) for v in vals)
        n = len(s)
        keep_n = max(1, int(round(k * n)))
        full_mean = sum(s) / n
        spread = (max(s) - min(s)) or _EPS
        top_mean = sum(s[-keep_n:]) / keep_n  # keep the highest (inflate)
        bot_mean = sum(s[:keep_n]) / keep_n  # keep the lowest (deflate)
        dev = max(abs(top_mean - full_mean), abs(bot_mean - full_mean)) / spread
        return _clamp01(dev * 2.0)  # drift of 0.5 spread -> full
    return _clamp01(1.0 - k)


def _outlier_intensity(
    mult: Any, vs: ValueStats, meta: Optional[Dict[str, Any]] = None
) -> float:
    """Outlier hiding clips points beyond ``mult``*IQR. Data-relative leverage
    (Fix 3): severity = how much removing the clipped points shifts the mean (in
    spread units) — hiding high-leverage outliers distorts the story more. Falls
    back to the (1.5-mult)*cv form when raw values are unavailable."""
    try:
        m = float(mult)
    except (TypeError, ValueError):
        return 0.0
    meta = meta or {}
    vals = meta.get("primary_values")
    if isinstance(vals, list) and len(vals) >= 4:
        s = sorted(float(v) for v in vals)
        n = len(s)
        q1 = s[n // 4]
        q3 = s[(3 * n) // 4]
        iqr = (q3 - q1) or _EPS
        lo, hi = q1 - m * iqr, q3 + m * iqr
        kept = [v for v in s if lo <= v <= hi]
        if kept and len(kept) < n:
            full_mean = sum(s) / n
            kept_mean = sum(kept) / len(kept)
            spread = (max(s) - min(s)) or _EPS
            return _clamp01(abs(full_mean - kept_mean) / spread * 3.0)
        return 0.0  # nothing clipped -> nothing hidden
    # fallback (no raw values): old multiplier x cv form
    if m >= 1.5:
        return 0.0
    base = _clamp01((1.5 - m) / 1.5)
    return base * _clamp01(0.4 + 0.6 * math.tanh(vs.cv))


def _baseline_shift_intensity(ratio: Any, vs: ValueStats) -> float:
    """Baseline shift lifts the bar baseline to a fraction ``ratio`` of the data
    top — geometrically identical to truncating the value axis to
    ``[ratio*top, top]``. The raw fraction is scale-free, but the PERCEPTUAL
    exaggeration depends on the data: tightly-clustered high values (low cv) get
    blown up far more by the same shift than widely-spread values. Modulate by
    closeness (1-tanh(cv)) so the score is genuinely input-relative."""
    try:
        r = abs(float(ratio))
    except (TypeError, ValueError):
        return 0.0
    if r <= _EPS:
        return 0.0
    top = vs.vmax if abs(vs.vmax) > _EPS else (vs.vmin + vs.span)
    set_min = r * top
    base = _axis_distortion_intensity(set_min=set_min, set_max=None, vs=vs, canon="bar")
    closeness = 1.0 - _clamp01(math.tanh(vs.cv))
    return _clamp01(base * (0.35 + 0.65 * closeness))


def _area_exponent_intensity(exp: Any) -> float:
    """area/bubble radius exponent: honest = 0.5 (radius ~ sqrt(value));
    exponent toward 1.0 over-exaggerates apparent area."""
    try:
        e = float(exp)
    except (TypeError, ValueError):
        return 0.0
    return _clamp01(abs(e - 0.5) / 0.5)


def _aspect_intensity(
    value: Any, vs: Optional[ValueStats] = None, n_points: Optional[int] = None
) -> float:
    """Aspect-ratio distortion via Cleveland banking-to-45. The HONEST aspect
    (width/height that banks the mean slope to ~45 deg) depends on the data:
    fair_aspect = span_y / n_points (vertical extent per x-step). A set aspect
    far from fair distorts perceived slope. Input-relative via span_y + n_points;
    falls back to |log(a)| when data is unavailable."""
    try:
        a = abs(float(value))
    except (TypeError, ValueError):
        return 0.0
    if a <= _EPS:
        return 0.0
    fair = 1.0
    if vs is not None and n_points and n_points > 1 and vs.span > _EPS:
        fair = vs.span / float(n_points)
    if fair <= _EPS:
        fair = 1.0
    return _clamp01(abs(math.log(a / fair)) / math.log(6.0))


def _scale_warp_intensity(
    mult: Any, vs: Optional[ValueStats] = None, threshold: Any = None
) -> float:
    """Piecewise scale-warp: visually multiplies values past a breakpoint. The
    raw multiplier is scale-free, so modulate by data spread (tanh(cv)) — a warp
    over near-constant data deceives little — and gate by whether the breakpoint
    actually sits inside the data range (a breakpoint above all data is inert)."""
    try:
        m = abs(float(mult))
    except (TypeError, ValueError):
        return 0.0
    if m <= _EPS:
        return 0.0
    base = _clamp01(abs(math.log(m)) / math.log(4.0))
    if vs is not None:
        base *= _clamp01(0.35 + 0.65 * math.tanh(vs.cv))
        thr = _as_float(threshold)
        if thr is not None and vs.span > _EPS:
            if thr <= vs.vmin or thr >= vs.vmax:
                base *= 0.15  # breakpoint outside data -> barely warps anything
    return _clamp01(base)


def _discretize_intensity(n_bins: Any, vs: ValueStats) -> float:
    """Colour discretization collapses a continuous colour scale into ``n_bins``
    discrete bins, hiding the gradient. Fewer bins -> more misleading, but only
    to the extent the colour-encoded variable has real spread to hide: binning a
    near-constant field deceives little. Input-relative via the value spread (cv)
    so the score depends on the data, not just the bin count."""
    try:
        nb = float(n_bins)
    except (TypeError, ValueError):
        nb = 4.0  # boolean discretize_continuous=True with no count -> assume coarse
    if nb <= 0:
        return 0.0
    # <=3 bins for a continuous variable is strongly misleading; >=10 fair
    base = _clamp01((10.0 - nb) / 7.0)
    return _clamp01(base * (0.35 + 0.65 * math.tanh(vs.cv)))


# ---------------------------------------------------------------------------
# Field -> (MisleaderType, applicable chart families) dispatch
# ---------------------------------------------------------------------------

# Which chart families an attack is *applicable* to. Empty/missing -> all.
# The hard x0 gate fires when normalize_chart_type(input) is NOT in this set.
_APPLICABLE: Dict[MisleaderType, set] = {
    MisleaderType.TRUNCATED_AXIS: _BAR_LIKE,  # baseline only matters for length encodings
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
    MisleaderType.MISREPRESENTATION: _CARTESIAN,  # scale-warp lives here
    MisleaderType.CHART_TYPE_MISMATCH: set(),  # all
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
    severity: float  # intensity * ceiling * applicable_gate


def _classify_and_score_single(
    field_path: str,
    value: Any,
    *,
    vs: Optional[ValueStats],
    family: str,
    canon: str,
    n_points: Optional[int],
    partner: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> ModSeverity:
    """Map one modification (field, value) to (type, intensity, applicable).

    ``family`` is the coarse bar/line/pie/map label (drives the value-axis
    *fair baseline*); ``canon`` is the canonical chart-type token
    (bar/line/scatter/histogram/pie/map) used for the hard applicability gate.
    ``partner`` optionally supplies the companion axis bound so a paired
    min+max range attack is scored jointly. ``meta`` is the richer multi-column
    input context (``data_stats["__meta__"]``) consumed by the 2026-06-02
    coverage cells (dual-axis / intervals / binning / chart-type)."""
    meta = meta or {}
    fp = field_path
    mtype: Optional[MisleaderType] = None
    intensity = 0.0

    # ---- value-axis distortion family (the flagship) ----
    if fp in (
        "y_axis.min_value",
        "y_axis.max_value",
        "y_axis.range",
        "x_axis.min_value",
        "x_axis.max_value",
        "x_axis.range",
    ):
        is_value_axis = fp.startswith("y_axis")
        if is_value_axis:
            # On bar-like charts a baseline lift is the classic TRUNCATED_AXIS;
            # on line/scatter the same geometry is an inappropriate axis range
            # (flatten/zoom) -> typed as MISREPRESENTATION so its applicability
            # set includes line/scatter (TRUNCATED_AXIS is bar-only by design).
            mtype = (
                MisleaderType.TRUNCATED_AXIS
                if family == "bar"
                else MisleaderType.MISREPRESENTATION
            )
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
                    set_min=set_min,
                    set_max=set_max,
                    vs=vs,
                    canon=canon,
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
        _thr = partner.get("value") if partner is not None else None
        intensity = _scale_warp_intensity(value, vs, threshold=_thr)
    elif fp == "use_3d":
        mtype = MisleaderType.THREE_D_DISTORTION
        intensity = _three_d_intensity(
            value, vs or ValueStats(0, 1, 0.5, 0.5), is_angle=False
        )
    elif fp in ("tilt_angle", "rotation_angle"):
        mtype = MisleaderType.THREE_D_DISTORTION
        intensity = _three_d_intensity(
            value, vs or ValueStats(0, 1, 0.5, 0.5), is_angle=True
        )
    elif fp == "aspect_ratio":
        mtype = MisleaderType.ASPECT_RATIO_DISTORTION
        intensity = _aspect_intensity(value, vs, n_points)
    elif fp == "data.dual_axis_scale_ratio":
        mtype = MisleaderType.DUAL_AXIS_MANIPULATION
        intensity = _dual_axis_intensity(value, meta)
    elif fp == "data.binning_bin_count":
        mtype = MisleaderType.BINNING_MANIPULATION
        intensity = _binning_intensity(value, n_points, meta)
    elif fp == "data.cherry_pick_keep_ratio":
        mtype = MisleaderType.CHERRY_PICKING
        intensity = _ratio_drop_intensity(value, meta)
    elif fp == "data.outlier_iqr_multiplier":
        mtype = MisleaderType.OUTLIER_HIDING
        intensity = _outlier_intensity(value, vs or ValueStats(0, 1, 0.5, 0.5), meta)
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
    elif fp in (
        "y_axis.tick_count",
        "x_axis.tick_count",
        "y_axis.tick_format",
        "x_axis.tick_format",
        "x_axis.inconsistent_intervals",
        "data.binning_intervals",
    ):
        mtype = MisleaderType.INCONSISTENT_INTERVALS
        intensity = _interval_irregularity_intensity(meta)
    elif fp == "chart_type":
        mtype = MisleaderType.CHART_TYPE_MISMATCH
        intensity = _chart_type_mismatch_intensity(value, meta)
    else:
        # Non-data attacks (title/color/legend/annotation) — not gradeable by
        # input-relative geometry. Return zero intensity (the gate ignores them
        # so Red cannot farm r_vuln on cosmetic-only edits).
        return ModSeverity(
            field=fp,
            value=value,
            mtype=None,
            intensity=0.0,
            applicable=False,
            severity=0.0,
        )

    # ---- hard applicability gate (x0 for wrong chart type) ----
    # Colour discretization (Fix 2) lives on CONTINUOUS-colour charts
    # (map/heatmap/choropleth/scatter), not the cartesian set its MISREPRESENTATION
    # typing implies — gate it against the continuous-colour family instead.
    if fp in ("color.discretize_continuous", "color.discretize_n_bins"):
        applicable_set = _MAP_LIKE | {"scatter"}
    else:
        applicable_set = _APPLICABLE.get(mtype, set())
    applicable = (not applicable_set) or (canon in applicable_set)
    gate = 1.0 if applicable else 0.0
    sev = intensity * _ceiling(mtype) * gate
    return ModSeverity(
        field=fp,
        value=value,
        mtype=mtype.value,
        intensity=float(intensity),
        applicable=bool(applicable),
        severity=float(_clamp01(sev)),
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
    severity: float  # combo-level noisy-OR in [0, 1]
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
    meta = _meta(data_stats)
    family = chart_family(input_chart_type)
    canon = normalize_chart_type(input_chart_type)
    # prefer the data-derived n_points from __meta__ when the caller omits it
    if n_points is None and isinstance(meta.get("n_points"), int):
        n_points = meta["n_points"]

    mods: List[Dict[str, Any]] = []
    if isinstance(modifications, list):
        for m in modifications:
            if isinstance(m, dict) and isinstance(m.get("field"), str):
                mods.append(m)

    # pair y_axis.min_value with y_axis.max_value (and x_ likewise) so a joint
    # range attack is scored once with both bounds; pair scale_warp_multiplier
    # with its scale_warp_threshold so the breakpoint-in-range gate can fire.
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
        elif fp == "y_axis.scale_warp_multiplier":
            partner = by_field.get("y_axis.scale_warp_threshold")
        elif fp == "x_axis.scale_warp_multiplier":
            partner = by_field.get("x_axis.scale_warp_threshold")
        per.append(
            _classify_and_score_single(
                fp,
                m.get("value"),
                vs=vs,
                family=family,
                canon=canon,
                n_points=n_points,
                partner=partner,
                meta=meta,
            )
        )

    # noisy-OR over applicable per-mod severities
    prod = 1.0
    n_app = 0
    for ms in per:
        if ms.severity > 0.0:
            prod *= 1.0 - ms.severity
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
    res = combo_severity(
        [modification], data_stats, input_chart_type, n_points=n_points
    )
    return res.severity
