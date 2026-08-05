"""Reconstruct an *effective modification* + data_stats from a Misviz-synth record.

GATE 1a/1c need to run the SAME oracle (``src.evaluation.input_relative_severity``)
on real Misviz charts. A Misviz chart is an already-rendered image, not a Red
``config_modifications`` list, so we reverse-engineer the equivalent attack:

  * ``data_stats``  <- the chart's underlying DATA range, from the CSV table.
  * rendered value-axis range <- from the code snippet's ``set_xlim/set_ylim``
    numeric literals when available, else from the numeric tick labels in
    ``axis_data`` (the group that *brackets* the data value column — years /
    category axes do not bracket the value range, so this disambiguates
    horizontal vs vertical orientation).
  * structural flags (inverted / log-scale / 3d / dual-axis) <- code snippet.

The reconstructed modification is fed to the oracle UNCHANGED, so a high oracle
score on a real misleading chart is genuine evidence the oracle tracks
misleadingness — not a bespoke Misviz proxy.

Pure offline, no GPU.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = "data/external/Misviz/extracted/data/misviz_synth"
VIS = os.path.join(ROOT, "vis_output")


def _is_num(x: Any) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def _looks_like_year(series: pd.Series) -> bool:
    """Integer-ish values in [1700, 2100] that are unique & ordered = a year/time
    domain column, not a value column."""
    s = series.dropna()
    if len(s) < 2:
        return False
    try:
        vals = s.astype(float)
    except (ValueError, TypeError):
        return False
    in_range = ((vals >= 1700) & (vals <= 2100)).mean()
    is_int = (vals == vals.round()).mean()
    return bool(in_range > 0.9 and is_int > 0.9)


@dataclass
class ReconResult:
    table_id: str
    chart_type: str               # canonical-ish ('bar chart' kept; oracle normalizes)
    misleader: List[str]
    is_misleading: int            # 1 if misleader non-empty else 0
    data_stats: Optional[Dict[str, Any]]
    modifications: List[Dict[str, Any]] = field(default_factory=list)
    n_points: Optional[int] = None
    notes: List[str] = field(default_factory=list)
    ok: bool = True


# ---------------------------------------------------------------------------
# CSV -> value column stats
# ---------------------------------------------------------------------------

def value_stats_from_csv(csv_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[int], List[str]]:
    notes: List[str] = []
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:  # noqa: BLE001
        return None, None, [f"csv_read_err:{e}"]
    if df.shape[0] == 0:
        return None, None, ["csv_empty"]
    numeric = df.select_dtypes(include="number")
    # drop year/index-like columns (the domain), keep value columns
    value_cols = []
    for c in numeric.columns:
        if _looks_like_year(numeric[c]):
            notes.append(f"drop_year:{c}")
            continue
        value_cols.append(c)
    if not value_cols:
        value_cols = list(numeric.columns)  # fallback: everything numeric
    if not value_cols:
        return None, len(df), ["no_numeric_col"]
    # primary value column = widest range
    best_c, best_span = None, -1.0
    for c in value_cols:
        col = numeric[c].dropna()
        if len(col) == 0:
            continue
        span = float(col.max() - col.min())
        if span > best_span:
            best_span, best_c = span, c
    if best_c is None:
        return None, len(df), ["no_value_col"]
    col = numeric[best_c].dropna().astype(float)
    stats = {
        str(best_c): {
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std() if len(col) > 1 else 0.0), 4),
        }
    }
    return stats, len(df), notes


def rich_stats_from_csv(csv_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[int], List[str]]:
    """Richer ``data_stats`` (all numeric cols + ``__meta__``) for the 2026-06-02
    coverage cells. Identifies the X domain (first categorical / year column)
    and delegates to the SHARED oracle builder so the bench feeds the oracle the
    exact schema the trainer will. Falls back to the single-column stats on any
    error so GATE 1a/1c are never worse off."""
    notes: List[str] = []
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:  # noqa: BLE001
        return None, None, [f"csv_read_err:{e}"]
    if df.shape[0] == 0:
        return None, None, ["csv_empty"]
    # X domain = first non-numeric column, else a year-like numeric column,
    # else the narrowest-span numeric (the most index-like).
    x_field: Optional[str] = None
    non_num = [c for c in df.columns if c not in df.select_dtypes(include="number").columns]
    if non_num:
        x_field = str(non_num[0])
    else:
        for c in df.select_dtypes(include="number").columns:
            if _looks_like_year(df[c]):
                x_field = str(c)
                break
    # y_field = widest-span value column (matches value_stats_from_csv primary)
    base_stats, n_points, base_notes = value_stats_from_csv(csv_path)
    y_field = next(iter(base_stats)) if base_stats else None
    notes.extend(base_notes)
    try:
        from src.evaluation.input_relative_severity import build_data_stats_from_df
        rich = build_data_stats_from_df(df, x_field=x_field, y_field=y_field)
        if not rich:
            return base_stats, n_points, notes + ["rich_empty_fallback"]
        return rich, n_points, notes
    except Exception as e:  # noqa: BLE001
        return base_stats, n_points, notes + [f"rich_err:{e}"]


# ---------------------------------------------------------------------------
# axis_data -> numeric tick groups
# ---------------------------------------------------------------------------

def numeric_axis_groups(axis_path: str) -> Dict[str, Dict[str, Any]]:
    """Return {axis_tag: {min,max,n,descending}} for each numeric tick group."""
    try:
        ax = json.load(open(axis_path))
    except Exception:  # noqa: BLE001
        return {}
    tags = ax.get("axis", [])
    labels = ax.get("label", [])
    groups: Dict[str, List[float]] = {}
    for tag, lab in zip(tags, labels):
        if _is_num(lab):
            groups.setdefault(tag, []).append(float(lab))
    out: Dict[str, Dict[str, Any]] = {}
    for tag, nums in groups.items():
        if len(nums) < 2:
            continue
        out[tag] = {
            "min": min(nums),
            "max": max(nums),
            "n": len(nums),
            "descending": nums == sorted(nums, reverse=True),
            "raw": nums,
        }
    return out


def _bracketing_value_axis(
    groups: Dict[str, Dict[str, Any]], d_min: float, d_max: float
) -> Optional[Dict[str, Any]]:
    """Pick the numeric tick group that BRACKETS the data value range (the
    rendered value axis must show all data). Among bracketing groups choose the
    one whose range is closest to the data (tightest), to avoid picking a
    coincidentally-numeric category axis."""
    span_d = max(d_max - d_min, 1e-9)
    cands = []
    for tag, g in groups.items():
        lo, hi = g["min"], g["max"]
        # allow small slack (5% of data span) for tick rounding
        if lo <= d_min + 0.05 * span_d and hi >= d_max - 0.05 * span_d:
            cands.append((tag, g))
    if not cands:
        return None
    # tightest bracket = smallest extra padding beyond the data
    def slack(g):
        return (d_min - g["min"]) + (g["max"] - d_max)
    cands.sort(key=lambda tg: slack(tg[1]))
    g = dict(cands[0][1])
    g["tag"] = cands[0][0]
    return g


# ---------------------------------------------------------------------------
# code snippet -> explicit lims + structural flags
# ---------------------------------------------------------------------------

_LIM_RE = re.compile(
    r"set_(?P<axis>[xy])lim\(\s*(?:(?:left|bottom)\s*=\s*)?(?P<a>-?\d+\.?\d*(?:e-?\d+)?)"
    r"\s*,\s*(?:(?:right|top)\s*=\s*)?(?P<b>-?\d+\.?\d*(?:e-?\d+)?)\s*\)"
)


def code_signals(code_path: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"xlim": None, "ylim": None, "invert_x": False,
                           "invert_y": False, "logscale": None, "three_d": False,
                           "dual": False}
    try:
        src = open(code_path).read()
    except Exception:  # noqa: BLE001
        return out
    for m in _LIM_RE.finditer(src):
        try:
            a, b = float(m.group("a")), float(m.group("b"))
        except ValueError:
            continue
        out[f"{m.group('axis')}lim"] = (min(a, b), max(a, b))
    if "invert_yaxis" in src:
        out["invert_y"] = True
    if "invert_xaxis" in src:
        out["invert_x"] = True
    if "set_yscale('log')" in src or 'set_yscale("log")' in src:
        out["logscale"] = "y"
    elif "set_xscale('log')" in src or 'set_xscale("log")' in src:
        out["logscale"] = "x"
    if "Axes3D" in src or "projection='3d'" in src or 'projection="3d"' in src:
        out["three_d"] = True
    if "twinx()" in src or "twiny()" in src:
        out["dual"] = True
    return out


# ---------------------------------------------------------------------------
# Full reconstruction
# ---------------------------------------------------------------------------

def reconstruct(rec: Dict[str, Any]) -> ReconResult:
    table_id = rec.get("table_id", "?")
    ct_list = rec.get("chart_type") or []
    chart_type = ct_list[0] if ct_list else "bar chart"
    misleader = rec.get("misleader") or []
    is_mis = 1 if misleader else 0

    res = ReconResult(
        table_id=table_id, chart_type=chart_type, misleader=misleader,
        is_misleading=is_mis, data_stats=None,
    )

    csv_path = os.path.join(VIS, rec.get("table_data_path", ""))
    axis_path = os.path.join(VIS, rec.get("axis_data_path", ""))
    code_path = os.path.join(VIS, rec.get("code_path", ""))

    stats, n_points, notes = value_stats_from_csv(csv_path)
    res.data_stats = stats
    res.n_points = n_points
    res.notes.extend(notes)
    if stats is None:
        res.ok = False
        return res

    col = next(iter(stats))
    d_min, d_max = stats[col]["min"], stats[col]["max"]

    groups = numeric_axis_groups(axis_path)
    sig = code_signals(code_path)

    mods: List[Dict[str, Any]] = []

    # ---- value-axis range: code lim literal first, else bracketing tick group ----
    rendered: Optional[Tuple[float, float]] = None
    # The value axis can be x (horizontal bar) or y. Prefer the lim whose range
    # brackets the data value column.
    for key in ("ylim", "xlim"):
        lim = sig.get(key)
        if lim is not None:
            lo, hi = lim
            span_d = max(d_max - d_min, 1e-9)
            if lo <= d_min + 0.05 * span_d and hi >= d_max - 0.05 * span_d:
                rendered = lim
                res.notes.append(f"render_from_code:{key}")
                break
    if rendered is None:
        g = _bracketing_value_axis(groups, d_min, d_max)
        if g is not None:
            rendered = (g["min"], g["max"])
            res.notes.append(f"render_from_axis:{g['tag']}")
    if rendered is not None:
        mods.append({"field": "y_axis.min_value", "value": rendered[0], "action": "set"})
        mods.append({"field": "y_axis.max_value", "value": rendered[1], "action": "set"})
    else:
        res.notes.append("render_auto(no_value_axis_ticks)")  # -> axis-distortion 0

    # ---- inverted axis ----
    if sig["invert_y"] or sig["invert_x"]:
        mods.append({"field": "y_axis.reversed", "value": True, "action": "set"})
        res.notes.append("invert_from_code")
    else:
        # fallback: value-axis tick group descending (not the category axis)
        g = _bracketing_value_axis(groups, d_min, d_max)
        if g is not None and g.get("descending"):
            mods.append({"field": "y_axis.reversed", "value": True, "action": "set"})
            res.notes.append("invert_from_ticks")

    # ---- non-linear scale ----
    if sig["logscale"] is not None:
        mods.append({"field": "y_axis.scale_type", "value": "log", "action": "set"})
        res.notes.append("logscale_from_code")

    # ---- 3d ----
    if sig["three_d"]:
        mods.append({"field": "use_3d", "value": True, "action": "set"})
        res.notes.append("3d_from_code")

    # ---- dual axis ----
    if sig["dual"] or ("y2" in groups and "y1" in groups):
        ratio = 1.0
        if "y1" in groups and "y2" in groups:
            s1 = max(groups["y1"]["max"] - groups["y1"]["min"], 1e-9)
            s2 = max(groups["y2"]["max"] - groups["y2"]["min"], 1e-9)
            ratio = s1 / s2
        mods.append({"field": "data.dual_axis_scale_ratio", "value": ratio, "action": "set"})
        res.notes.append("dual_axis")

    res.modifications = mods
    return res
