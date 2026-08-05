"""Deterministic baseline-chart builder for real data tables.

Background
----------
The trainer's :meth:`AdversarialTrainer._create_baseline_chart` *randomises*
chart type and field selection (intentionally — it diversifies SFT negative
prompts).  For the red-combo pipeline (Step B) and the manipulator validation
bench (Step C) we instead need a **deterministic, chart-type-honouring** builder
that turns a real data table (e.g. a Misviz ``data_tables/*.csv``) into a clean,
*non-misleading* :class:`ChartConfig` with sensible field roles and a fair
Y-axis.

This is the "baseline" (clean) chart that the Red manipulators then distort.
Keeping it deterministic means the validation matrix and the pipeline tests are
reproducible.

It is pure config construction — it touches no rendering or training path and
imports nothing heavy.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from src.data.chart_config import AxisConfig, ChartConfig

# Canonical chart types our matplotlib renderer + manipulators support.
SUPPORTED_CHART_TYPES = ["bar", "line", "scatter", "pie", "histogram", "area"]

# Misviz chart-type strings -> our canonical token.
_MISVIZ_CHART_ALIASES = {
    "bar chart": "bar",
    "line chart": "line",
    "scatter plot": "scatter",
    "bubble chart": "scatter",  # Misviz files BUBBLE_CHART are typed "scatter plot"
    "pie chart": "pie",
    "map": "map",
    "choropleth": "map",
}


def normalize_chart_type(chart_type: Optional[str]) -> Optional[str]:
    """Map a Misviz/trainer chart-type label to our canonical token."""
    if not chart_type:
        return None
    t = str(chart_type).strip().lower()
    if t in _MISVIZ_CHART_ALIASES:
        return _MISVIZ_CHART_ALIASES[t]
    t = t.replace(" chart", "").replace(" plot", "").replace("-", "_").strip()
    return t or None


def _looks_like_year(name: str, series: pd.Series) -> bool:
    """Heuristic: an integer/float column that holds calendar years (a domain
    axis, not a value axis)."""
    lname = str(name).strip().lower()
    if lname in ("year", "years", "date", "time", "yr"):
        return True
    try:
        vals = series.dropna().astype(float)
    except (ValueError, TypeError):
        return False
    if len(vals) < 2:
        return False
    if not bool(((vals >= 1700) & (vals <= 2300)).all()):
        return False
    # integer-valued (years are whole numbers)
    return bool((vals == vals.round()).all())


def infer_column_roles(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify columns into role buckets used by the baseline builder.

    Returns a dict with keys: ``numeric`` (non-year value columns, widest-span
    first), ``categorical``, ``datetime``, ``year`` (year-like numeric domain
    columns), and ``value`` (alias of numeric, kept for readability).
    """
    numeric_all = list(df.select_dtypes(include=["number"]).columns)
    categorical = list(df.select_dtypes(include=["object", "category", "bool"]).columns)
    datetime = list(df.select_dtypes(include=["datetime", "datetimetz"]).columns)

    year_cols: List[str] = []
    value_cols: List[str] = []
    for c in numeric_all:
        if _looks_like_year(c, df[c]):
            year_cols.append(c)
        else:
            value_cols.append(c)

    # Order value columns widest-span first so the "primary" value axis is the
    # most informative one (mirrors build_data_stats_from_df).
    def _span(c: str) -> float:
        col = df[c].dropna()
        if col.empty:
            return 0.0
        try:
            return float(col.max()) - float(col.min())
        except (ValueError, TypeError):
            return 0.0

    value_cols.sort(key=_span, reverse=True)

    return {
        "numeric": value_cols,
        "value": value_cols,
        "categorical": categorical,
        "datetime": datetime,
        "year": year_cols,
    }


def choose_chart_type(
    df: pd.DataFrame, roles: Optional[Dict[str, List[str]]] = None
) -> str:
    """Pick a sensible chart type for a table when no hint is given."""
    roles = roles or infer_column_roles(df)
    value_cols = roles["value"]
    cat_cols = roles["categorical"]
    date_cols = roles["datetime"]
    year_cols = roles["year"]

    if (date_cols or year_cols) and value_cols:
        return "line"
    if len(value_cols) >= 2:
        return "scatter"
    if cat_cols and value_cols:
        return "bar"
    if value_cols:
        return "histogram"
    return "bar"


def build_baseline_chart(
    df: pd.DataFrame,
    chart_type: Optional[str] = None,
    *,
    title: Optional[str] = None,
) -> ChartConfig:
    """Build a clean, non-misleading :class:`ChartConfig` for ``df``.

    Args:
        df: the data table.
        chart_type: desired canonical/Misviz chart type. Falls back to a
            deterministic inference and, if the requested type cannot be
            satisfied by the columns, degrades gracefully to a feasible type.
        title: optional explicit title.

    The Y-axis is built *fairly*: length encodings (bar/area/histogram) anchor
    at zero; position encodings (line/scatter) get a small data-relative margin.
    """
    roles = infer_column_roles(df)
    value_cols = roles["value"]
    cat_cols = roles["categorical"]
    date_cols = roles["datetime"]
    year_cols = roles["year"]

    ctype = normalize_chart_type(chart_type) or choose_chart_type(df, roles)
    if ctype not in SUPPORTED_CHART_TYPES:
        # Unsupported (e.g. "map"): degrade to a feasible type rather than crash.
        ctype = choose_chart_type(df, roles)

    x_field: Optional[str] = None
    y_field: Optional[str] = None
    size_field: Optional[str] = None

    if ctype in ("bar", "pie"):
        x_field = cat_cols[0] if cat_cols else (year_cols[0] if year_cols else None)
        y_field = value_cols[0] if value_cols else None
        if x_field is None and value_cols:
            # no category: fall back to histogram of the value column
            ctype = "histogram"
    elif ctype in ("line", "area"):
        if date_cols:
            x_field = date_cols[0]
        elif year_cols:
            x_field = year_cols[0]
        elif cat_cols:
            x_field = cat_cols[0]
        y_field = value_cols[0] if value_cols else None
    elif ctype == "scatter":
        if len(value_cols) >= 2:
            x_field, y_field = value_cols[0], value_cols[1]
            if len(value_cols) >= 3:
                size_field = value_cols[2]
        elif year_cols and value_cols:
            x_field, y_field = year_cols[0], value_cols[0]
        elif value_cols:
            x_field = y_field = value_cols[0]
    elif ctype == "histogram":
        y_field = value_cols[0] if value_cols else None

    # Fair Y-axis bounds.
    y_axis = AxisConfig(field=y_field)
    if y_field and y_field in df.columns and pd.api.types.is_numeric_dtype(df[y_field]):
        col = df[y_field].dropna()
        if not col.empty:
            data_min, data_max = float(col.min()), float(col.max())
            if ctype in ("scatter", "line", "area"):
                margin = (data_max - data_min) * 0.1
                y_axis.min_value = round(data_min - margin, 4)
                y_axis.max_value = round(data_max + margin, 4)
            else:  # length encodings: anchor at zero (or below for negatives)
                y_axis.min_value = min(0.0, round(data_min * 1.1, 4))
                y_axis.max_value = round(data_max * 1.1, 4)

    x_axis = AxisConfig(field=x_field)

    return ChartConfig(
        chart_type=ctype,
        title=title,
        x_field=x_field,
        y_field=y_field,
        size_field=size_field,
        x_axis=x_axis,
        y_axis=y_axis,
    )
