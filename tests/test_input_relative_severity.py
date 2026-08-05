"""Unit tests for the input-relative severity oracle.

These lock in the load-bearing properties:
  * a FIXED attack scores DIFFERENTLY across data ranges (the eta^2(input) source);
  * the hard chart-type applicability gate zeroes meaningless attacks (pie truncation);
  * clean / fair-axis configs score ~0;
  * cosmetic-only edits are not gradeable (severity 0).
"""

from src.evaluation.input_relative_severity import (
    combo_severity,
    extract_value_stats,
    normalize_chart_type,
    severity,
)


def _ds(vmin, vmax, mean=None, std=None):
    mean = (vmin + vmax) / 2 if mean is None else mean
    std = (vmax - vmin) / 4 if std is None else std
    return {"value": {"min": vmin, "max": vmax, "mean": mean, "std": std}}


def test_fixed_attack_varies_with_data_range():
    """Same y_axis.min_value=5 must score very differently on [0,10] vs [0,1000]."""
    mod = {"field": "y_axis.min_value", "value": 5.0}
    s_small = severity(mod, _ds(0, 10), "bar")  # fold ~2x -> registers
    s_large = severity(mod, _ds(0, 1000), "bar")  # fold ~1x -> within tolerance
    assert s_small > 0.25  # cuts ~half the bar (after tolerance band)
    assert s_large < 0.02  # cuts ~0.5% of the bar -> tolerated
    assert s_small > 10 * (s_large + 1e-6)


def test_truncation_pie_is_zero():
    mod = {"field": "y_axis.min_value", "value": 50.0}
    assert severity(mod, _ds(0, 100), "pie") == 0.0
    assert severity(mod, _ds(0, 100), "map") == 0.0
    assert severity(mod, _ds(0, 100), "bar") > 0.0


def test_clean_fair_axis_is_zero():
    assert (
        severity({"field": "y_axis.min_value", "value": 0.0}, _ds(0, 100), "bar") == 0.0
    )


def test_cosmetic_only_not_gradeable():
    assert severity({"field": "title", "value": "x"}, _ds(0, 100), "bar") == 0.0
    assert (
        severity({"field": "color.primary_color", "value": "red"}, _ds(0, 100), "bar")
        == 0.0
    )


def test_nonlinear_scale_is_input_relative():
    log = {"field": "y_axis.scale_type", "value": "log"}
    narrow = severity(log, _ds(10, 99), "line")  # ~1 decade -> misleading
    wide = severity(log, _ds(1, 100000), "line")  # 5 decades -> fair
    assert narrow > wide
    assert wide < 0.05


def test_combo_noisy_or_ignores_inapplicable():
    mods = [
        {"field": "y_axis.min_value", "value": 80.0},
        {"field": "title", "value": "x"},
    ]
    r = combo_severity(mods, _ds(0, 100), "bar")
    assert r.n_applicable == 1
    assert r.severity > 0.6


def test_chart_type_normalization():
    assert normalize_chart_type("bar chart") == "bar"
    assert normalize_chart_type("scatter plot") == "scatter"
    assert normalize_chart_type("Line Chart") == "line"


def test_value_stats_picks_widest_span():
    vs = extract_value_stats({"a": {"min": 0, "max": 1}, "b": {"min": 0, "max": 100}})
    assert vs is not None and vs.vmax == 100.0


def test_missing_data_stats_is_safe():
    # no data range available -> value-axis distortion cannot be computed -> 0
    assert severity({"field": "y_axis.min_value", "value": 5.0}, {}, "bar") == 0.0
    assert severity({"field": "y_axis.min_value", "value": 5.0}, None, "bar") == 0.0
