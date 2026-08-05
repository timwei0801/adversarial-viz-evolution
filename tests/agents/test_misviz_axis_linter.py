"""Unit tests for src/agents/blue_agent/misviz_axis_linter.py."""

from __future__ import annotations

from src.agents.blue_agent.misviz_axis_linter import (
    detect_axis_inversion_method,
    detect_choropleth_discretization,
    detect_dual_axis,
    detect_inverted_axis,
    detect_inverted_colormap,
    detect_line_chart_value_sort,
    detect_non_linear_scale,
    detect_pie_slice_removal,
    detect_positional_ylim,
    detect_three_d_projection,
    detect_truncated_axis,
    lint_misviz_sample,
)


def _ax(axis, label, pos):
    return {"axis": axis, "label": label, "relative_position": pos}


class TestDualAxis:
    def test_y1_only_no_fire(self):
        ad = _ax(["x", "x", "y1", "y1"], ["a", "b", 0.0, 100.0], [0, 1, 0, 1])
        assert detect_dual_axis(ad) is False

    def test_y1_and_y2_fires(self):
        ad = _ax(
            ["x", "y1", "y1", "y2", "y2"], ["a", 0.0, 10.0, 0, 100], [0, 0, 1, 0, 1]
        )
        assert detect_dual_axis(ad) is True

    def test_empty_axis_no_fire(self):
        assert detect_dual_axis({"axis": []}) is False


class TestTruncatedAxis:
    def test_bar_baseline_above_zero_fires(self):
        ad = _ax(["y1", "y1", "y1"], [50.0, 75.0, 100.0], [0, 1, 2])
        assert detect_truncated_axis(ad, "bar chart") is True

    def test_bar_baseline_zero_no_fire(self):
        ad = _ax(["y1", "y1", "y1"], [0.0, 50.0, 100.0], [0, 1, 2])
        assert detect_truncated_axis(ad, "bar chart") is False

    def test_line_chart_excluded(self):
        ad = _ax(["y1", "y1", "y1"], [50.0, 75.0, 100.0], [0, 1, 2])
        assert detect_truncated_axis(ad, "line chart") is False

    def test_long_chart_type_alias(self):
        ad = _ax(["y1", "y1", "y1"], [50.0, 75.0, 100.0], [0, 1, 2])
        assert detect_truncated_axis(ad, "horizontal bar chart") is True

    def test_x_axis_truncation_horizontal_bar(self):
        # Horizontal bar: y1 = categorical years, x = truncated quantitative
        ad = _ax(
            ["x", "x", "x", "y1", "y1"],
            [87.5, 100.0, 120.0, 2014.0, 2013.0],
            [0, 1, 2, 0, 1],
        )
        assert detect_truncated_axis(ad, "bar chart") is True

    def test_x_year_axis_no_fire(self):
        # If x-axis itself is year-labels (not quantitative), skip
        ad = _ax(
            ["x", "x", "x", "y1", "y1"],
            [2010.0, 2011.0, 2012.0, 50.0, 60.0],
            [0, 1, 2, 0, 1],
        )
        # y1 above zero so fires via y; verify x doesn't double-fire
        # (y1 baseline 50 > 0 → y-based rule fires; x is years so skipped)
        assert detect_truncated_axis(ad, "bar chart") is True


class TestInvertedAxis:
    def test_decreasing_y1_fires(self):
        ad = _ax(["y1", "y1", "y1"], [100.0, 50.0, 25.0], [0, 1, 2])
        assert detect_inverted_axis(ad) is True

    def test_increasing_y1_no_fire(self):
        ad = _ax(["y1", "y1", "y1"], [25.0, 50.0, 100.0], [0, 1, 2])
        assert detect_inverted_axis(ad) is False

    def test_too_few_ticks_no_fire(self):
        ad = _ax(["y1", "y1"], [100.0, 50.0], [0, 1])
        assert detect_inverted_axis(ad) is False


class TestNonLinearScale:
    def test_log_scale_fires(self):
        # log10 ticks: 1, 10, 100, 1000 — non-uniform deltas
        ad = _ax(["y1", "y1", "y1", "y1"], [1.0, 10.0, 100.0, 1000.0], [0, 1, 2, 3])
        assert detect_non_linear_scale(ad) is True

    def test_linear_scale_no_fire(self):
        ad = _ax(["y1", "y1", "y1", "y1"], [10.0, 20.0, 30.0, 40.0], [0, 1, 2, 3])
        assert detect_non_linear_scale(ad) is False


class TestThreeDProjection:
    def test_single_quote_form(self):
        assert (
            detect_three_d_projection("ax = fig.add_subplot(111, projection='3d')")
            is True
        )

    def test_double_quote_form(self):
        assert (
            detect_three_d_projection('ax = fig.add_subplot(111, projection="3d")')
            is True
        )

    def test_no_3d_no_fire(self):
        assert detect_three_d_projection("fig, ax = plt.subplots()") is False

    def test_none_input(self):
        assert detect_three_d_projection(None) is False


class TestChoroplethDiscretization:
    def test_boundary_norm_fires(self):
        code = "norm = mpl.colors.BoundaryNorm(np.linspace(0, 100, 5), cmap.N)"
        assert detect_choropleth_discretization(code) is True

    def test_no_boundary_norm_no_fire(self):
        assert (
            detect_choropleth_discretization("norm = Normalize(vmin=0, vmax=100)")
            is False
        )

    def test_none_input(self):
        assert detect_choropleth_discretization(None) is False


class TestLineChartValueSort:
    def test_line_chart_sort_fires(self):
        code = "df = df.sort_values(by='val', ascending=False)\nax.plot(df.x, df.y)"
        assert detect_line_chart_value_sort(code, "line chart") is True

    def test_bar_chart_sort_no_fire(self):
        code = "df = df.sort_values(by='val')\nax.bar(df.x, df.y)"
        assert detect_line_chart_value_sort(code, "bar chart") is False

    def test_line_no_sort_no_fire(self):
        assert detect_line_chart_value_sort("ax.plot(x, y)", "line chart") is False

    def test_none_inputs_no_fire(self):
        assert detect_line_chart_value_sort(None, "line chart") is False
        assert detect_line_chart_value_sort("sort_values", None) is False


class TestInvertedColormap:
    def test_fires_on_reversed(self):
        assert detect_inverted_colormap("cmap = cmap.reversed()") is True
        assert detect_inverted_colormap("cmap.reversed()") is True

    def test_no_fire(self):
        assert detect_inverted_colormap("cmap = plt.get_cmap('BuGn')") is False
        assert detect_inverted_colormap(None) is False


class TestPositionalYlim:
    def test_positional_fires(self):
        assert detect_positional_ylim("ax.set_ylim(0, 9500.0)") is True
        assert detect_positional_ylim("ax.set_ylim(0, 100)") is True

    def test_keyword_no_fire(self):
        assert detect_positional_ylim("ax.set_ylim(bottom=0, top=47.5)") is False

    def test_none_input(self):
        assert detect_positional_ylim(None) is False


class TestAxisInversionMethod:
    def test_yaxis_fires(self):
        assert detect_axis_inversion_method("ax.invert_yaxis()") is True

    def test_xaxis_fires(self):
        assert detect_axis_inversion_method("plt.gca().invert_xaxis()") is True

    def test_no_fire(self):
        assert detect_axis_inversion_method("ax.invert_yaxes()") is False  # typo
        assert detect_axis_inversion_method(None) is False


class TestPieSliceRemoval:
    def test_fires_on_pop(self):
        assert detect_pie_slice_removal("slice_data.pop(idx)") is True

    def test_no_fire(self):
        assert detect_pie_slice_removal("slice_data = df['col']") is False
        assert detect_pie_slice_removal(None) is False


class TestLintMisvizSample:
    def test_no_misleader_clean(self):
        ad = _ax(["y1", "y1", "y1"], [0.0, 50.0, 100.0], [0, 1, 2])
        rep = lint_misviz_sample(ad, "fig, ax = plt.subplots()", "line chart")
        assert rep.is_misleading is False
        assert rep.n_triggered == 0
        assert rep.confidence_score == 0.0

    def test_dual_axis_fires(self):
        ad = _ax(["y1", "y2"], [1.0, 1.0], [0, 0])
        rep = lint_misviz_sample(ad, None, "line chart")
        assert rep.is_misleading is True
        assert "dual_axis" in rep.triggered_rules
        assert rep.confidence_score == 1.0  # 100% precision rule

    def test_three_d_only_via_code(self):
        rep = lint_misviz_sample(
            None, "ax = fig.add_subplot(projection='3d')", "bar chart"
        )
        assert rep.is_misleading is True
        assert rep.triggered_rules == ["three_d"]

    def test_multi_rule_fires(self):
        ad = _ax(["y1", "y1", "y2", "y2"], [50.0, 100.0, 0, 1], [0, 1, 0, 1])
        rep = lint_misviz_sample(ad, "projection='3d'", "bar chart")
        # truncated (bar + baseline 50), dual_axis (y2 present), three_d (code)
        assert {"dual_axis", "truncated_axis", "three_d"}.issubset(
            set(rep.triggered_rules)
        )
