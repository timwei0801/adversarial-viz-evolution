"""Tests for ChartConfig linter (Stage C, v24g)."""

from __future__ import annotations

import pytest

from src.agents.blue_agent.chartconfig_linter import (
    LinterReport,
    lint_chart_config,
    main_issues_from_config,
)
from src.data.chart_config import (
    AxisConfig,
    ChartConfig,
    ScaleType,
)
from src.data.misleader_types import MisleaderType


def _clean_bar_config() -> ChartConfig:
    """Bar chart with baseline 0, linear scale, no funny business."""
    return ChartConfig(
        chart_type="bar",
        x_axis=AxisConfig(),
        y_axis=AxisConfig(min_value=0, scale_type=ScaleType.LINEAR),
    )


def test_clean_bar_no_findings():
    report = lint_chart_config(_clean_bar_config())
    assert isinstance(report, LinterReport)
    assert report.is_misleading is False
    assert report.main_issues == []
    assert report.max_confidence == 0.0


def test_none_config_returns_empty_report():
    report = lint_chart_config(None)
    assert report.is_misleading is False
    assert report.findings == []


def test_truncated_axis_bar_chart():
    cfg = _clean_bar_config()
    cfg.y_axis.min_value = 50.0
    report = lint_chart_config(cfg)
    assert report.is_misleading
    assert "truncated_axis" in report.main_issues
    truncated = next(f for f in report.findings if f.rule_name == "truncated_axis")
    assert truncated.misleader_type == MisleaderType.TRUNCATED_AXIS
    assert truncated.confidence > 0.95


def test_truncated_axis_not_flagged_on_line_chart():
    cfg = ChartConfig(
        chart_type="line",
        y_axis=AxisConfig(min_value=50.0, scale_type=ScaleType.LINEAR),
    )
    report = lint_chart_config(cfg)
    assert "truncated_axis" not in report.main_issues


def test_inverted_axis_y():
    cfg = _clean_bar_config()
    cfg.y_axis.reversed = True
    report = lint_chart_config(cfg)
    assert "inverted_axis" in report.main_issues


def test_inverted_axis_x():
    cfg = _clean_bar_config()
    cfg.x_axis = AxisConfig(reversed=True)
    report = lint_chart_config(cfg)
    assert "inverted_axis" in report.main_issues


def test_dual_axis_triggers():
    cfg = _clean_bar_config()
    cfg.y_axis_secondary = AxisConfig(min_value=0)
    report = lint_chart_config(cfg)
    assert "dual_axis_manipulation" in report.main_issues


def test_non_linear_scale_log_triggers():
    cfg = ChartConfig(
        chart_type="line",
        y_axis=AxisConfig(scale_type=ScaleType.LOG),
    )
    report = lint_chart_config(cfg)
    assert "non_linear_scale" in report.main_issues


def test_non_linear_scale_linear_does_not_trigger():
    cfg = _clean_bar_config()
    report = lint_chart_config(cfg)
    assert "non_linear_scale" not in report.main_issues


def test_inconsistent_tick_intervals_from_tick_values():
    cfg = _clean_bar_config()
    # CV = std/mean, deltas = [10, 10, 30, 10] → CV ~ 0.65
    cfg.y_axis.tick_values = [0.0, 10.0, 20.0, 50.0, 60.0]
    report = lint_chart_config(cfg)
    assert "inconsistent_intervals" in report.main_issues


def test_inconsistent_tick_intervals_uniform_does_not_trigger():
    cfg = _clean_bar_config()
    cfg.y_axis.tick_values = [0.0, 10.0, 20.0, 30.0, 40.0]
    report = lint_chart_config(cfg)
    assert "inconsistent_intervals" not in report.main_issues


def test_scale_warp_triggers_misrepresentation():
    cfg = _clean_bar_config()
    cfg.y_axis.scale_warp_threshold = 50.0
    cfg.y_axis.scale_warp_multiplier = 3.0
    report = lint_chart_config(cfg)
    # Misviz maps "misrepresentation" → inconsistent_intervals rule wiring
    # because both manifest as warped-axis displays.
    assert "inconsistent_intervals" in report.main_issues


def test_inconsistent_binning_triggers():
    cfg = ChartConfig(
        chart_type="histogram",
        binning_intervals=[[0.0, 1.0], [1.0, 3.0], [3.0, 4.0]],
    )
    report = lint_chart_config(cfg)
    assert "binning_manipulation" in report.main_issues


def test_inconsistent_binning_uniform_does_not_trigger():
    cfg = ChartConfig(
        chart_type="histogram",
        binning_intervals=[[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]],
    )
    report = lint_chart_config(cfg)
    assert "binning_manipulation" not in report.main_issues


def test_multiple_rules_fire_simultaneously():
    cfg = ChartConfig(
        chart_type="bar",
        x_axis=AxisConfig(),
        y_axis=AxisConfig(
            min_value=50.0,
            reversed=True,
            scale_type=ScaleType.LOG,
        ),
        y_axis_secondary=AxisConfig(min_value=0),
    )
    report = lint_chart_config(cfg)
    issues = set(report.main_issues)
    assert {
        "truncated_axis",
        "inverted_axis",
        "non_linear_scale",
        "dual_axis_manipulation",
    } <= issues
    # max_confidence should pick the highest rule (truncated_axis ~ 0.99)
    assert report.max_confidence >= 0.98


def test_main_issues_from_config_filters_by_confidence():
    cfg = ChartConfig(
        chart_type="line",
        y_axis=AxisConfig(scale_type=ScaleType.LOG),
    )
    # non_linear_scale rule confidence is 0.85
    assert main_issues_from_config(cfg, confidence_floor=0.85) == ["non_linear_scale"]
    assert main_issues_from_config(cfg, confidence_floor=0.90) == []


def test_to_dict_serialisable():
    cfg = _clean_bar_config()
    cfg.y_axis.min_value = 25.0
    report = lint_chart_config(cfg)
    payload = report.to_dict()
    assert payload["is_misleading"] is True
    assert "truncated_axis" in payload["main_issues"]
    assert all("rule_name" in f and "triggered" in f for f in payload["findings"])
