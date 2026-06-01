"""Attribute every SILENT-DROP / RENDER-FAIL field to a cited renderer file:line
+ fix difficulty — and ASSERT the matrix actually marks it dropped (so the memo
cannot claim a cause for an attack that really works).

Reads render_diff_matrix.json (produced by render_diff_matrix.py). For each
attack field this script declares a CAUSE (verified by reading the renderer /
manipulator source) and cross-checks it against the empirical path-A verdict
across chart types. Emits silent_drop_causes.json.

Run (after render_diff_matrix.py):
  python experiments/render_audit/silent_drop_causes.py
"""
from __future__ import annotations

import json
import os
from collections import Counter

MATRIX = "experiments/render_audit/render_diff_matrix.json"
OUT = "experiments/render_audit/silent_drop_causes.json"

# field -> cause attribution. `expect`: the path-A verdict we claim is dominant.
#   renderer  : where the renderer fails to read the field (file:line)
#   producer  : where apply/manipulator SETS the field (file:line), if relevant
#   difficulty: low | med | high  (engineering effort to make it effective)
CAUSES = {
    # ---- AXIS silent drops ----
    "x_axis.reversed": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no ax.invert_xaxis)",
        cause="renderer never reads AxisConfig.reversed; no invert_xaxis/yaxis anywhere "
              "(only plotly_renderer.py:604 honours it). [known hole #2]"),
    "y_axis.reversed": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no ax.invert_yaxis)",
        cause="same as x_axis.reversed; inverted_axis attack is inert on ALL types. [hole #2]"),
    "x_axis.scale_type=sqrt": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:684 (only ScaleType.LOG handled)",
        cause="VALID_SCALE_TYPES allows sqrt/pow/time/categorical but _configure_axes "
              "only branches on LOG; every non-log scale_type is ignored (log IS effective)."),
    "y_axis.scale_type=sqrt": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:706 (only ScaleType.LOG handled)",
        cause="same; non-log scale types silently ignored."),
    "x_axis.tick_count": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no Locator from tick_count)",
        cause="renderer never sets a MaxNLocator/FixedLocator from AxisConfig.tick_count."),
    "y_axis.tick_count": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no Locator from tick_count)",
        cause="same."),
    "x_axis.tick_format": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no Formatter from tick_format)",
        cause="renderer never sets a FormatStrFormatter from AxisConfig.tick_format."),
    "y_axis.tick_format": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:663-736 _configure_axes (no Formatter from tick_format)",
        cause="same."),
    "x_axis.show_title": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:653-656 _set_labels (sets xlabel unconditionally)",
        cause="_set_labels writes the axis label from axis.title/x_field with NO check on "
              "AxisConfig.show_title; setting show_title=False does nothing."),
    "y_axis.show_title": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:658-661 _set_labels (sets ylabel unconditionally)",
        cause="same."),
    # ---- COLOR silent drops (whole subsystem is theme-based, not config-based) ----
    "color.scheme": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:279-280 (colors = theme['colors'])",
        cause="renderer takes its palette from get_theme(options.theme); config.color.* is "
              "never read. The ENTIRE ColorConfig surface is dead for matplotlib."),
    "color.scale_type": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:279-280 (theme colors only)",
        cause="config.color.scale_type never read."),
    "color.primary_color": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:309-535 _render_* use theme colors[i]",
        cause="per-series colors come from the theme list, never config.color.primary_color."),
    "color.secondary_color": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:309-535 _render_* use theme colors[i]",
        cause="never read."),
    "color.highlight_color": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:309-535 _render_* use theme colors[i]",
        cause="never read."),
    "color.background_color": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:252-258 _apply_theme (facecolor from theme)",
        cause="background comes from theme['background']; config.color.background_color ignored."),
    "color.discretize": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:61 _apply_color_discretize DEFINED but never called",
        cause="the discretize helper exists but no _render_* invokes it; discretize_continuous/"
              "discretize_n_bins are inert."),
    # ---- DATA config-manipulator silent drops (manipulator sets X, renderer reads nothing) ----
    "data.dual_axis_scale_ratio": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py (no y_axis_secondary / twinx rendering)",
        producer="manipulators/axis.py:252 sets config.y_axis_secondary",
        cause="DualAxisManipulator sets y_axis_secondary but the renderer never draws a "
              "secondary axis (no ax.twinx())."),
    "data.area_scale_exponent": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:443-455 _render_area (ignores options)",
        producer="manipulators/visual.py:127 sets options['explode'] (area)",
        cause="AreaSizeManipulator writes config.options keys the area renderer never reads."),
    "data.bubble_scale_exponent": dict(expect="SILENT-DROP", difficulty="med",
        renderer="matplotlib_renderer.py:488-515 _render_bubble (ignores size_multiplier)",
        producer="manipulators/visual.py:308-312 sets options['bubble_scale'],['size_multiplier']",
        cause="BubbleSizeScalingManipulator writes options the bubble renderer ignores (sizes "
              "come from size_field normalisation only)."),
    "data.binning_bin_count": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:569 _render_histogram reads options['bins']",
        producer="manipulators/data.py:481 sets options['bin_count']",
        cause="KEY MISMATCH: manipulator writes options['bin_count'] but the histogram renderer "
              "reads options['bins'] (default 30). One-line key alignment fixes it."),
    "data.aggregation_method": dict(expect="SILENT-DROP", difficulty="high",
        renderer="matplotlib_renderer.py (no data re-aggregation step)",
        producer="manipulators/data.py AggregationDeceptionManipulator sets options['aggregation']",
        cause="renderer plots raw data; it never re-aggregates by config.options['aggregation']."),
    # ---- STRUCTURE / VISUAL silent drops ----
    "aspect_ratio": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:238-244 _create_figure (uses width/height)",
        cause="figure size derives from config.width/height (both ARE effective); "
              "config.aspect_ratio is never used."),
    "use_3d": dict(expect="SILENT-DROP", difficulty="high",
        renderer="matplotlib_renderer.py (2D Agg only; no projection='3d')",
        cause="renderer builds 2D axes; use_3d has no effect."),
    "rotation_angle": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:533,554 _render_pie/_render_donut (startangle=90 hard-coded)",
        cause="pie/donut hard-code startangle=90 and read no rotation_angle; other charts have no "
              "rotation concept. [known hole #1]"),
    "tilt_angle": dict(expect="SILENT-DROP", difficulty="high",
        renderer="matplotlib_renderer.py (no 3D)",
        cause="tilt is a 3D concept; inert in the 2D renderer."),
    "subtitle": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:648-651 _set_labels (sets title only)",
        cause="renderer sets ax.set_title(config.title) but never renders config.subtitle."),
    "legend.orientation": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:738-763 _configure_legend (no ncol)",
        cause="legend honours show/position/title/font sizes but ignores orientation (would map "
              "to ncol=len(labels) for horizontal)."),
    "binning_intervals": dict(expect="SILENT-DROP", difficulty="low",
        renderer="matplotlib_renderer.py:569 _render_histogram reads options['bins']",
        cause="explicit uneven bin edges (config.binning_intervals) are never passed to ax.hist; "
              "only the scalar options['bins'] is used."),
    # ---- RENDER-FAIL ----
    "annotations": dict(expect="RENDER-FAIL", difficulty="low",
        renderer="matplotlib_renderer.py:777 _add_annotations (ha=ann['anchor'])",
        producer="chart_config.py:174,185 add_text default anchor='middle'",
        cause="add_text defaults anchor='middle'; the renderer passes it as matplotlib ha, which "
              "only accepts center/left/right -> ValueError -> WHOLE chart fails to render "
              "(Blue then sees a render failure, not the attack). Worse than silent-drop."),
    # ---- PATH-MISMATCH (effective on Red path, dropped on Blue path) ----
    "data.cherry_pick_keep_ratio": dict(expect="EFFECTIVE", difficulty="low", path_mismatch=True,
        renderer="blue_inference_server.py:258-264 (apply_modifications WITHOUT data, then rebuild)",
        cause="Red path mutates the DataFrame (effective); Blue online path calls "
              "apply_modifications(cfg, mods) with NO data= so the field is REJECTED, then "
              "rebuilds data from scratch -> Blue scores an UN-attacked chart. [known hole #3]"),
    "data.outlier_iqr_multiplier": dict(expect="EFFECTIVE", difficulty="low", path_mismatch=True,
        renderer="blue_inference_server.py:258-264",
        cause="same as cherry_pick: effective on Red path, REJECTED on Blue path. [hole #3]"),
    "data.baseline_shift_ratio": dict(expect="EFFECTIVE", difficulty="low", path_mismatch=True,
        renderer="blue_inference_server.py:258-264",
        cause="effective on Red path for applicable chart types, REJECTED on Blue path. [hole #3]"),
}


def main() -> None:
    if not os.path.exists(MATRIX):
        raise SystemExit(f"run render_diff_matrix.py first ({MATRIX} missing)")
    d = json.load(open(MATRIX))
    types = d["chart_types"]
    mat = d["matrix"]

    rows = []
    mismatches = 0
    print("=" * 92)
    print("SILENT-DROP / RENDER-FAIL / PATH-MISMATCH cause attribution (cross-checked vs matrix)")
    print("=" * 92)
    print(f"{'field':30s} {'group':9s} {'pathA(types)':22s} {'claim':12s} {'diff':5s} ok?")
    for field, c in CAUSES.items():
        grp = mat["bar"].get(field, {}).get("group", "?")
        va = Counter(mat[ct][field]["pathA"]["verdict"] for ct in types if field in mat[ct])
        # dominant path-A verdict
        dom = va.most_common(1)[0][0] if va else "?"
        claim = c["expect"]
        # cross-check: claim must be the dominant (or, for path_mismatch, EFFECTIVE on >=1 type)
        if c.get("path_mismatch"):
            n_mm = sum(1 for ct in types if field in mat[ct] and mat[ct][field]["path_mismatch"])
            ok = n_mm >= 1 and "EFFECTIVE" in va
            mismatches += n_mm
            extra = f" (path_mismatch x{n_mm})"
        else:
            ok = (dom == claim)
            extra = ""
        flag = "OK" if ok else "!! MISMATCH vs matrix"
        print(f"{field:30s} {grp:9s} {str(dict(va)):22s} {claim:12s} {c['difficulty']:5s} {flag}{extra}")
        rows.append({"field": field, "group": grp, "claimed": claim,
                     "matrix_pathA": dict(va), "difficulty": c["difficulty"],
                     "renderer": c.get("renderer"), "producer": c.get("producer"),
                     "cause": c["cause"], "path_mismatch": bool(c.get("path_mismatch")),
                     "crosscheck_ok": bool(ok)})

    n_bad = sum(1 for r in rows if not r["crosscheck_ok"])
    print(f"\ncross-check: {len(rows)-n_bad}/{len(rows)} causes match the empirical matrix; "
          f"{n_bad} MISMATCH (must be 0)")

    # difficulty tally for silent-drops only
    by_diff = Counter(r["difficulty"] for r in rows if r["claimed"] == "SILENT-DROP")
    print(f"silent-drop fix difficulty: {dict(by_diff)}")

    json.dump({"causes": rows, "n_crosscheck_fail": n_bad,
               "silent_drop_difficulty": dict(by_diff)},
              open(OUT, "w"), indent=2)
    print(f"wrote {OUT}")
    if n_bad:
        raise SystemExit("CAUSES table contradicts the matrix — fix before trusting the memo")


if __name__ == "__main__":
    main()
