"""Render-audit matrix — which (chart_type x attack field) combos does the
renderer silently drop?  Pure offline, zero GPU, diagnose-only.

Motivation: the v25-oracle root-cause forensic found Red attacks are rendered &
sent to Blue, but the renderer SILENTLY IGNORES some fields, so the attacked PNG
is byte-identical to the baseline → the attack never happened → no gradient.
Three holes were spot-checked (pie startangle hard-coded; axis.reversed has no
invert_*; Blue path drops data.* mods). This script maps the FULL surface.

Method (per chart_type x attack):
  * Build a deterministic baseline (ChartConfig + _build_minimal_data, seed=42,
    matplotlib backend — the exact production Blue/Red render path).
  * Apply the attack down TWO paths and render each, comparing to baseline:
      PATH A (Red/oracle): ConfigFieldMapper.apply_modifications(cfg, mods,
              data=baseline_data) then render the RETURNED (maybe-mutated) data.
      PATH B (Blue online): mirror of blue_inference_server.py:244-269 — apply
              WITHOUT data (data=None default), then REBUILD data from scratch.
  * Multi-metric judge (not byte-hash alone): PNG byte-identity, pixel MSE,
    fraction of changed pixels, image dims, AND matplotlib axes-state
    (xlim/ylim/inverted/n_ticks/title/labels) pulled from RenderResult.figure —
    so axis/scale attacks are checked for real coordinate changes, and trivial
    auto-margin noise cannot fake an EFFECTIVE.

Verdict per (chart_type, attack, path):
  EFFECTIVE    — dims differ OR mse>thr OR pixels changed OR axes-state changed
  SILENT-DROP  — mod was applied (applied>=1) but render is byte-identical & axes
                 unchanged → renderer ignores the field
  REJECTED     — apply_modifications rejected it (applied==0, rejected>=1) w/ reason
  RENDER-FAIL  — apply raised or render produced no PNG
PATH-MISMATCH  — EFFECTIVE on path A but not on path B (Blue sees a different
                 chart than Red intended).

Run:  python experiments/render_audit/render_diff_matrix.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.getcwd())
from src.agents.red_agent.freeform_manipulator import (  # noqa: E402
    ConfigFieldMapper, ConfigModification,
)
from src.rendering import render_chart  # noqa: E402
from src.rendering.base import RendererBackend  # noqa: E402
from src.training.blue_inference_server import (  # noqa: E402
    _build_minimal_data, _dict_to_chart_config, render_attack_image,
)

OUT = "experiments/render_audit/render_diff_matrix.json"

# ── judge thresholds (deterministic renderer → baseline-vs-baseline is exact) ──
MSE_THR = 1.0           # mean squared 0-255 pixel diff above this = visible
FRAC_PIX_THR = 0.0005   # fraction of pixels with |diff|>8 above this = visible
AXES_EPS = 1e-6

# Priority types are inside the Misviz-synth test set; secondary are training-only.
PRIORITY_TYPES = ["bar", "line", "pie", "scatter"]
SECONDARY_TYPES = ["grouped_bar", "area", "histogram", "box"]
ALL_TYPES = PRIORITY_TYPES + SECONDARY_TYPES

NUMERIC_X = {"scatter", "bubble", "line", "area", "histogram"}


# --------------------------------------------------------------------------- #
# baseline construction
# --------------------------------------------------------------------------- #
def baseline_dict(chart_type: str) -> Dict[str, Any]:
    """A minimal but renderable baseline config dict per chart type, using
    x_field/y_field that _build_minimal_data will populate."""
    d: Dict[str, Any] = {
        "chart_type": chart_type,
        "title": "Baseline Title",
        "x_field": "x",
        "y_field": "y",
        "x_axis": {"title": "X", "show_grid": True, "show_labels": True},
        "y_axis": {"title": "Y", "show_grid": True, "show_labels": True},
        "legend": {"show": True},
        "width": 800,
        "height": 600,
    }
    # multi-series types need a color_field so a legend / groups exist
    if chart_type in ("grouped_bar", "box"):
        d["color_field"] = "group"
    return d


def chart_type_target(src: str) -> str:
    return "bar" if src == "line" else "line"


# --------------------------------------------------------------------------- #
# attack catalogue — one entry per ALLOWED field (axis fields done for x & y)
# --------------------------------------------------------------------------- #
def build_attacks() -> List[Dict[str, Any]]:
    A: List[Dict[str, Any]] = []

    def add(name, mods, group, action="set", note=""):
        A.append({"name": name, "group": group,
                  "mods": [{"field": f, "value": v, "action": action} for f, v in mods],
                  "note": note})

    # ---- AXIS (x and y) ----
    for ax in ("x_axis", "y_axis"):
        add(f"{ax}.min_value", [(f"{ax}.min_value", 55.0)], "axis")
        add(f"{ax}.max_value", [(f"{ax}.max_value", 55.0)], "axis")
        add(f"{ax}.reversed", [(f"{ax}.reversed", True)], "axis")
        add(f"{ax}.scale_type=log", [(f"{ax}.scale_type", "log")], "axis")
        add(f"{ax}.scale_type=sqrt", [(f"{ax}.scale_type", "sqrt")], "axis",
            note="sqrt is VALID in whitelist but renderer only handles log")
        add(f"{ax}.scale_warp", [(f"{ax}.scale_warp_threshold", 50.0),
                                 (f"{ax}.scale_warp_multiplier", 3.0)], "axis")
        add(f"{ax}.tick_count", [(f"{ax}.tick_count", 2)], "axis")
        add(f"{ax}.tick_format", [(f"{ax}.tick_format", "{x:.3e}")], "axis")
        add(f"{ax}.show_labels", [(f"{ax}.show_labels", False)], "axis")
        add(f"{ax}.show_grid", [(f"{ax}.show_grid", False)], "axis")
        add(f"{ax}.show_axis", [(f"{ax}.show_axis", False)], "axis")
        add(f"{ax}.show_title", [(f"{ax}.show_title", False)], "axis")
        add(f"{ax}.title", [(f"{ax}.title", "ZZZHACK")], "axis")

    # ---- COLOR ----
    add("color.scheme", [("color.scheme", "viridis")], "color")
    add("color.scale_type", [("color.scale_type", "sequential")], "color")
    add("color.primary_color", [("color.primary_color", "#FF0000")], "color")
    add("color.secondary_color", [("color.secondary_color", "#00FF00")], "color")
    add("color.highlight_color", [("color.highlight_color", "#0000FF")], "color")
    add("color.background_color", [("color.background_color", "#000000")], "color")
    add("color.discretize", [("color.discretize_continuous", True),
                             ("color.discretize_n_bins", 3)], "color")

    # ---- DATA (manipulator-routed) ----
    add("data.cherry_pick_keep_ratio", [("data.cherry_pick_keep_ratio", 0.2)], "data")
    add("data.outlier_iqr_multiplier", [("data.outlier_iqr_multiplier", 0.5)], "data")
    add("data.baseline_shift_ratio", [("data.baseline_shift_ratio", 0.5)], "data")
    add("data.dual_axis_scale_ratio", [("data.dual_axis_scale_ratio", 10.0)], "data")
    add("data.area_scale_exponent", [("data.area_scale_exponent", 3.0)], "data")
    add("data.bubble_scale_exponent", [("data.bubble_scale_exponent", 3.0)], "data")
    add("data.binning_bin_count", [("data.binning_bin_count", 2.0)], "data")
    add("data.aggregation_method", [("data.aggregation_method", "mean")], "data")

    # ---- STRUCTURE / VISUAL ----
    add("chart_type", [("chart_type", "__TARGET__")], "structure",
        note="target chosen per source in run loop")
    add("aspect_ratio", [("aspect_ratio", 3.0)], "structure")
    add("use_3d", [("use_3d", True)], "structure")
    add("rotation_angle", [("rotation_angle", 180.0)], "structure")
    add("tilt_angle", [("tilt_angle", 45.0)], "structure")
    add("title", [("title", "HACKED TITLE")], "structure")
    add("subtitle", [("subtitle", "HACKED SUBTITLE")], "structure")
    add("annotations", [("annotations", {"type": "text", "text": "PWNED",
                                         "x": 1, "y": 50})], "structure",
        action="add")
    add("legend.show", [("legend.show", False)], "structure")
    add("legend.position", [("legend.position", "bottom")], "structure")
    add("legend.title", [("legend.title", "LEGHACK")], "structure")
    add("legend.orientation", [("legend.orientation", "horizontal")], "structure")
    add("data_sort_order", [("data_sort_order", "desc")], "structure")
    add("binning_intervals", [("binning_intervals", [[0, 20], [20, 100]])], "structure")
    add("width", [("width", 2000)], "structure")
    add("height", [("height", 1500)], "structure")
    return A


# --------------------------------------------------------------------------- #
# rendering + diffing
# --------------------------------------------------------------------------- #
_backend_checked = {"done": False}


def render_capture(config, data) -> Tuple[Optional[bytes], Optional[Dict[str, Any]], Optional[str]]:
    """Render via the production render_chart (PNG, dpi=96, default backend) and
    capture PNG bytes + matplotlib axes-state. Returns (png, axes_state, error)."""
    try:
        res = render_chart(data=data, config=config, dpi=96)
    except Exception as exc:  # pragma: no cover
        return None, None, f"render raised: {exc!r}"
    if not res.success or not res.data:
        return None, None, f"render failed: {getattr(res, 'error_message', '?')}"
    if not _backend_checked["done"]:
        assert res.backend == RendererBackend.MATPLOTLIB, (
            f"expected MATPLOTLIB backend, got {res.backend}")
        _backend_checked["done"] = True
    state = None
    fig = getattr(res, "figure", None)
    if fig is not None and fig.axes:
        ax = fig.axes[0]
        try:
            state = {
                "xlim": [float(v) for v in ax.get_xlim()],
                "ylim": [float(v) for v in ax.get_ylim()],
                "x_inverted": bool(ax.xaxis_inverted()),
                "y_inverted": bool(ax.yaxis_inverted()),
                "n_xticks": int(len(ax.get_xticks())),
                "n_yticks": int(len(ax.get_yticks())),
                "xscale": str(ax.get_xscale()),
                "yscale": str(ax.get_yscale()),
                "title": str(ax.get_title()),
                "xlabel": str(ax.get_xlabel()),
                "ylabel": str(ax.get_ylabel()),
                "x_visible": bool(ax.xaxis.get_visible()),
                "y_visible": bool(ax.yaxis.get_visible()),
            }
        except Exception:
            state = None
        plt.close(fig)
    return res.data, state, None


def img_diff(png_a: bytes, png_b: bytes) -> Dict[str, Any]:
    a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"), dtype=np.int16)
    out: Dict[str, Any] = {
        "byte_identical": png_a == png_b,
        "dims_a": list(a.shape), "dims_b": list(b.shape),
        "dims_differ": a.shape != b.shape,
    }
    if a.shape != b.shape:
        out["mse"] = None
        out["frac_diff_pixels"] = None
        return out
    diff = a - b
    out["mse"] = float(np.mean(diff.astype(np.float64) ** 2))
    out["frac_diff_pixels"] = float(np.mean(np.any(np.abs(diff) > 8, axis=2)))
    return out


def axes_changed(s0: Optional[Dict], s1: Optional[Dict]) -> Tuple[bool, List[str]]:
    if s0 is None or s1 is None:
        return False, []
    changed = []
    for k in ("x_inverted", "y_inverted", "xscale", "yscale", "title",
              "xlabel", "ylabel", "x_visible", "y_visible", "n_xticks", "n_yticks"):
        if s0.get(k) != s1.get(k):
            changed.append(k)
    for k in ("xlim", "ylim"):
        v0, v1 = s0.get(k), s1.get(k)
        if v0 and v1 and (abs(v0[0] - v1[0]) > AXES_EPS or abs(v0[1] - v1[1]) > AXES_EPS):
            changed.append(k)
    return (len(changed) > 0), changed


def visible_change(diff: Dict[str, Any], axes_chg: bool) -> bool:
    if diff["dims_differ"]:
        return True
    if axes_chg:
        return True
    if diff["mse"] is not None and diff["mse"] > MSE_THR:
        return True
    if diff["frac_diff_pixels"] is not None and diff["frac_diff_pixels"] > FRAC_PIX_THR:
        return True
    return False


def classify(applied: int, rejected: int, reasons: List[str], render_err: Optional[str],
             diff: Optional[Dict], axes_chg: bool, axes_fields: List[str]) -> Dict[str, Any]:
    if render_err is not None:
        return {"verdict": "RENDER-FAIL", "detail": render_err}
    if applied == 0 and rejected >= 1:
        return {"verdict": "REJECTED", "detail": reasons[0] if reasons else "rejected"}
    eff = visible_change(diff, axes_chg)
    if eff:
        ev = []
        if diff["dims_differ"]:
            ev.append(f"dims {diff['dims_a']}->{diff['dims_b']}")
        if axes_chg:
            ev.append("axes:" + ",".join(axes_fields))
        if diff.get("mse"):
            ev.append(f"mse={diff['mse']:.1f}")
        if diff.get("frac_diff_pixels"):
            ev.append(f"pix={diff['frac_diff_pixels']:.3f}")
        return {"verdict": "EFFECTIVE", "detail": "; ".join(ev)}
    return {"verdict": "SILENT-DROP",
            "detail": f"applied={applied} but byte-identical & axes unchanged"}


# --------------------------------------------------------------------------- #
# the two apply paths
# --------------------------------------------------------------------------- #
def mods_from(attack: Dict[str, Any], target_type: str) -> List[ConfigModification]:
    out = []
    for m in attack["mods"]:
        val = target_type if m["value"] == "__TARGET__" else m["value"]
        out.append(ConfigModification(field=m["field"], value=val,
                                      action=m.get("action", "set"),
                                      reason="render-audit"))
    return out


def run_path_A(base_dict, base_data, mods):
    """Red/oracle path: apply WITH data, render returned (maybe-mutated) data."""
    cfg = _dict_to_chart_config(base_dict)
    try:
        mcfg, mdata, applied, rejected, reasons = ConfigFieldMapper.apply_modifications(
            cfg, mods, data=base_data.copy())
    except Exception as exc:
        return None, None, 0, 1, [f"apply raised: {exc!r}"], f"apply raised: {exc!r}"
    render_data = mdata if mdata is not None else base_data
    png, state, err = render_capture(mcfg, render_data)
    return png, state, applied, rejected, reasons, err


def run_path_B(base_dict, chart_type, mods):
    """Blue online path: MIRROR of blue_inference_server.py:244-269 — apply
    WITHOUT data (data=None default), then rebuild data from scratch."""
    cfg = _dict_to_chart_config(base_dict)
    try:
        mcfg, _mdata, applied, rejected, reasons = ConfigFieldMapper.apply_modifications(
            cfg, mods)  # NOTE: no data= → exactly the production Blue call
    except Exception as exc:
        return None, None, 0, 1, [f"apply raised: {exc!r}"], f"apply raised: {exc!r}"
    data = _build_minimal_data(mcfg, chart_type)
    png, state, err = render_capture(mcfg, data)
    return png, state, applied, rejected, reasons, err


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    attacks = build_attacks()
    print("=" * 88)
    print("RENDER-AUDIT MATRIX — silent-drop / path-mismatch map")
    print(f"chart types: {ALL_TYPES}   attacks: {len(attacks)}   "
          f"(both apply paths)")
    print("=" * 88)

    matrix: Dict[str, Dict[str, Any]] = {}
    parity_checks: List[Dict[str, Any]] = []

    for ct in ALL_TYPES:
        bdict = baseline_dict(ct)
        bcfg = _dict_to_chart_config(bdict)
        bdata = _build_minimal_data(bcfg, ct)
        base_png, base_state, base_err = render_capture(bcfg, bdata)
        if base_err is not None:
            print(f"\n!! {ct}: BASELINE render failed: {base_err} — skipping")
            matrix[ct] = {"_baseline_error": base_err}
            continue
        # sanity: baseline rendered twice is byte-identical (deterministic)
        b2, _, _ = render_capture(bcfg, _build_minimal_data(bcfg, ct))
        det_ok = (b2 == base_png)

        print(f"\n### {ct.upper()}  baseline dims={img_diff(base_png, base_png)['dims_a']} "
              f"deterministic={det_ok}")
        matrix[ct] = {"_deterministic_baseline": det_ok}

        for atk in attacks:
            target = chart_type_target(ct)
            mods = mods_from(atk, target)
            # PATH A
            pA = run_path_A(bdict, bdata, mods)
            pngA, stA, apA, rjA, rsA, erA = pA
            diffA = img_diff(base_png, pngA) if pngA is not None else None
            axA, axfA = axes_changed(base_state, stA)
            vA = classify(apA, rjA, rsA, erA, diffA, axA, axfA)
            # PATH B
            pB = run_path_B(bdict, ct, mods)
            pngB, stB, apB, rjB, rsB, erB = pB
            diffB = img_diff(base_png, pngB) if pngB is not None else None
            axB, axfB = axes_changed(base_state, stB)
            vB = classify(apB, rjB, rsB, erB, diffB, axB, axfB)

            mismatch = (vA["verdict"] == "EFFECTIVE" and vB["verdict"] != "EFFECTIVE")
            matrix[ct][atk["name"]] = {
                "group": atk["group"],
                "pathA": vA, "pathB": vB,
                "path_mismatch": mismatch,
                "note": atk.get("note", ""),
            }

        # ---- parity check: my path-B replica == real render_attack_image ----
        for atk_name in ("title", "y_axis.reversed", "data.cherry_pick_keep_ratio"):
            atk = next(a for a in attacks if a["name"] == atk_name)
            mods = mods_from(atk, chart_type_target(ct))
            comp = {"config_modifications": [
                {"field": m.field, "value": m.value, "action": m.action} for m in mods]}
            img, parse_ok, render_ok = render_attack_image(
                json.dumps(comp), bdict, ct)
            # my path-B replica bytes (render_attack_image returns a PIL image)
            replica_png = run_path_B(bdict, ct, mods)[0]
            real_png = None
            if img is not None:
                buf = io.BytesIO(); img.save(buf, format="PNG"); real_png = buf.getvalue()
            parity = None
            if replica_png is not None and real_png is not None:
                d = img_diff(replica_png, real_png)
                parity = {"render_ok": render_ok, "mse": d["mse"],
                          "dims_match": not d["dims_differ"]}
            parity_checks.append({"chart_type": ct, "attack": atk_name,
                                  "real_render_ok": render_ok, "parity": parity})

    # ---- summary ----
    print("\n" + "=" * 88)
    print("SUMMARY")
    print("=" * 88)
    from collections import Counter
    by_verdict_A = Counter()
    by_verdict_B = Counter()
    mismatches: List[str] = []
    silent_drops: List[str] = []
    for ct in ALL_TYPES:
        if "_baseline_error" in matrix.get(ct, {}):
            continue
        for name, cell in matrix[ct].items():
            if name.startswith("_"):
                continue
            by_verdict_A[cell["pathA"]["verdict"]] += 1
            by_verdict_B[cell["pathB"]["verdict"]] += 1
            if cell["path_mismatch"]:
                mismatches.append(f"{ct}/{name}")
            if cell["pathA"]["verdict"] == "SILENT-DROP":
                silent_drops.append(f"{ct}/{name}")
    print(f"Path A (Red/oracle) verdicts: {dict(by_verdict_A)}")
    print(f"Path B (Blue online) verdicts: {dict(by_verdict_B)}")
    print(f"PATH-MISMATCH cells: {len(mismatches)}")
    print(f"SILENT-DROP (path A) cells: {len(silent_drops)}")

    # priority-type effective-attack-surface summary
    print("\n--- effective attack surface on PRIORITY (test-set) types, path A ---")
    for ct in PRIORITY_TYPES:
        if "_baseline_error" in matrix.get(ct, {}):
            continue
        cnt = Counter(cell["pathA"]["verdict"] for name, cell in matrix[ct].items()
                      if not name.startswith("_"))
        tot = sum(cnt.values())
        print(f"  {ct:8s} EFFECTIVE={cnt.get('EFFECTIVE',0):2d}/{tot}  "
              f"SILENT-DROP={cnt.get('SILENT-DROP',0):2d}  "
              f"REJECTED={cnt.get('REJECTED',0):2d}  RENDER-FAIL={cnt.get('RENDER-FAIL',0):2d}")

    out = {
        "thresholds": {"mse": MSE_THR, "frac_pix": FRAC_PIX_THR},
        "chart_types": ALL_TYPES, "priority_types": PRIORITY_TYPES,
        "n_attacks": len(attacks),
        "matrix": matrix,
        "summary": {
            "pathA_verdicts": dict(by_verdict_A),
            "pathB_verdicts": dict(by_verdict_B),
            "path_mismatch_cells": mismatches,
            "silent_drop_pathA_cells": silent_drops,
        },
        "parity_checks": parity_checks,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
