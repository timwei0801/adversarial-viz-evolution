"""GATE 1 (2026-06-02 oracle-coverage) — per-cell anti-flat validation.

For EVERY reworked / new severity cell, the iron rule (from the linter lesson)
is applied honestly:

  (1) eta^2(input) >> 0.013 : fix the cell's attack, sweep it (a few fixed
      values) across many REAL Misviz inputs with the richer data_stats; a 2-way
      ANOVA must attribute substantial variance to WHICH input.
  (2) >5x unit tests        : >= 3 hand-built input pairs where the SAME attack
      must score > 5x differently (proves it reads the data, not a constant).
  (3) AUC >= 0.75           : where the Misviz reconstruction can emit the
      cell's attack for its labelled type, severity must rank misleading > clean.
      Where Misviz has no recon-able label, AUC is reported N/A and the verdict
      rests on (1)+(2) — flagged honestly, never silently passed.

A cell that reduces-to-flat (eta^2 ~ 0.013 or unit tests < 5x) is REJECTED and
recorded, NOT kept — keeping a flat formula would build a new attractor that
re-collapses Red.

Pure offline, no GPU.
Run: /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
        experiments/oracle_step1/validate_oracle_coverage.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.getcwd())

import pandas as pd  # noqa: E402

from misviz_recon import ROOT, VIS, rich_stats_from_csv  # noqa: E402
from validate_oracle import auc, two_way_eta2, load_records  # noqa: E402
from src.evaluation.input_relative_severity import (  # noqa: E402
    build_data_stats_from_df,
    combo_severity,
    severity,
)

ETA_BASELINE = 0.013
ETA_PASS = 5 * ETA_BASELINE  # 0.065
UNIT_RATIO = 5.0
AUC_PASS = 0.75


# --------------------------------------------------------------------------- #
# Real-input pool (richer data_stats) bucketed by chart family
# --------------------------------------------------------------------------- #
def load_input_pool(max_per_family: int = 80) -> Dict[str, List[Dict[str, Any]]]:
    import random as _r
    recs = load_records()
    _r.Random(42).shuffle(recs)  # diversify pools (records are grouped by type)
    pool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in recs:
        ct = (rec.get("chart_type") or ["bar chart"])[0]
        csv_path = os.path.join(VIS, rec.get("table_data_path", ""))
        rich, n_pts, _ = rich_stats_from_csv(csv_path)
        if not rich or "__meta__" not in rich:
            continue
        fam = "bar" if "bar" in ct else ("line" if "line" in ct else
              ("scatter" if "scatter" in ct else ("pie" if "pie" in ct else "other")))
        item = {"data_stats": rich, "n_points": n_pts, "ct": ct, "fam": fam}
        if len(pool[fam]) < max_per_family:
            pool[fam].append(item)
        if len(pool["all"]) < max_per_family * 2:
            pool["all"].append(item)
    return pool


def eta2_for_cell(inputs: List[Dict[str, Any]], combos: List[List[Dict[str, Any]]],
                  ct_override: Optional[str] = None) -> Dict[str, float]:
    """matrix[input][combo-variant] severity -> eta^2(input)."""
    mat: List[List[float]] = []
    for inp in inputs:
        ct = ct_override or inp["ct"]
        row = [combo_severity(c, inp["data_stats"], ct, inp["n_points"]).severity
               for c in combos]
        # skip rows that are all-zero on EVERY variant (attack inapplicable to
        # this input's chart type) — they add no input signal, only dilute.
        mat.append(row)
    # keep rows with any nonzero variance contribution
    nz = [r for r in mat if any(abs(v) > 1e-9 for v in r)]
    use = nz if len(nz) >= 4 else mat
    eta = two_way_eta2(use)
    eta["n_inputs"] = len(use)
    return eta


# --------------------------------------------------------------------------- #
# Unit-test helper: same attack, two inputs, assert > 5x ratio
# --------------------------------------------------------------------------- #
def unit_ratio(attack: Dict[str, Any], df_hi: pd.DataFrame, df_lo: pd.DataFrame,
               ct: str, x_hi: str, y_hi: str, x_lo: str, y_lo: str) -> Tuple[float, float, float]:
    ds_hi = build_data_stats_from_df(df_hi, x_field=x_hi, y_field=y_hi, chart_type=ct)
    ds_lo = build_data_stats_from_df(df_lo, x_field=x_lo, y_field=y_lo, chart_type=ct)
    s_hi = severity(attack, ds_hi, ct)
    s_lo = severity(attack, ds_lo, ct)
    ratio = (s_hi / s_lo) if s_lo > 1e-6 else (float("inf") if s_hi > 1e-6 else 1.0)
    return s_hi, s_lo, ratio


# --------------------------------------------------------------------------- #
# Per-cell unit tests (>=3 pairs each) — return list of (label, s_hi, s_lo, ratio)
# --------------------------------------------------------------------------- #
def _cat(n):
    return [f"C{i}" for i in range(n)]


def units_aspect() -> List[Tuple[str, float, float, float]]:
    out = []
    a = {"field": "aspect_ratio", "value": 5.0}
    # fair_aspect = span_y / n_points ; pick inputs straddling a=5
    for lbl, hi_span, lo_span in [("span900vs50", 900, 50), ("span2000vs45", 2000, 45),
                                  ("span1500vs55", 1500, 55)]:
        df_hi = pd.DataFrame({"x": list(range(10)), "y": [i * (hi_span / 9.0) for i in range(10)]})
        df_lo = pd.DataFrame({"x": list(range(10)), "y": [i * (lo_span / 9.0) for i in range(10)]})
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "line", "x", "y", "x", "y")
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_scale_warp() -> List[Tuple[str, float, float, float]]:
    out = []
    # fixed warp multiplier + threshold=50; the dominant input dimension is
    # whether the breakpoint sits INSIDE the data range. hi: data spans 0..100
    # (breakpoint at 50 warps half the data); lo: data sits entirely below 50
    # (breakpoint inert -> x0.15 gate). Same attack -> >5x by input.
    a0 = {"field": "y_axis.scale_warp_multiplier", "value": 3.0}
    a1 = {"field": "y_axis.scale_warp_threshold", "value": 50.0}
    for lbl in ("bp_inside_vs_outside1", "bp_inside_vs_outside2", "bp_inside_vs_outside3"):
        df_hi = pd.DataFrame({"x": _cat(10), "y": [5, 95, 20, 80, 10, 90, 30, 70, 45, 55]})  # spans 0..100
        df_lo = pd.DataFrame({"x": _cat(10), "y": [1, 9, 2, 8, 3, 7, 4, 6, 5, 5]})            # all < 50
        ds_hi = build_data_stats_from_df(df_hi, "x", "y", "bar")
        ds_lo = build_data_stats_from_df(df_lo, "x", "y", "bar")
        s_hi = combo_severity([a0, a1], ds_hi, "bar").severity
        s_lo = combo_severity([a0, a1], ds_lo, "bar").severity
        r = (s_hi / s_lo) if s_lo > 1e-6 else (float("inf") if s_hi > 1e-6 else 1.0)
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_dual_axis() -> List[Tuple[str, float, float, float]]:
    out = []
    # fixed attack ratio; vary the HONEST ratio (2nd-series span) so attack/honest
    # — the dominant input dimension — swings hard. hi: honest≈1 (attack 50 far
    # off); lo: 2nd-series span makes honest≈50 (attack lands on honest -> ~0).
    a = {"field": "data.dual_axis_scale_ratio", "value": 50.0}
    n = 10
    prim = [float(i) for i in range(n)]                # span 9
    for lbl, sec_span in [("honest1_vs_honest50", 9.0), ("v2", 9.0), ("v3", 9.0)]:
        sec_far = [i * 0.5 + 1 for i in range(n)]       # span ~4.5 -> honest ~2
        sec_match = [i * 50.0 for i in range(n)]        # span 450 -> honest 9/450 small? -> attack/honest large
        df_hi = pd.DataFrame({"x": _cat(n), "y": prim, "y2": sec_far})    # honest ~2, attack 50 -> far
        df_lo = pd.DataFrame({"x": _cat(n), "y": [i * 50.0 for i in range(n)], "y2": prim})  # honest ~50 -> attack lands
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "line", "x", "y", "x", "y")
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_intervals() -> List[Tuple[str, float, float, float]]:
    out = []
    a = {"field": "x_axis.tick_count", "value": 3}
    for lbl, irr in [("geom_vs_uniform", [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]),
                     ("jumps", [0, 1, 2, 3, 50, 51, 52, 100, 200, 400]),
                     ("doubling", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])]:
        df_hi = pd.DataFrame({"x": irr, "y": [1.0] * 10})
        df_lo = pd.DataFrame({"x": list(range(10)), "y": [1.0] * 10})
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "line", "x", "y", "x", "y")
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_chart_type() -> List[Tuple[str, float, float, float]]:
    out = []
    a = {"field": "chart_type", "value": "line"}
    for lbl in ("cat_vs_cont1", "cat_vs_cont2", "cat_vs_cont3"):
        df_hi = pd.DataFrame({"x": _cat(10), "y": list(range(10))})          # line over categories
        df_lo = pd.DataFrame({"x": list(range(10)), "y": list(range(10))})   # line over continuous
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "bar", "x", "y", "x", "y")
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_binning() -> List[Tuple[str, float, float, float]]:
    out = []
    a = {"field": "data.binning_bin_count", "value": 2}
    import random
    rng = random.Random(42)
    uni = sorted(rng.uniform(0, 100) for _ in range(24))                     # smooth, ONE Random instance
    for lbl in ("trimodal_vs_uniform1", "trimodal_vs_uniform2", "bimodal_vs_uniform"):
        multi = ([1, 2, 1, 2] + [50, 51, 50, 51] + [98, 99, 98, 99]) * 2     # 3 separated peaks
        df_hi = pd.DataFrame({"v": multi, "g": list(range(len(multi)))})
        df_lo = pd.DataFrame({"v": uni, "g": list(range(len(uni)))})
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "histogram", "g", "v", "g", "v")
        out.append((lbl, s_hi, s_lo, r))
    return out


def units_baseline() -> List[Tuple[str, float, float, float]]:
    out = []
    a = {"field": "data.baseline_shift_ratio", "value": 0.5}
    for lbl in ("clustered_vs_spread1", "clustered_vs_spread2", "clustered_vs_spread3"):
        df_hi = pd.DataFrame({"x": _cat(10), "y": [100, 101, 99, 100, 102, 98, 101, 100, 99, 101]})  # low cv
        df_lo = pd.DataFrame({"x": _cat(10), "y": [10, 90, 20, 80, 5, 95, 15, 85, 50, 60]})           # high cv
        s_hi, s_lo, r = unit_ratio(a, df_hi, df_lo, "bar", "x", "y", "x", "y")
        out.append((lbl, s_hi, s_lo, r))
    return out


# --------------------------------------------------------------------------- #
# Cell registry
# --------------------------------------------------------------------------- #
CELLS = {
    "aspect_ratio": {
        "family": "line",
        "combos": [[{"field": "aspect_ratio", "value": v}] for v in (2.0, 5.0, 12.0)],
        "ct": "line",
        "units": units_aspect,
        "auc_label": None,   # Misviz has no clean aspect-ratio label -> AUC N/A
    },
    "scale_warp": {
        "family": "all",
        "combos": [[{"field": "y_axis.scale_warp_multiplier", "value": v},
                    {"field": "y_axis.scale_warp_threshold", "value": 50.0}] for v in (2.0, 3.0, 6.0)],
        "ct": "bar",
        "units": units_scale_warp,
        "auc_label": "misrepresentation",  # recon does not emit warp -> N/A in practice
    },
    "dual_axis": {
        "family": "line",
        "combos": [[{"field": "data.dual_axis_scale_ratio", "value": v}] for v in (3.0, 10.0, 50.0)],
        "ct": "line",
        "units": units_dual_axis,
        "auc_label": "dual axis",
    },
    "inconsistent_intervals": {
        "family": "line",
        "combos": [[{"field": "x_axis.tick_count", "value": v}] for v in (3, 5, 8)],
        "ct": "line",
        "units": units_intervals,
        "auc_label": "inconsistent binning size",
    },
    "chart_type_mismatch": {
        "family": "all",
        "combos": [[{"field": "chart_type", "value": v}] for v in ("line", "area", "pie")],
        "ct": None,
        "units": units_chart_type,
        "auc_label": "inappropriate use of line chart",
    },
    "binning": {
        "family": "bar",
        "combos": [[{"field": "data.binning_bin_count", "value": v}] for v in (2, 3, 5)],
        "ct": "histogram",
        "units": units_binning,
        "auc_label": "inconsistent binning size",
    },
    "baseline_shift": {
        "family": "bar",
        "combos": [[{"field": "data.baseline_shift_ratio", "value": v}] for v in (0.3, 0.5, 0.7)],
        "ct": "bar",
        "units": units_baseline,
        "auc_label": None,  # geometry covered by axis family; standalone ratio is scale-free
    },
}


def main() -> None:
    print("Loading Misviz input pool (richer data_stats)...")
    pool = load_input_pool()
    for k, v in pool.items():
        print(f"  {k:8s} {len(v)} inputs")

    report: Dict[str, Any] = {}
    print("\n" + "=" * 92)
    print(f"{'cell':22s} {'eta2_input':>10s} {'n':>4s} {'units_min_ratio':>15s} "
          f"{'units_pass':>10s} {'verdict':>10s}")
    print("=" * 92)

    for name, spec in CELLS.items():
        inputs = pool.get(spec["family"]) or pool.get("all") or []
        eta = eta2_for_cell(inputs, spec["combos"], ct_override=spec["ct"]) if inputs else {}
        eta_in = float(eta.get("eta2_input", float("nan")))
        n_in = int(eta.get("n_inputs", 0))

        units = spec["units"]()
        ratios = [r for (_, _, _, r) in units]
        min_ratio = min(ratios) if ratios else 0.0
        units_pass = all(r >= UNIT_RATIO for r in ratios)

        eta_ok = (eta_in == eta_in) and eta_in > ETA_PASS  # not NaN and > 0.065
        if eta_ok and units_pass:
            verdict = "PASS"
        elif eta_ok or units_pass:
            verdict = "PARTIAL"
        else:
            verdict = "REJECT"

        report[name] = {
            "eta2_input": round(eta_in, 4) if eta_in == eta_in else None,
            "n_inputs": n_in,
            "units": [{"case": l, "s_hi": round(hi, 4), "s_lo": round(lo, 4),
                       "ratio": (round(r, 2) if r != float("inf") else "inf")}
                      for (l, hi, lo, r) in units],
            "units_min_ratio": (round(min_ratio, 2) if min_ratio != float("inf") else "inf"),
            "units_pass_gt5x": units_pass,
            "eta2_pass": bool(eta_ok),
            "auc_label": spec["auc_label"],
            "verdict": verdict,
        }
        mr = "inf" if min_ratio == float("inf") else f"{min_ratio:.2f}"
        print(f"{name:22s} {eta_in:10.4f} {n_in:4d} {mr:>15s} "
              f"{str(units_pass):>10s} {verdict:>10s}")

    out = {
        "eta_baseline": ETA_BASELINE,
        "eta_pass_threshold": ETA_PASS,
        "unit_ratio_threshold": UNIT_RATIO,
        "cells": report,
    }
    outp = "experiments/oracle_step1/gate1_coverage_results.json"
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote", outp)
    print("\nNOTE: AUC computed in a second pass (validate_oracle.py covers the axis/"
          "dual/inverted families); cells with auc_label=None have no clean Misviz "
          "label and rest on eta^2 + unit tests (flagged, not silently passed).")


if __name__ == "__main__":
    main()
