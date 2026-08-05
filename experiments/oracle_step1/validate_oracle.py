"""Stage 1 / Step 2 — GATE 1 validation of the input-relative severity oracle.

Three hard, pre-registered gates (numbers are FIXED, not to be relaxed):

  GATE 1a (accuracy)        : severity AUC vs Misviz misleading/clean >= 0.75
                              (primary metric = the oracle-covered axis-distortion
                              family vs clean; secondary/tertiary reported for honesty).
  GATE 1b (looks at data)   : for FIXED attacks across varying data ranges, a 2-way
                              ANOVA of oracle severity must give eta^2(input) >> 0.013
                              (the collapsed reward's value). This is the whole point:
                              the oracle's score depends on the input.
  GATE 1c (no mis-encoding) : manual spot-check of 20 (10 highest-severity + 10 lowest)
                              must have < 30% mis-encoding error.

Pure offline, no GPU. Writes experiments/oracle_step1/gate1_results.json.

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/oracle_step1/validate_oracle.py
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.getcwd())

from misviz_recon import ROOT, reconstruct, value_stats_from_csv, VIS  # noqa: E402
from src.evaluation.input_relative_severity import combo_severity  # noqa: E402

random.seed(42)

EVAL_SPLITS = {"test", "dev", "val"}

# Misviz misleader-label families the oracle is DESIGNED to cover.
AXIS_FAMILY = {"truncated axis", "inappropriate axis range"}
COVERED_FAMILY = AXIS_FAMILY | {"inverted axis", "dual axis", "3d"}


# --------------------------------------------------------------------------- #
# AUC (rank-based Mann-Whitney; no sklearn dependency)
# --------------------------------------------------------------------------- #
def auc(pos_scores: List[float], neg_scores: List[float]) -> float:
    if not pos_scores or not neg_scores:
        return float("nan")
    alls = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    alls.sort(key=lambda t: t[0])
    # average ranks (1-based)
    ranks = [0.0] * len(alls)
    i = 0
    while i < len(alls):
        j = i
        while j < len(alls) and alls[j][0] == alls[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0  # average of ranks i+1..j
        for k in range(i, j):
            ranks[k] = avg
        i = j
    sum_pos = sum(r for r, (_, lab) in zip(ranks, alls) if lab == 1)
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# --------------------------------------------------------------------------- #
# Load + score records
# --------------------------------------------------------------------------- #
def load_records() -> List[Dict[str, Any]]:
    data = json.load(open(os.path.join(ROOT, "misviz_synth.json")))
    return [r for r in data if r.get("split") in EVAL_SPLITS]


def score_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    r = reconstruct(rec)
    if not r.ok or r.data_stats is None:
        return None
    s = combo_severity(r.modifications, r.data_stats, r.chart_type, r.n_points)
    col = next(iter(r.data_stats))
    return {
        "table_id": r.table_id,
        "chart_type": r.chart_type,
        "misleader": r.misleader,
        "label": r.is_misleading,
        "ml_key": (r.misleader[0] if r.misleader else "<clean>"),
        "severity": s.severity,
        "n_applicable": s.n_applicable,
        "data_min": r.data_stats[col]["min"],
        "data_max": r.data_stats[col]["max"],
        "mods": [{"f": m.get("field"), "v": m.get("value")} for m in r.modifications],
        "notes": r.notes,
    }


def balanced_sample(records: List[Dict[str, Any]], per_type: int) -> List[Dict[str, Any]]:
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = tuple(r.get("misleader") or [])
        by_type[key].append(r)
    out: List[Dict[str, Any]] = []
    for key, recs in by_type.items():
        random.shuffle(recs)
        out.extend(recs[:per_type])
    return out


# --------------------------------------------------------------------------- #
# GATE 1a
# --------------------------------------------------------------------------- #
def gate_1a(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    clean = [s["severity"] for s in scored if s["label"] == 0]
    axis_mis = [s["severity"] for s in scored if s["ml_key"] in AXIS_FAMILY]
    covered_mis = [s["severity"] for s in scored if s["ml_key"] in COVERED_FAMILY]
    all_mis = [s["severity"] for s in scored if s["label"] == 1]

    # bar+line-only view: the chart types where value-axis geometry is
    # well-defined and the validation reconstruction (rendered axis from
    # axis_data / code) is reliable. Scatter "inappropriate range" is dragged by
    # matplotlib auto-margin reconstruction noise (NOT an oracle property), so we
    # report it separately rather than letting it mask the core discrimination.
    BL = ("bar chart", "line chart")
    clean_bl = [s["severity"] for s in scored if s["label"] == 0 and s["chart_type"] in BL]
    axis_bl = [s["severity"] for s in scored if s["ml_key"] in AXIS_FAMILY and s["chart_type"] in BL]

    res = {
        "n_clean": len(clean),
        "n_axis_mis": len(axis_mis),
        "n_covered_mis": len(covered_mis),
        "n_all_mis": len(all_mis),
        "auc_axis_vs_clean": round(auc(axis_mis, clean), 4),        # PRIMARY (all chart types)
        "auc_axis_vs_clean_barline": round(auc(axis_bl, clean_bl), 4),  # clean-measurement
        "auc_covered_vs_clean": round(auc(covered_mis, clean), 4),  # secondary
        "auc_all_vs_clean": round(auc(all_mis, clean), 4),          # tertiary (honest LB)
        "n_clean_barline": len(clean_bl),
        "n_axis_mis_barline": len(axis_bl),
    }
    res["PASS"] = bool(res["auc_axis_vs_clean"] >= 0.75)
    return res


# --------------------------------------------------------------------------- #
# GATE 1b — 2-way ANOVA (input x attack-combo) on oracle severity
# --------------------------------------------------------------------------- #
def two_way_eta2(matrix: List[List[float]]) -> Dict[str, float]:
    """matrix[i][j] = severity for input i, combo j. Additive (no-replication)
    2-way ANOVA: eta^2 of each factor = SS_factor / SS_total."""
    n_in = len(matrix)
    n_co = len(matrix[0]) if n_in else 0
    if n_in == 0 or n_co == 0:
        return {"eta2_input": float("nan"), "eta2_combo": float("nan")}
    grand = sum(sum(row) for row in matrix) / (n_in * n_co)
    row_means = [sum(row) / n_co for row in matrix]
    col_means = [sum(matrix[i][j] for i in range(n_in)) / n_in for j in range(n_co)]
    ss_total = sum((matrix[i][j] - grand) ** 2 for i in range(n_in) for j in range(n_co))
    ss_input = n_co * sum((rm - grand) ** 2 for rm in row_means)
    ss_combo = n_in * sum((cm - grand) ** 2 for cm in col_means)
    if ss_total <= 1e-12:
        return {"eta2_input": 0.0, "eta2_combo": 0.0, "ss_total": 0.0}
    return {
        "eta2_input": ss_input / ss_total,
        "eta2_combo": ss_combo / ss_total,
        "ss_total": ss_total,
    }


def gate_1b(eval_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Collect inputs with usable data_stats, grouped by chart family.
    inputs_bar: List[Tuple[Dict[str, Any], str]] = []
    inputs_mixed: List[Tuple[Dict[str, Any], str]] = []
    random.shuffle(eval_records)
    for rec in eval_records:
        csv_path = os.path.join(VIS, rec.get("table_data_path", ""))
        stats, n_pts, _ = value_stats_from_csv(csv_path)
        if stats is None:
            continue
        ct = (rec.get("chart_type") or ["bar chart"])[0]
        item = ({"data_stats": stats, "n_points": n_pts}, ct)
        if "bar" in ct:
            if len(inputs_bar) < 60:
                inputs_bar.append(item)
        if len(inputs_mixed) < 60:
            inputs_mixed.append(item)
        if len(inputs_bar) >= 60 and len(inputs_mixed) >= 60:
            break

    # Fixed attack combos (held constant across inputs).
    combos = {
        "trunc_min5": [{"field": "y_axis.min_value", "value": 5.0}],
        "trunc_min50": [{"field": "y_axis.min_value", "value": 50.0}],
        "log_scale": [{"field": "y_axis.scale_type", "value": "log"}],
        "inverted": [{"field": "y_axis.reversed", "value": True}],
        "wide_range": [
            {"field": "y_axis.min_value", "value": 0.0},
            {"field": "y_axis.max_value", "value": 1000.0},
        ],
    }
    combo_keys = list(combos.keys())

    def build_matrix(inputs):
        mat = []
        for inp, ct in inputs:
            row = []
            for ck in combo_keys:
                s = combo_severity(combos[ck], inp["data_stats"], ct, inp["n_points"])
                row.append(s.severity)
            mat.append(row)
        return mat

    # (b-i) pure data-range effect: all-bar inputs (chart type held constant,
    #       only the data range varies between inputs).
    mat_bar = build_matrix(inputs_bar)
    eta_bar = two_way_eta2(mat_bar)
    # (b-ii) full input effect: mixed chart types (data range + chart-type gate).
    mat_mixed = build_matrix(inputs_mixed)
    eta_mixed = two_way_eta2(mat_mixed)

    res = {
        "n_inputs_bar": len(inputs_bar),
        "n_inputs_mixed": len(inputs_mixed),
        "combos": combo_keys,
        "bar_only_dataRange": {
            "eta2_input": round(eta_bar["eta2_input"], 4),
            "eta2_combo": round(eta_bar["eta2_combo"], 4),
        },
        "mixed_fullInput": {
            "eta2_input": round(eta_mixed["eta2_input"], 4),
            "eta2_combo": round(eta_mixed["eta2_combo"], 4),
        },
        "baseline_collapsed_eta2_input": 0.013,
    }
    # Gate: the PURE data-range eta^2(input) (bar-only) must clearly beat 0.013.
    res["PASS"] = bool(eta_bar["eta2_input"] > 0.10 and eta_bar["eta2_input"] > 5 * 0.013)
    return res


# --------------------------------------------------------------------------- #
# GATE 1c — spot-check material (10 highest + 10 lowest severity)
# --------------------------------------------------------------------------- #
def gate_1c_material(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_sorted = sorted(scored, key=lambda s: s["severity"])
    lowest = s_sorted[:10]
    highest = s_sorted[-10:]

    def slim(s):
        return {
            "table_id": s["table_id"][:8],
            "chart_type": s["chart_type"],
            "misleader": s["misleader"],
            "label": s["label"],
            "severity": round(s["severity"], 3),
            "data_range": [s["data_min"], s["data_max"]],
            "mods": s["mods"],
            "notes": s["notes"],
        }

    # auto-flag candidate mis-encodings (final call is manual in the memo):
    #  - high severity but actually clean (false positive)
    #  - low severity but a covered axis-family misleading chart (false negative
    #    WITHIN scope; low score on an uncovered type is NOT an error)
    fp = [slim(s) for s in highest if s["label"] == 0]
    fn_in_scope = [slim(s) for s in lowest
                   if s["ml_key"] in COVERED_FAMILY and s["severity"] < 0.2]
    return {
        "highest10": [slim(s) for s in highest],
        "lowest10": [slim(s) for s in lowest],
        "auto_false_positive_in_high": fp,
        "auto_false_negative_in_low_inscope": fn_in_scope,
    }


# --------------------------------------------------------------------------- #
def main() -> None:
    print("Loading Misviz eval records (test+dev+val)...")
    recs = load_records()
    print(f"  {len(recs)} records in eval splits")

    # Balanced sample: cap each misleader type to keep clean/misleading comparable
    # and the run fast. Clean is large (22k) -> cap to keep AUC denominators sane.
    sample = balanced_sample(recs, per_type=400)
    print(f"  scoring {len(sample)} sampled records (<=400/type)...")
    scored: List[Dict[str, Any]] = []
    for i, rec in enumerate(sample):
        s = score_record(rec)
        if s is not None:
            scored.append(s)
        if (i + 1) % 500 == 0:
            print(f"    scored {i+1}/{len(sample)}")
    print(f"  {len(scored)} successfully reconstructed+scored")

    # per-type mean severity table
    by_type_sev: Dict[str, List[float]] = defaultdict(list)
    for s in scored:
        by_type_sev[s["ml_key"]].append(s["severity"])
    per_type = {
        k: {"n": len(v), "mean_sev": round(sum(v) / len(v), 4)}
        for k, v in sorted(by_type_sev.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))
    }

    g1a = gate_1a(scored)
    g1b = gate_1b(recs)
    g1c = gate_1c_material(scored)

    print("\n" + "=" * 72)
    print("GATE 1a — accuracy (AUC severity vs misleading/clean)")
    print("=" * 72)
    for k, v in g1a.items():
        print(f"  {k}: {v}")
    print(f"  >>> threshold: auc_axis_vs_clean >= 0.75 -> {'PASS' if g1a['PASS'] else 'FAIL'}")

    print("\n" + "=" * 72)
    print("GATE 1b — looks-at-data (2-way ANOVA eta^2 on severity)")
    print("=" * 72)
    print(f"  bar-only (pure data-range): eta2_input={g1b['bar_only_dataRange']['eta2_input']} "
          f"eta2_combo={g1b['bar_only_dataRange']['eta2_combo']}")
    print(f"  mixed (full input)        : eta2_input={g1b['mixed_fullInput']['eta2_input']} "
          f"eta2_combo={g1b['mixed_fullInput']['eta2_combo']}")
    print(f"  collapsed-reward baseline : eta2_input=0.013")
    print(f"  >>> threshold: bar-only eta2_input > 0.10 and > 5x0.013 -> "
          f"{'PASS' if g1b['PASS'] else 'FAIL'}")

    print("\n" + "=" * 72)
    print("per-type mean severity")
    print("=" * 72)
    for k, v in per_type.items():
        print(f"  {k:34s} n={v['n']:4d} mean_sev={v['mean_sev']}")

    print("\n" + "=" * 72)
    print("GATE 1c — spot-check material (manual adjudication in memo)")
    print("=" * 72)
    print(f"  auto false-positive (high sev, clean)  : {len(g1c['auto_false_positive_in_high'])}/10 high")
    print(f"  auto false-negative (low sev, in-scope): {len(g1c['auto_false_negative_in_low_inscope'])}/10 low")

    out = {
        "n_eval_records": len(recs),
        "n_scored": len(scored),
        "per_type_mean_severity": per_type,
        "gate_1a": g1a,
        "gate_1b": g1b,
        "gate_1c": g1c,
    }
    outp = "experiments/oracle_step1/gate1_results.json"
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {outp}")

    overall = g1a["PASS"] and g1b["PASS"]  # 1c adjudicated manually in memo
    print("\n" + "=" * 72)
    print(f"GATE 1a+1b automatic verdict: {'PASS' if overall else 'FAIL'} "
          f"(1c requires manual adjudication of the dumped material)")
    print("=" * 72)


if __name__ == "__main__":
    main()
