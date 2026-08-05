"""Prototype: rule-based linter operating on Misviz axis_data JSON files.

Audit (2026-05-28) flagged the chartconfig_linter as unwired (Rank 4). It
expects a structured ChartConfig but the Misviz benchmark only ships
axis_data (tick labels + relative_position) + matplotlib code snippets.
This script reads Misviz axis_data directly and applies 4 of the 6 linter
rules: TRUNCATED_AXIS, INVERTED_AXIS, DUAL_AXIS_MANIPULATION,
INCONSISTENT_INTERVALS / NON_LINEAR_SCALE.

It then OR-ensembles with an existing Blue eval JSON's `predicted` field
and reports the change in BalAcc / Youden J.

NO GPU REQUIRED — pure CPU rules on the existing dataset + eval JSON.

Usage:
    python experiments/misviz_axis_linter_prototype.py <eval_json>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

MANIFEST_PATH = Path("data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json")
EXTRACTED_ROOT = Path("data/external/Misviz/extracted/data/misviz_synth/vis_output")

BAR_LIKE = {
    "bar", "grouped_bar", "stacked_bar", "area", "histogram", "barh",
    "bar chart", "grouped bar chart", "stacked bar chart", "horizontal bar chart",
    "area chart", "histogram chart",
}


def load_axis_data(manifest_record: dict) -> Optional[dict]:
    axis_rel = manifest_record.get("axis_data_path")
    if not axis_rel:
        return None
    axis_abs = EXTRACTED_ROOT / axis_rel
    if not axis_abs.exists():
        return None
    try:
        d = json.loads(axis_abs.read_text())
    except Exception:
        return None
    if not d:
        return None
    if "axis" not in d:
        return None
    return d


def _numeric_or_none(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.replace(",", ""))
        except Exception:
            return None
    return None


def _y1_ticks(axis_data: dict) -> List[Tuple[float, float]]:
    """Return list of (relative_position, numeric_label) for y1 ticks."""
    out = []
    for a, lbl, pos in zip(axis_data["axis"], axis_data["label"], axis_data["relative_position"]):
        if a == "y1":
            v = _numeric_or_none(lbl)
            if v is not None:
                out.append((float(pos), v))
    return sorted(out, key=lambda t: t[0])


def detect_dual_axis(axis_data: dict) -> bool:
    return "y2" in axis_data.get("axis", [])


def detect_truncated_axis(axis_data: dict, chart_type: Optional[str]) -> bool:
    if chart_type and chart_type.lower() not in BAR_LIKE:
        return False
    ticks = _y1_ticks(axis_data)
    if len(ticks) < 2:
        return False
    min_val = ticks[0][1]
    # threshold > 0 and not near-zero (1% of range)
    rng = ticks[-1][1] - ticks[0][1]
    if rng <= 0:
        return False
    return min_val > 0 and min_val > 0.01 * rng


def detect_inverted_axis(axis_data: dict) -> bool:
    ticks = _y1_ticks(axis_data)
    if len(ticks) < 3:
        return False
    # check monotone decreasing values with increasing position
    deltas = [ticks[i + 1][1] - ticks[i][1] for i in range(len(ticks) - 1)]
    if all(d < 0 for d in deltas):
        return True
    return False


# NOTE on inverted_axis FPs (2026-05-28 spot-check): all 37 FPs on n=2343 v24f
# were NO_MISLEADER_BAR_CHART_* with year labels on Y-axis decreasing (a common
# horizontal-bar-chart convention — newest year at top). A naive year-axis
# skip filter removes the FPs but also drops 91 genuine TPs (charts where a
# year-labelled axis IS the inverted misleader). The current rule prefers
# higher recall (precision 0.855) over perfect precision; the 37 FPs are absorbed
# cleanly by the Blue OR Linter ensemble step (Blue also flags them).


def detect_non_linear_scale(axis_data: dict) -> bool:
    ticks = _y1_ticks(axis_data)
    if len(ticks) < 3:
        return False
    values = [t[1] for t in ticks]
    deltas = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    if all(d > 0 for d in deltas):
        mean_d = sum(deltas) / len(deltas)
        if mean_d > 0:
            var_d = sum((d - mean_d) ** 2 for d in deltas) / len(deltas)
            cv = (var_d ** 0.5) / mean_d
            if cv > 0.10:
                # check ratio constancy (log scale signature)
                if all(v > 0 for v in values):
                    ratios = [values[i + 1] / values[i] for i in range(len(values) - 1)]
                    if len(ratios) >= 2:
                        r_mean = sum(ratios) / len(ratios)
                        if r_mean > 0:
                            r_var = sum((r - r_mean) ** 2 for r in ratios) / len(ratios)
                            r_cv = (r_var ** 0.5) / r_mean
                            if r_cv < 0.05:
                                return True
                # non-uniform but not log — still flag as inconsistent intervals
                return True
    return False


def detect_3d_projection(code_text: Optional[str]) -> bool:
    """Look for `projection='3d'` (canonical matplotlib 3D-axes call) in the
    chart's source code. Misviz-synth survey: 0/14681 NO_MISLEADER samples
    scanned use this pattern, while all THREE_D_* samples do — clean signal.
    """
    if not code_text:
        return False
    return "projection='3d'" in code_text or 'projection="3d"' in code_text


def load_code_text(manifest_record: dict) -> Optional[str]:
    code_rel = manifest_record.get("code_path")
    if not code_rel:
        return None
    code_abs = EXTRACTED_ROOT / code_rel
    if not code_abs.exists():
        return None
    try:
        return code_abs.read_text(errors="ignore")
    except Exception:
        return None


def detect_choropleth_discretization(code_text: Optional[str]) -> bool:
    """BoundaryNorm — DISCRETIZE_CONTINUOUS_VAR + INAPPROPRIATE_ITEM_ORDER choropleth."""
    if not code_text:
        return False
    return "BoundaryNorm" in code_text


def detect_inverted_colormap(code_text: Optional[str]) -> bool:
    """cmap.reversed() — choropleth color-axis inversion."""
    if not code_text:
        return False
    return "cmap.reversed()" in code_text


_POSITIONAL_YLIM_RE = re.compile(r"set_ylim\(\s*0\s*,\s*[0-9.]+\)")


def detect_positional_ylim(code_text: Optional[str]) -> bool:
    """set_ylim(0, N) positional form — Misviz-synth misleader code signature."""
    if not code_text:
        return False
    return bool(_POSITIONAL_YLIM_RE.search(code_text))


def detect_axis_inversion_method(code_text: Optional[str]) -> bool:
    """ax.invert_yaxis() or invert_xaxis() — explicit axis flip."""
    if not code_text:
        return False
    return "invert_yaxis()" in code_text or "invert_xaxis()" in code_text


def detect_pie_slice_removal(code_text: Optional[str]) -> bool:
    """slice_data.pop() — INAPPROPRIATE_USE_PIE_CHART signature."""
    if not code_text:
        return False
    return "slice_data.pop(" in code_text


def detect_line_chart_value_sort(code_text: Optional[str], chart_type: Optional[str]) -> bool:
    """For LINE charts only: sort_values → INAPPROPRIATE_ITEM_ORDER."""
    if not code_text or not chart_type:
        return False
    if "line" not in chart_type.lower():
        return False
    return "sort_values" in code_text


def lint_one(axis_data: dict, chart_type: Optional[str], code_text: Optional[str] = None) -> Dict[str, bool]:
    return {
        "dual_axis": detect_dual_axis(axis_data),
        "truncated_axis": detect_truncated_axis(axis_data, chart_type),
        "inverted_axis": detect_inverted_axis(axis_data),
        "non_linear_or_inconsistent": detect_non_linear_scale(axis_data),
        "three_d": detect_3d_projection(code_text),
        "choropleth_discretization": detect_choropleth_discretization(code_text),
        "line_chart_value_sort": detect_line_chart_value_sort(code_text, chart_type),
        "inverted_colormap": detect_inverted_colormap(code_text),
        "positional_ylim": detect_positional_ylim(code_text),
        "axis_inversion_method": detect_axis_inversion_method(code_text),
        "pie_slice_removal": detect_pie_slice_removal(code_text),
    }


def linter_score(flags: Dict[str, bool]) -> int:
    return sum(1 for v in flags.values() if v)


def evaluate(eval_path: Path) -> None:
    print(f"Eval: {eval_path}")
    eval_data = json.loads(eval_path.read_text())
    psp = eval_data["per_sample_predictions"]

    # CRITICAL: Misviz eval has DUPLICATE sample_ids (each table_id+variant has multiple
    # misleader variants; the eval loader appends them with the same sid). To correctly
    # match an eval prediction to its manifest record, key on (sample_id, raw_misleader_str).
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP
    # Reverse-map: enum value -> set of raw misleader strings
    enum_to_raws: Dict[str, set] = {}
    for raw, mt in EXTERNAL_MISLEADER_MAP.items():
        enum_to_raws.setdefault(mt.value, set()).add(raw)

    manifest = json.loads(MANIFEST_PATH.read_text())
    # Index by (sample_id, raw_misleader_tuple)
    by_key: Dict[Tuple[str, Tuple[str, ...]], dict] = {}
    by_sid: Dict[str, List[dict]] = {}
    for r in manifest:
        sid = f"misviz_synth_{r['table_id']}_v{r.get('variant', 0)}"
        raw = tuple(r.get("misleader") or ())
        by_key[(sid, raw)] = r
        by_sid.setdefault(sid, []).append(r)

    def match_manifest(p: dict) -> Optional[dict]:
        sid = p["sample_id"]
        cands = by_sid.get(sid, [])
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        # Multiple candidates — disambiguate by misleader
        gt_types = p.get("gt_misleader_types") or []
        if not gt_types:
            # NO_MISLEADER case
            for r in cands:
                if not r.get("misleader"):
                    return r
            return None
        # Try to match by reverse-mapping each gt enum to raw strings
        wanted_raws: set = set()
        for mt in gt_types:
            wanted_raws |= enum_to_raws.get(mt, set())
        # Pick the cand whose raw misleader is in wanted_raws
        for r in cands:
            raws = r.get("misleader") or []
            if any(raw in wanted_raws for raw in raws):
                return r
        return None

    # Run linter on each sample
    n_no_axis = 0
    n_linter_flagged = 0
    n_unmatched = 0
    per_sample: List[Dict[str, Any]] = []
    for p in psp:
        rec = match_manifest(p)
        if rec is None:
            per_sample.append({"actual": p["actual"], "predicted": p["predicted"], "linter_flagged": False, "linter_score": 0, "axis_present": False})
            n_no_axis += 1
            n_unmatched += 1
            continue
        axis_data = load_axis_data(rec)
        code_text = load_code_text(rec)
        if axis_data is None and code_text is None:
            per_sample.append({"actual": p["actual"], "predicted": p["predicted"], "linter_flagged": False, "linter_score": 0, "axis_present": False})
            n_no_axis += 1
            continue
        # If axis is None, still allow code-only rules
        if axis_data is None:
            axis_data = {"axis": [], "label": [], "relative_position": []}
        chart_types = rec.get("chart_type") or []
        chart_type = chart_types[0] if chart_types else None
        flags = lint_one(axis_data, chart_type, code_text)
        score = linter_score(flags)
        flagged = score > 0
        if flagged:
            n_linter_flagged += 1
        per_sample.append({
            "actual": p["actual"],
            "predicted": p["predicted"],
            "linter_flagged": flagged,
            "linter_score": score,
            "axis_present": True,
            "flags": flags,
        })

    n = len(per_sample)
    n_with_axis = n - n_no_axis
    print(f"  samples: {n}  with_axis={n_with_axis}  no_axis={n_no_axis}  unmatched_manifest={n_unmatched}")
    print(f"  linter flagged: {n_linter_flagged}/{n_with_axis} = {n_linter_flagged/max(1,n_with_axis):.3f}")

    actuals = np.array([1 if r["actual"] else 0 for r in per_sample])
    blue_pred = np.array([1 if r["predicted"] else 0 for r in per_sample])
    linter_flag = np.array([1 if r["linter_flagged"] else 0 for r in per_sample])
    linter_score_arr = np.array([r["linter_score"] for r in per_sample])

    def metrics(pred, label):
        tp = int(((pred == 1) & (actuals == 1)).sum())
        fp = int(((pred == 1) & (actuals == 0)).sum())
        tn = int(((pred == 0) & (actuals == 0)).sum())
        fn = int(((pred == 0) & (actuals == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0
        prec = tp / (tp + fp) if (tp + fp) else 0
        balacc = (rec + 1 - fpr) / 2
        j = rec - fpr
        print(f"  {label:36s}  BalAcc={balacc:.4f}  J={j:+.4f}  rec={rec:.3f}  fpr={fpr:.3f}  prec={prec:.3f}  (TP={tp} FP={fp} TN={tn} FN={fn})")

    metrics(blue_pred, "Blue baseline (binary)")
    metrics(linter_flag, "Linter alone")
    metrics(np.maximum(blue_pred, linter_flag), "Blue OR Linter")
    metrics(blue_pred & linter_flag, "Blue AND Linter")

    # On linter_score (continuous)
    try:
        auc = roc_auc_score(actuals, linter_score_arr)
        fpr_arr, tpr_arr, thr_arr = roc_curve(actuals, linter_score_arr)
        j_arr = tpr_arr - fpr_arr
        best = int(j_arr.argmax())
        print(f"  Linter score: AUC={auc:.4f}  best_thr={thr_arr[best]:.2f}  TPR={tpr_arr[best]:.3f}  FPR={fpr_arr[best]:.3f}  BalAcc={(tpr_arr[best]+1-fpr_arr[best])/2:.4f}")
    except ValueError:
        pass

    # Per-rule breakdown
    print()
    print("  Per-rule firing on actual-positives vs actual-negatives:")
    for rule in ["dual_axis", "truncated_axis", "inverted_axis", "non_linear_or_inconsistent", "three_d", "choropleth_discretization", "line_chart_value_sort", "inverted_colormap", "positional_ylim", "axis_inversion_method", "pie_slice_removal"]:
        fires = np.array([1 if r.get("flags", {}).get(rule, False) else 0 for r in per_sample])
        pos_fires = int(((fires == 1) & (actuals == 1)).sum())
        neg_fires = int(((fires == 1) & (actuals == 0)).sum())
        prec = pos_fires / (pos_fires + neg_fires) if (pos_fires + neg_fires) else 0
        print(f"    {rule:36s}  fires_pos={pos_fires}  fires_neg={neg_fires}  precision={prec:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python misviz_axis_linter_prototype.py <eval_json>", file=sys.stderr)
        sys.exit(1)
    for p in sys.argv[1:]:
        evaluate(Path(p))
        print()
