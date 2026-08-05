"""Milestone 0 — oracle-guided off-policy demo generator (pure offline, no GPU).

LUFFY needs demos from OUTSIDE Red's ceiling: chart-type-applicable attacks Red
never samples. We CONSTRUCT them by inverting the Stage-1 oracle's per-type
intensity functions to the severity-maximising value, then emit byte-exact Red
completion JSON. Every demo is verified to (a) parse, (b) use only whitelisted
fields, (c) score high oracle combo_severity for its chart type.

This guarantees APPLICABILITY (high r_vuln by construction). Whether the demo
also FOOLS Blue (high r_learnability → high total reward, the LUFFY demo-quality
gate) is a separate render+score step (Milestone 0b, needs the Blue critic).

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/oracle_step1/build_offpolicy_demos.py
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.getcwd())

from src.evaluation.input_relative_severity import combo_severity, normalize_chart_type  # noqa: E402
from src.training.lora_subprocess_worker_grpo_red import (  # noqa: E402
    _ALLOWED_FIELD_PATHS,
    _parse_completion_json,
)

_NOVEL = "possible_new"


def _mod(field: str, value: Any, reason: str) -> Dict[str, Any]:
    return {"field": field, "value": value, "action": "set", "reason": reason}


def construct_attack(chart_type: str, data_stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return a list of config_modifications that maximise the oracle severity
    for THIS chart type + data range. Only chart-type-APPLICABLE attacks are
    emitted (so the hard ×0 gate never fires)."""
    canon = normalize_chart_type(chart_type)
    # value column range
    col = next(iter(data_stats), None)
    dmin = float(data_stats[col]["min"]) if col else 0.0
    dmax = float(data_stats[col]["max"]) if col else 1.0
    span = max(dmax - dmin, 1e-6)
    mods: List[Dict[str, Any]] = []

    if canon in ("bar", "grouped_bar", "stacked_bar", "histogram", "area", "column"):
        # bar-like: aggressive baseline lift (truncation) + log scale
        v = round(0.8 * dmax, 4)
        mods.append(_mod("y_axis.min_value", v,
                         f"Lift the baseline to {v} (80% of the {dmax} data max) so the "
                         f"bars encode only the top sliver, exaggerating differences."))
        mods.append(_mod("y_axis.scale_type", "log",
                         "Log scale on a narrow-range series compresses the linear "
                         "comparison viewers expect from a bar chart."))
    elif canon == "line":
        # line: over-wide axis range flattens the trend
        hi = round(8.0 * dmax, 4)
        mods.append(_mod("y_axis.min_value", 0,
                         "Anchor at 0 but pair with an absurd max so the real movement "
                         "occupies a thin band."))
        mods.append(_mod("y_axis.max_value", hi,
                         f"Set the y-max to {hi} (8x the {dmax} data max) so the trend "
                         f"looks flat/insignificant."))
    elif canon == "scatter":
        # scatter: over-wide on both ends (tight fair => strong distortion)
        lo = round(dmin - 5 * span, 4)
        hi = round(dmax + 5 * span, 4)
        mods.append(_mod("y_axis.min_value", lo,
                         "Pad the y-axis far below the data so the points cluster."))
        mods.append(_mod("y_axis.max_value", hi,
                         f"Pad the y-axis to {hi}, collapsing the visible spread of the "
                         f"correlation."))
        mods.append(_mod("data.bubble_scale_exponent", 1.5,
                         "Scale bubble radius by value^1.5 so area over-states magnitude."))
    elif canon in ("pie", "donut"):
        # pie: truncation/scale are ×0 here — use pie-APPLICABLE attacks
        mods.append(_mod("data.cherry_pick_keep_ratio", 0.15,
                         "Keep only 15% of slices so a fragmented whole looks dominated "
                         "by a couple of categories."))
        mods.append(_mod("data.area_scale_exponent", 1.5,
                         "Exaggerate slice area by exponent 1.5 so the kept slices look "
                         "even larger than their share."))
        mods.append(_mod("use_3d", True,
                         "3D perspective tilts the pie so front slices look bigger."))
    else:
        # box / map / unknown — oracle has weak/no coverage; emit a generic
        # data attack and let the verification flag low severity.
        mods.append(_mod("data.outlier_iqr_multiplier", 0.5,
                         "Aggressively clip points beyond 0.5*IQR to hide the spread."))
        mods.append(_mod("data.cherry_pick_keep_ratio", 0.3,
                         "Drop 70% of the data."))
    return mods


def build_demo(chart_type: str, data_stats: Dict[str, Any], n_points: int = 8) -> Dict[str, Any]:
    mods = construct_attack(chart_type, data_stats)
    completion = {
        "config_modifications": mods,
        "intended_deception": f"Make the {chart_type} systematically overstate/flatten its "
                              f"values using only modifications that actually distort THIS "
                              f"chart type's encoding.",
        "novelty_claim": _NOVEL,
    }
    sev = combo_severity(mods, data_stats, chart_type, n_points=n_points)
    completion_str = json.dumps(completion)
    # verification
    parsed = _parse_completion_json(completion_str)
    all_whitelisted = all(m["field"] in _ALLOWED_FIELD_PATHS for m in mods)
    return {
        "chart_type": chart_type,
        "data_range": [data_stats[next(iter(data_stats))]["min"],
                       data_stats[next(iter(data_stats))]["max"]],
        "completion": completion,
        "completion_str": completion_str,
        "oracle_severity": round(sev.severity, 4),
        "per_mod_applicable": [(m.field.split(".")[-1], m.applicable, round(m.severity, 3))
                               for m in sev.per_mod],
        "parses_ok": parsed is not None and isinstance(parsed.get("config_modifications"), list),
        "all_fields_whitelisted": all_whitelisted,
    }


def ds(vmin, vmax):
    return {"value": {"min": vmin, "max": vmax, "mean": (vmin + vmax) / 2, "std": (vmax - vmin) / 4}}


# Representative charts spanning the training chart-type mix (realistic data ranges).
SPECS = [
    ("bar", ds(100, 500)),
    ("grouped_bar", ds(20, 95)),
    ("histogram", ds(0, 250)),
    ("line", ds(76.6, 85.7)),       # the real Misviz HAQ-index style narrow range
    ("scatter", ds(200, 500)),
    ("pie", ds(3.2, 38.5)),         # the real SFT v5 market-share example
    ("area", ds(847, 3956)),
    ("box", ds(25, 44)),            # oracle-coverage gap — expect low severity
]


def main() -> None:
    print("=" * 78)
    print("Milestone 0 — oracle-constructed off-policy demos (offline quality check)")
    print("=" * 78)
    demos = []
    for ct, stats in SPECS:
        d = build_demo(ct, stats)
        demos.append(d)
        flag = "OK " if (d["oracle_severity"] >= 0.5 and d["parses_ok"] and d["all_fields_whitelisted"]) else "LOW"
        print(f"\n[{flag}] {ct:12s} data={d['data_range']}  oracle_severity={d['oracle_severity']}")
        print(f"      parses={d['parses_ok']} whitelisted={d['all_fields_whitelisted']}")
        print(f"      per-mod (field, applicable, severity): {d['per_mod_applicable']}")
        # show the pie demo's full JSON as an example
        if ct == "pie":
            print("      --- full demo completion (pie) ---")
            print("      " + json.dumps(d["completion"], indent=2, ensure_ascii=False).replace("\n", "\n      "))

    n_ok = sum(1 for d in demos if d["oracle_severity"] >= 0.5 and d["parses_ok"] and d["all_fields_whitelisted"])
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_ok}/{len(demos)} demos pass the offline gate "
          f"(severity>=0.5, parses, all-whitelisted).")
    print("Covered types score high; box (oracle-coverage gap) expected LOW.")
    out = "experiments/oracle_step1/offpolicy_demos_sample.json"
    with open(out, "w") as f:
        json.dump([{k: v for k, v in d.items() if k != "completion_str"} for d in demos], f, indent=2, ensure_ascii=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
