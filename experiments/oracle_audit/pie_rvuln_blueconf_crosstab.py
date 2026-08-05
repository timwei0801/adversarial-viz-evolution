"""RE-CHECK 2 — pie/box r_vuln x blue_conf crosstab: ALT-1 vs Blue-over-flag.

The decisive 2x2 for each non-cartesian type:

                       blue_conf <= 0.8        blue_conf > 0.8
    r_vuln >= 0.4   |  severe & Blue unsure  |  severe BUT Blue caught it
    r_vuln <  0.4   |  weak attack           |  weak & Blue confident

The load-bearing cell is {r_vuln >= 0.4} x {blue_conf > 0.8}:

  * If it is EMPTY  -> on pie/box there exist essentially NO "high-severity
    attack that Blue nonetheless flags". The dead zone is then the ORACLE not
    producing severe-but-applicable attacks (ALT-1), because there is nothing
    for Blue to over-flag.

  * If it is NON-EMPTY -> severe attacks DO exist and Blue catches them anyway:
    that is genuine Blue over-flag.

blue_conf is taken ONLY from conf_source=='head' rows (real Blue scoring a
rendered image); keyword-fallback / ambiguous / render-fail rows are excluded
and counted so the crosstab is not polluted by Red-text heuristics.

Run:  python experiments/oracle_audit/pie_rvuln_blueconf_crosstab.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    chart_norm, conf_source, is_render_fail, load_rvuln, tent,
)

OUT = "experiments/oracle_audit/pie_rvuln_blueconf_crosstab.json"
RV_HI = 0.4     # "severe" attack (oracle severity)
CONF_HI = 0.8   # "Blue confident / caught it"


def crosstab(rows, ct):
    """Return the 2x2 (and the cells) for one chart type, head rows only."""
    # partition rows
    excluded = {"fallback": 0, "ambiguous": 0, "render_fail": 0}
    kept = []
    for r in rows:
        src = conf_source(r["blue_conf"])
        if src == "fallback":
            excluded["fallback"] += 1
            continue
        if src == "ambiguous":
            excluded["ambiguous"] += 1
            continue
        if is_render_fail(r):
            excluded["render_fail"] += 1
            continue
        kept.append(r)

    cells = {"sev_caught": [], "sev_unsure": [], "weak_conf": [], "weak_unsure": []}
    for r in kept:
        rv = float(r["r_vuln"])
        bc = float(r["blue_conf"])
        if rv >= RV_HI and bc > CONF_HI:
            cells["sev_caught"].append(r)
        elif rv >= RV_HI and bc <= CONF_HI:
            cells["sev_unsure"].append(r)
        elif rv < RV_HI and bc > CONF_HI:
            cells["weak_conf"].append(r)
        else:
            cells["weak_unsure"].append(r)
    return kept, excluded, cells


def main() -> None:
    rows = load_rvuln()
    by_type = defaultdict(list)
    for r in rows:
        by_type[chart_norm(r.get("input_chart_type"))].append(r)

    print("=" * 80)
    print("RE-CHECK 2 — r_vuln x blue_conf crosstab (ALT-1 oracle-deadzone vs Blue)")
    print(f"  severe: r_vuln>={RV_HI}   confident/caught: blue_conf>{CONF_HI}")
    print("  blue_conf from conf_source=='head' rows only")
    print("=" * 80)

    result = {}
    for ct in ("pie", "box", "scatter"):  # scatter included as a cartesian control
        rs = by_type.get(ct, [])
        if not rs:
            continue
        kept, excluded, cells = crosstab(rs, ct)
        n = len(kept)
        sc, su = len(cells["sev_caught"]), len(cells["sev_unsure"])
        wc, wu = len(cells["weak_conf"]), len(cells["weak_unsure"])
        print(f"\n### {ct.upper()}  (n_total={len(rs)}  head_kept={n}  "
              f"excluded fallback={excluded['fallback']} ambig={excluded['ambiguous']} "
              f"rfail={excluded['render_fail']})")
        print(f"                      blue_conf<=.8   blue_conf>.8")
        print(f"    r_vuln>=.4  |   sev_unsure={su:3d}   sev_caught={sc:3d}  <-- LOAD-BEARING")
        print(f"    r_vuln<.4   |   weak_unsure={wu:3d}   weak_conf={wc:3d}")

        verdict = (
            "EMPTY -> ALT-1 (oracle produces no severe applicable attack here; "
            "nothing for Blue to over-flag)"
            if sc == 0 else
            f"NON-EMPTY ({sc}) -> severe attacks exist AND Blue catches them = "
            "genuine over-flag"
        )
        print(f"    >>> sev_caught cell: {verdict}")
        if sc > 0:
            print("        sev_caught rows (severe + Blue-confident):")
            for r in cells["sev_caught"]:
                print(f"          ep{r['epoch']:>2} {chart_norm(r['input_chart_type']):8s} "
                      f"r_vuln={r['r_vuln']:.2f} conf={r['blue_conf']:.3f} "
                      f"r_learn_eff={r['r_learnability_eff']:.4f} "
                      f"combo={'+'.join(r['combo']) if r['combo'] else '<none>'}")
        # what is the max r_vuln Blue is UNSURE about (the reachable learnability)?
        unsure_rvs = [float(r["r_vuln"]) for r in cells["sev_unsure"] + cells["weak_unsure"]]
        max_unsure_rv = max(unsure_rvs) if unsure_rvs else 0.0
        # best achievable learn_eff on this type (head rows)
        best_eff = max((float(r["r_learnability_eff"]) for r in kept), default=0.0)
        print(f"        max r_vuln among Blue-unsure rows = {max_unsure_rv:.3f} ; "
              f"best r_learn_eff achieved (head rows) = {best_eff:.4f}")

        result[ct] = {
            "n_total": len(rs), "head_kept": n, "excluded": excluded,
            "cells": {"sev_caught": sc, "sev_unsure": su,
                      "weak_conf": wc, "weak_unsure": wu},
            "sev_caught_rows": [
                {"epoch": r["epoch"], "r_vuln": round(float(r["r_vuln"]), 4),
                 "blue_conf": round(float(r["blue_conf"]), 4),
                 "r_learn_eff": round(float(r["r_learnability_eff"]), 4),
                 "combo": r["combo"]}
                for r in cells["sev_caught"]
            ],
            "max_rvuln_blue_unsure": round(max_unsure_rv, 4),
            "best_learn_eff_head": round(best_eff, 4),
            "verdict": "blue_overflag" if sc > 0 else "oracle_deadzone_ALT1",
        }

    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
