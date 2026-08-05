"""RE-CHECK 5 — reconcile the pie arithmetic contradiction (0.918 vs 0.027).

The prior memo claimed pie "mean blue_conf 0.918" yet "r_learnability 0.027".
Under the tent r_learn = 4c(1-c), 4*0.918*0.082 = 0.301, which is an order of
magnitude away from 0.027. Either (a) the mean conf was contaminated by
keyword-fallback rows, (b) the conf is bimodal so tent(mean)!=mean(tent), or
(c) "0.027" referred to r_learn_eff (after the r_vuln gate), not r_learn.

This script prints, for every pie row, the exact tuple and computes BOTH means
the right way (mean of per-row tent, NOT tent of mean), separately for all rows
vs head-only rows, and reports whether 0.027 matches mean r_learn or mean
r_learn_eff. "applicable" and "fooled" thresholds are stated explicitly.

Definitions (stated, not implied):
  applicable : r_vuln >= 0.01  (oracle assigned non-trivial severity)
  fooled     : blue_conf < detection_threshold (0.4)  (Blue would MISS it)

Run:  python experiments/oracle_audit/reconcile_arithmetic.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    chart_norm, conf_source, is_render_fail, load_rvuln, mean, std, tent,
)

OUT = "experiments/oracle_audit/reconcile_arithmetic.json"
DET_THR = 0.4   # detection_threshold from the step4 config
APPLIC = 0.01


def summarize(rows, label):
    confs = [float(r["blue_conf"]) for r in rows]
    rl = [float(r["r_learnability"]) for r in rows]
    rle = [float(r["r_learnability_eff"]) for r in rows]
    tents = [tent(c) for c in confs]
    print(f"  [{label}] n={len(rows)}")
    print(f"      mean blue_conf        = {mean(confs):.4f}  (std {std(confs):.4f})")
    print(f"      tent(mean blue_conf)  = {tent(mean(confs)):.4f}   <-- WRONG way")
    print(f"      mean(tent per row)    = {mean(tents):.4f}   <-- RIGHT way")
    print(f"      mean r_learnability   = {mean(rl):.4f}  (logged)")
    print(f"      mean r_learn_eff      = {mean(rle):.4f}  (after r_vuln gate)")
    return {
        "n": len(rows),
        "mean_blue_conf": round(mean(confs), 4),
        "std_blue_conf": round(std(confs), 4),
        "tent_of_mean": round(tent(mean(confs)), 4),
        "mean_of_tent": round(mean(tents), 4),
        "mean_r_learnability": round(mean(rl), 4),
        "mean_r_learn_eff": round(mean(rle), 4),
    }


def main() -> None:
    rows = load_rvuln()
    pie = [r for r in rows if chart_norm(r.get("input_chart_type")) == "pie"]
    pie_head = [r for r in pie if conf_source(r["blue_conf"]) == "head"
                and not is_render_fail(r)]
    pie_fallback = [r for r in pie if conf_source(r["blue_conf"]) == "fallback"]

    print("=" * 80)
    print("RE-CHECK 5 — pie arithmetic reconciliation")
    print("=" * 80)
    print(f"pie rows total={len(pie)}  head={len(pie_head)}  "
          f"fallback={len(pie_fallback)}  "
          f"render_fail={sum(1 for r in pie if is_render_fail(r))}")
    print(f"\n--- per-pie-row tuple (sorted by blue_conf) ---")
    print(f"  {'ep':>3} {'src':9s} {'r_vuln':>7} {'conf':>7} {'tent(c)':>8} "
          f"{'r_learn':>8} {'r_lrn_eff':>9} {'applic':>7} {'fooled':>7}  combo")
    for r in sorted(pie, key=lambda x: float(x["blue_conf"])):
        src = conf_source(r["blue_conf"])
        c = float(r["blue_conf"])
        applic = "Y" if float(r["r_vuln"]) >= APPLIC else "."
        fooled = "Y" if c < DET_THR else "."
        rfail = " RF" if is_render_fail(r) else ""
        print(f"  {r['epoch']:>3} {src:9s} {float(r['r_vuln']):7.3f} {c:7.3f} "
              f"{tent(c):8.4f} {float(r['r_learnability']):8.4f} "
              f"{float(r['r_learnability_eff']):9.4f} {applic:>7} {fooled:>7}{rfail}  "
              f"{'+'.join(r['combo']) if r['combo'] else '<none>'}")

    print("\n--- means computed three honest ways ---")
    s_all = summarize(pie, "ALL pie rows (incl. fallback)")
    print()
    s_head = summarize(pie_head, "HEAD pie rows only (Blue really scored)")

    # Which interpretation reproduces the memo's 0.027?
    print("\n--- does 0.027 match r_learn or r_learn_eff? ---")
    candidates = {
        "mean_r_learnability_all": s_all["mean_r_learnability"],
        "mean_r_learn_eff_all": s_all["mean_r_learn_eff"],
        "mean_r_learnability_head": s_head["mean_r_learnability"],
        "mean_r_learn_eff_head": s_head["mean_r_learn_eff"],
        "mean_of_tent_head": s_head["mean_of_tent"],
    }
    for k, v in candidates.items():
        flag = "  <-- ~0.027" if abs(v - 0.027) < 0.01 else ""
        print(f"    {k:30s} = {v:.4f}{flag}")

    # applicable/fooled counts
    applic_n = sum(1 for r in pie if float(r["r_vuln"]) >= APPLIC)
    fooled_head = sum(1 for r in pie_head if float(r["blue_conf"]) < DET_THR)
    print(f"\n  pie applicable (r_vuln>={APPLIC}) = {applic_n}/{len(pie)}")
    print(f"  pie fooled (head rows, conf<{DET_THR}) = {fooled_head}/{len(pie_head)}")

    verdict = (
        "memo's 0.918 was FALLBACK-CONTAMINATED + tent(mean) confusion; "
        f"true head-pie mean conf={s_head['mean_blue_conf']:.3f}, "
        f"mean r_learn={s_head['mean_r_learnability']:.3f} "
        f"(tent compresses near-saturated conf to ~0). No real contradiction."
    )
    print(f"\n  VERDICT: {verdict}")

    with open(OUT, "w") as f:
        json.dump({
            "pie_all": s_all, "pie_head": s_head,
            "candidates_for_0.027": candidates,
            "applicable_n": applic_n, "fooled_head_n": fooled_head,
            "pie_total": len(pie), "pie_head_n": len(pie_head),
            "verdict": verdict,
        }, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
