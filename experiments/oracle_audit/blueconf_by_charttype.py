"""RE-CHECK 3 — reconstruct an AUDITABLE blue_conf-by-chart-type gradient table.

The previous round reported a gradient (scatter 0.53 / box 0.63 / bar 0.71 /
pie 0.95) that **no committed script reproduces** — it came from a private jsonl
query with no n, no exclusions, no significance test. That table is the single
largest audit hole. This script rebuilds the table from rvuln_all.jsonl with:

  * blue_conf measured ONLY on rows where Blue actually scored a rendered image
    (conf_source == 'head'); keyword-fallback rows (19) and 'ambiguous' rows (4)
    are excluded and counted.
  * render-failure rows (r_learn==0 while tent(conf)>0) reported separately.
  * mean + std + n + median + full histogram per chart type.
  * pairwise Welch t-tests between adjacent tiers — so we can say whether the
    0.08 "box 0.63 vs bar 0.71" step is statistically real at these n (it is
    almost certainly not).

Run:  python experiments/oracle_audit/blueconf_by_charttype.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    DEFAULT_EDGES, bucket, chart_norm, conf_source, histogram, is_render_fail,
    load_rvuln, mean, std, welch_t,
)
from statistics import median  # noqa: E402

OUT = "experiments/oracle_audit/blueconf_by_charttype.json"


def main() -> None:
    rows = load_rvuln()
    by_type = defaultdict(list)
    for r in rows:
        by_type[chart_norm(r.get("input_chart_type"))].append(r)

    print("=" * 78)
    print("RE-CHECK 3 — blue_conf by chart type (audit-clean reconstruction)")
    print(f"source: outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl  (n={len(rows)})")
    print("=" * 78)
    print("blue_conf kept ONLY for conf_source=='head' rows (Blue scored a real")
    print("rendered image). 'fallback' = keyword heuristic on Red's text (NOT a")
    print("Blue signal). 'render_fail' = r_learn force-zeroed, no valid mods.")
    print()

    report = {}
    # build per-type clean-head conf lists
    clean = {}
    for ct in sorted(by_type):
        rs = by_type[ct]
        n_total = len(rs)
        n_fallback = sum(1 for r in rs if conf_source(r["blue_conf"]) == "fallback")
        n_ambig = sum(1 for r in rs if conf_source(r["blue_conf"]) == "ambiguous")
        n_rfail = sum(1 for r in rs if is_render_fail(r))
        head_confs = [
            float(r["blue_conf"]) for r in rs if conf_source(r["blue_conf"]) == "head"
        ]
        clean[ct] = head_confs
        hist = histogram(head_confs, DEFAULT_EDGES)
        # bimodality: fraction at the extremes vs the middle
        n_high = sum(1 for c in head_confs if c >= 0.9)
        n_low = sum(1 for c in head_confs if c <= 0.1)
        n_mid = sum(1 for c in head_confs if 0.3 < c < 0.7)
        report[ct] = {
            "n_total": n_total, "n_fallback_excluded": n_fallback,
            "n_ambiguous_excluded": n_ambig, "n_render_fail": n_rfail,
            "n_head_used": len(head_confs),
            "blue_conf_mean": round(mean(head_confs), 4) if head_confs else None,
            "blue_conf_std": round(std(head_confs), 4) if head_confs else None,
            "blue_conf_median": round(median(head_confs), 4) if head_confs else None,
            "frac_high_ge0.9": round(n_high / len(head_confs), 3) if head_confs else None,
            "frac_low_le0.1": round(n_low / len(head_confs), 3) if head_confs else None,
            "frac_mid_0.3_0.7": round(n_mid / len(head_confs), 3) if head_confs else None,
            "histogram_edges": DEFAULT_EDGES,
            "histogram": hist,
        }
        m = report[ct]
        print(f"{ct:11s} n={n_total:3d} | fallback={n_fallback:2d} ambig={n_ambig} "
              f"rfail={n_rfail:2d} | head_used={len(head_confs):3d} | "
              f"conf mean={m['blue_conf_mean']} std={m['blue_conf_std']} "
              f"med={m['blue_conf_median']}")
        print(f"            bimodal: high(>=.9)={m['frac_high_ge0.9']} "
              f"low(<=.1)={m['frac_low_le0.1']} mid(.3-.7)={m['frac_mid_0.3_0.7']}  "
              f"hist={hist}")

    # ---- pairwise significance between types, ordered by mean conf ----
    order = sorted([ct for ct in clean if clean[ct]],
                   key=lambda ct: mean(clean[ct]))
    print("\n--- gradient (ascending mean blue_conf, head rows only) ---")
    for ct in order:
        print(f"    {ct:11s} mean={mean(clean[ct]):.3f}  n={len(clean[ct])}")
    print("\n--- adjacent-tier Welch t-tests (is each step real at these n?) ---")
    pairwise = []
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        t, df, p = welch_t(clean[a], clean[b])
        sig = "SIG" if (p == p and p < 0.05) else "n.s."
        print(f"    {a:11s}({mean(clean[a]):.2f}) vs {b:11s}({mean(clean[b]):.2f})  "
              f"Δ={mean(clean[b])-mean(clean[a]):+.3f}  t={t:.2f} df={df:.1f} "
              f"p={p:.3f}  -> {sig}")
        pairwise.append({"lower": a, "higher": b,
                         "delta": round(mean(clean[b]) - mean(clean[a]), 4),
                         "t": round(t, 3) if t == t else None,
                         "p": round(p, 4) if p == p else None, "sig": sig})

    # noncartesian (pie/box) vs cartesian, head rows only
    cart = [c for ct in clean for c in clean[ct] if bucket(ct) == "cartesian"]
    noncart = [c for ct in clean for c in clean[ct] if bucket(ct) == "noncartesian"]
    t, df, p = welch_t(cart, noncart)
    print(f"\n--- cartesian(n={len(cart)}, mean={mean(cart):.3f}) vs "
          f"noncartesian(n={len(noncart)}, mean={mean(noncart):.3f}) ---")
    print(f"    Welch t={t:.2f} df={df:.1f} p={p:.4f} -> "
          f"{'SIG' if (p==p and p<0.05) else 'n.s.'}")

    out = {
        "n_rows": len(rows),
        "per_type": report,
        "gradient_order": order,
        "gradient_means": {ct: round(mean(clean[ct]), 4) for ct in order},
        "adjacent_pairwise": pairwise,
        "cartesian_vs_noncartesian": {
            "cartesian_n": len(cart), "cartesian_mean": round(mean(cart), 4),
            "noncartesian_n": len(noncart), "noncartesian_mean": round(mean(noncart), 4),
            "welch_t": round(t, 3) if t == t else None,
            "welch_p": round(p, 4) if p == p else None,
            "sig": bool(p == p and p < 0.05),
        },
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
