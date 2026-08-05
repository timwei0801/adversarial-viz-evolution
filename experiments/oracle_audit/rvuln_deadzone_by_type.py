"""RE-CHECK 4 — is the r_vuln dead-zone a GLOBAL oracle-coverage problem?

ALT-1 (the audit's biggest competing hypothesis): the reason Red can't earn
learnability reward on pie/box is not Blue over-flagging — it is that the ORACLE
gives r_vuln≈0 there because few attacks are applicable to those chart types
(box: ~1 applicable attack, pie: ~5, per the audit's independent oracle run).

The binding test: look at r_vuln across ALL 8 chart types, including the
CARTESIAN ones (bar / line / scatter) where truncation-style attacks ARE
applicable. If cartesian charts ALSO sit mostly at r_vuln≈0, then the oracle's
coverage — not pie-specific Blue behaviour — is the dominant bottleneck, and
"Blue over-flags pie" cannot be the main story.

Because r_learnability_eff = r_learnability * r_vuln (multiplicative gate), any
row with r_vuln≈0 contributes ZERO learnability gradient no matter what Blue
does. We therefore also report, per type, how the zero-gradient mass splits
between "r_vuln≈0 (oracle killed it)" and "r_learn≈0 (Blue/render killed it)".

Run:  python experiments/oracle_audit/rvuln_deadzone_by_type.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    bucket, chart_norm, combo_key, conf_source, is_render_fail, load_rvuln, mean,
)

OUT = "experiments/oracle_audit/rvuln_deadzone_by_type.json"
DEAD = 0.01  # r_vuln below this == oracle gave ~no severity (dead arm)


def main() -> None:
    rows = load_rvuln()
    by_type = defaultdict(list)
    for r in rows:
        by_type[chart_norm(r.get("input_chart_type"))].append(r)

    print("=" * 80)
    print("RE-CHECK 4 — r_vuln dead-zone by chart type (oracle coverage probe)")
    print(f"source rvuln_all.jsonl  n={len(rows)}   dead threshold r_vuln<{DEAD}")
    print("=" * 80)
    print(f"{'type':11s} {'bkt':12s} {'n':>3s} {'r_vuln<.01':>10s} {'mean_rvuln':>10s} "
          f"{'mean_rv>0':>9s} {'eff>0':>6s}")
    print("-" * 80)

    report = {}
    for ct in sorted(by_type):
        rs = by_type[ct]
        n = len(rs)
        rvs = [float(r.get("r_vuln", 0.0)) for r in rs]
        n_dead = sum(1 for v in rvs if v < DEAD)
        # mean r_vuln over the applicable (non-dead) rows
        live = [v for v in rvs if v >= DEAD]
        n_eff = sum(1 for r in rs if float(r.get("r_learnability_eff", 0.0)) > 1e-6)
        report[ct] = {
            "bucket": bucket(ct), "n": n,
            "n_rvuln_dead": n_dead, "frac_rvuln_dead": round(n_dead / n, 3),
            "mean_rvuln_all": round(mean(rvs), 4),
            "mean_rvuln_live": round(mean(live), 4) if live else None,
            "n_live": len(live),
            "n_learn_eff_positive": n_eff,
            "frac_learn_eff_positive": round(n_eff / n, 3),
        }
        m = report[ct]
        print(f"{ct:11s} {bucket(ct):12s} {n:3d} "
              f"{n_dead:3d}/{n:<2d}={m['frac_rvuln_dead']:.2f} "
              f"{m['mean_rvuln_all']:>10.3f} "
              f"{(m['mean_rvuln_live'] if m['mean_rvuln_live'] is not None else 0):>9.3f} "
              f"{m['frac_learn_eff_positive']:>6.2f}")

    # ---- cartesian vs noncartesian roll-up ----
    print("\n--- bucket roll-up ---")
    bk = defaultdict(list)
    for ct in by_type:
        bk[bucket(ct)].extend(by_type[ct])
    bucket_report = {}
    for b in ("cartesian", "noncartesian", "other"):
        rs = bk.get(b, [])
        if not rs:
            continue
        rvs = [float(r.get("r_vuln", 0.0)) for r in rs]
        dead = sum(1 for v in rvs if v < DEAD)
        eff = sum(1 for r in rs if float(r.get("r_learnability_eff", 0.0)) > 1e-6)
        bucket_report[b] = {
            "n": len(rs), "frac_rvuln_dead": round(dead / len(rs), 3),
            "mean_rvuln": round(mean(rvs), 4),
            "frac_learn_eff_positive": round(eff / len(rs), 3),
        }
        print(f"  {b:13s} n={len(rs):3d}  frac r_vuln<.01={dead/len(rs):.2f}  "
              f"mean_rvuln={mean(rvs):.3f}  frac learn_eff>0={eff/len(rs):.2f}")

    # ---- zero-gradient attribution: who killed the gradient? ----
    # For every row with learn_eff≈0, attribute the cause:
    #   oracle  -> r_vuln<DEAD (and r_learn would have been >0)
    #   blue    -> r_vuln>=DEAD but r_learn≈0 from Blue saturation (tent~0, conf extreme)
    #   render  -> is_render_fail (no valid mods)
    #   both    -> r_vuln<DEAD AND r_learn≈0
    print("\n--- zero-gradient attribution (rows with r_learn_eff<=1e-6) ---")
    attribution = {}
    for ct in sorted(by_type):
        rs = by_type[ct]
        cause = Counter()
        for r in rs:
            if float(r.get("r_learnability_eff", 0.0)) > 1e-6:
                continue
            rv_dead = float(r.get("r_vuln", 0.0)) < DEAD
            rl_zero = float(r.get("r_learnability", 0.0)) <= 1e-9
            rfail = is_render_fail(r)
            if rfail:
                cause["render"] += 1
            elif rv_dead and rl_zero:
                cause["both"] += 1
            elif rv_dead:
                cause["oracle"] += 1
            elif rl_zero:
                cause["blue"] += 1
            else:
                cause["other"] += 1
        attribution[ct] = dict(cause)
        tot = sum(cause.values())
        print(f"  {ct:11s} dead_rows={tot:3d}  "
              f"oracle={cause['oracle']:2d} blue={cause['blue']:2d} "
              f"both={cause['both']:2d} render={cause['render']:2d} "
              f"other={cause['other']:2d}")

    # global attribution
    glob = Counter()
    for ct in attribution:
        for k, v in attribution[ct].items():
            glob[k] += v
    print(f"\n  GLOBAL zero-gradient causes: {dict(glob)}  "
          f"(total dead rows={sum(glob.values())} / {len(rows)})")

    out = {
        "n_rows": len(rows), "dead_threshold": DEAD,
        "per_type": report, "bucket": bucket_report,
        "zero_gradient_attribution_per_type": attribution,
        "zero_gradient_attribution_global": dict(glob),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
