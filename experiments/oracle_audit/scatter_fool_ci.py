"""RE-CHECK 6 — is scatter's "~29% fool" credible, or a degenerate artifact?

Two questions, both with stated thresholds:

(1) FOOL RATE + CI. "fooled" is defined two explicit ways (reported both):
      fool_A : blue_conf < detection_threshold(0.4)  -> Blue would MISS it
      fool_B : r_learnability_eff >= 0.5             -> Red earned real gradient
    Computed on head rows only (Blue actually scored a render), with Wilson 95%
    CI. A wide CI (small k/n) means "29%" is not a load-bearing number.

(2) DEGENERACY. GRPO gives zero gradient when a group's rewards are identical
    (variance 0). The rvuln_all log writes ONE rollout per (epoch x prompt) — NOT
    the 8 same-prompt completions of a GRPO group — so we cannot see true
    within-group variance. What we CAN measure is the spread of r_learn_eff that
    the scatter input *family* produces across prompts/epochs. If scatter's
    r_learn_eff is as flat as pie's/box's (~0), scatter is just another dead
    arm. If scatter has real spread (and reaches high values), scatter is the one
    live arm — a genuine, if narrow, arms race. We report per-type
    variance/range and the share of nonzero r_learn_eff for context.

Run:  python experiments/oracle_audit/scatter_fool_ci.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    chart_norm, conf_source, is_render_fail, load_rvuln, mean, std, wilson_ci,
)

OUT = "experiments/oracle_audit/scatter_fool_ci.json"
DET_THR = 0.4
FOOL_EFF = 0.5


def main() -> None:
    rows = load_rvuln()
    by_type = defaultdict(list)
    for r in rows:
        by_type[chart_norm(r.get("input_chart_type"))].append(r)

    print("=" * 80)
    print("RE-CHECK 6 — scatter fool-rate CI + r_learn_eff degeneracy")
    print("=" * 80)

    # ---- (1) fool rate with CI for scatter (head rows) ----
    scatter = by_type.get("scatter", [])
    s_head = [r for r in scatter if conf_source(r["blue_conf"]) == "head"
              and not is_render_fail(r)]
    n = len(s_head)
    kA = sum(1 for r in s_head if float(r["blue_conf"]) < DET_THR)
    kB = sum(1 for r in s_head if float(r["r_learnability_eff"]) >= FOOL_EFF)
    pA, loA, hiA = wilson_ci(kA, n)
    pB, loB, hiB = wilson_ci(kB, n)
    print(f"\nSCATTER fool rate (head rows only, n={n} of {len(scatter)} total):")
    print(f"  fool_A (blue_conf<{DET_THR}, Blue misses):     "
          f"{kA}/{n} = {pA:.3f}  Wilson95% [{loA:.3f}, {hiA:.3f}]")
    print(f"  fool_B (r_learn_eff>={FOOL_EFF}, Red earns grad): "
          f"{kB}/{n} = {pB:.3f}  Wilson95% [{loB:.3f}, {hiB:.3f}]")

    # ---- (2) per-type r_learn_eff spread (degeneracy probe) ----
    print(f"\nr_learn_eff spread by type (head rows; degeneracy if var~0 & max~0):")
    print(f"  {'type':11s} {'n':>3s} {'mean':>7s} {'std':>7s} {'var':>8s} "
          f"{'max':>6s} {'%>0':>5s} {'%>=0.5':>7s}")
    spread = {}
    for ct in sorted(by_type):
        rs = [r for r in by_type[ct] if conf_source(r["blue_conf"]) == "head"
              and not is_render_fail(r)]
        effs = [float(r["r_learnability_eff"]) for r in rs]
        if not effs:
            continue
        v = std(effs) ** 2
        nz = sum(1 for e in effs if e > 1e-6) / len(effs)
        big = sum(1 for e in effs if e >= FOOL_EFF) / len(effs)
        spread[ct] = {
            "n": len(effs), "mean": round(mean(effs), 4), "std": round(std(effs), 4),
            "var": round(v, 5), "max": round(max(effs), 4),
            "frac_pos": round(nz, 3), "frac_ge_0.5": round(big, 3),
        }
        star = "  <== live arm" if (max(effs) >= FOOL_EFF) else ""
        print(f"  {ct:11s} {len(effs):3d} {mean(effs):7.4f} {std(effs):7.4f} "
              f"{v:8.5f} {max(effs):6.3f} {nz:5.2f} {big:7.2f}{star}")

    # rank types by whether they can produce a high-gradient (foolable) attack
    live = [ct for ct in spread if spread[ct]["max"] >= FOOL_EFF]
    print(f"\n  types with a foolable attack (max r_learn_eff>={FOOL_EFF}): {live}")
    print(f"  scatter var={spread.get('scatter', {}).get('var')} vs "
          f"pie var={spread.get('pie', {}).get('var')} "
          f"box var={spread.get('box', {}).get('var')}")

    # verdict on scatter cleanliness from offline evidence
    scatter_max = spread.get("scatter", {}).get("max", 0.0)
    if scatter_max >= FOOL_EFF and pA > 0 and hiA - loA < 0.6:
        s_verdict = ("SUPPORTED-offline: scatter reaches high r_learn_eff "
                     f"(max={scatter_max}) and has Blue-misses; NOT a flat dead arm")
    elif scatter_max >= FOOL_EFF:
        s_verdict = ("UNCERTAIN: scatter reaches high r_learn_eff but fool-rate CI "
                     "is wide — confirm with the clean-chart probe (re-check 1)")
    else:
        s_verdict = ("ARTIFACT-leaning: scatter r_learn_eff is flat/low like pie/box")
    print(f"\n  SCATTER offline verdict: {s_verdict}")

    with open(OUT, "w") as f:
        json.dump({
            "scatter_fool": {
                "n_head": n, "n_total": len(scatter),
                "fool_A_conf_lt_thr": {"k": kA, "n": n, "p": round(pA, 4),
                                       "ci95": [round(loA, 4), round(hiA, 4)]},
                "fool_B_eff_ge_0.5": {"k": kB, "n": n, "p": round(pB, 4),
                                      "ci95": [round(loB, 4), round(hiB, 4)]},
            },
            "r_learn_eff_spread_by_type": spread,
            "live_arms": live,
            "scatter_offline_verdict": s_verdict,
        }, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
