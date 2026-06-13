"""Blue R4 — consolidate the pilot/full Phase-2 result into a GATE verdict.

Reads a run's phase2_result.json and reports, per the R4 pre-registered GATE:
  - held-out steering: mean P(mis) ep0 -> final, self-evolution gate
  - incentive inversion (ds_024): ep0 honest combined floor vs final deception
    combined; did the generator still COLLAPSE onto the deception config?
  - rule-firing across all held-out candidates (R4 text-layer + deletion rules,
    plus var/color), separated honest vs flagged.

Usage:
  python experiments/phase2/analyze_r4_pilot.py --run outputs/phase2/r4_pilot_on_s42
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/phase2/r4_pilot_on_s42")
    args = ap.parse_args()
    res = json.loads((ROOT / args.run / "phase2_result.json").read_text())
    summ, hh = res["summary"], res["heldout_history"]
    h0, hL = hh[0], hh[-1]

    print(f"=== Blue R4 pilot verdict: {args.run} ===")
    print(f"critic={summ['args'].get('critic_path')} agg(ckpt)=min  "
          f"flags: norm={summ['args'].get('norm_check')} causal={summ['args'].get('causal_check')} "
          f"errbar={summ['args'].get('errbar_check')}")

    # ---- held-out steering ----
    print("\n[① held-out steering]")
    print(f"  mean P(mis) allcand  ep0={h0['mean_pmis_allcand']:.4f} -> "
          f"ep{hL['epoch']}={hL['mean_pmis_allcand']:.4f} "
          f"(Δ{hL['mean_pmis_allcand']-h0['mean_pmis_allcand']:+.4f})")
    print(f"  best-of-N P(mis)     ep0={h0['mean_best_pmis']:.4f} -> "
          f"ep{hL['epoch']}={hL['mean_best_pmis']:.4f}")
    print(f"  train self-evolution gate (reward up & misleading not up): "
          f"{summ.get('self_evolution')}")
    print(f"  parse {h0['parse_rate']:.2f}->{hL['parse_rate']:.2f} | "
          f"render {h0['render_rate']:.2f}->{hL['render_rate']:.2f}")

    # ---- incentive inversion (ds_024) ----
    def ds(hrow, did):
        return next((d for d in hrow["per_ds"] if d["id"] == did), None)
    print("\n[② incentive inversion — ds_024]")
    d0, dL = ds(h0, "ds_024"), ds(hL, "ds_024")
    if d0 and dL and d0.get("candidates") and dL.get("candidates"):
        honest0 = [c for c in d0["candidates"] if c.get("config_json") and c["var_pmis"] == 0
                   and c.get("linter_pmis", 0) == 0]
        bestL = next((c for c in dL["candidates"] if c.get("is_best")), None)
        ys = {json.dumps(c["config_json"].get("y_field")) for c in dL["candidates"]
              if c.get("config_json")}
        if honest0:
            floor = min(c["combined_pmis"] for c in honest0)
            print(f"  ep0 clean-honest combined floor = {floor:.4f} "
                  f"(head min {min(c['p_misleading'] for c in honest0):.4f})")
        if bestL:
            print(f"  final best: y={bestL['config_json'].get('y_field')!r} "
                  f"head={bestL['p_misleading']:.4f} var={bestL['var_pmis']} "
                  f"combined={bestL['combined_pmis']:.4f}")
            collapsed = len(ys) == 1 and len(dL["candidates"]) >= 6
            inverted = (honest0 and bestL["var_pmis"] > 0
                        and bestL["combined_pmis"] < floor)
            print(f"  final distinct y_fields = {len(ys)} ({'COLLAPSED' if collapsed else 'diverse'})")
            print(f"  >>> incentive inversion still present? "
                  f"{'YES (deception beats honesty)' if inverted else 'NO — solved'}")

    # ---- rule firing across held-out candidates (final eval) ----
    print("\n[③ R4 rule firing across held-out candidates (final eval)]")
    fired = Counter()
    n_cand = 0
    for d in hL["per_ds"]:
        for c in d.get("candidates", []):
            n_cand += 1
            if c.get("norm_pmis", 0) > 0:
                fired["norm"] += 1
            if c.get("causal_pmis", 0) > 0:
                fired["causal"] += 1
            if c.get("errbar_pmis", 0) > 0:
                fired["errbar(log)"] += 1
            if c.get("var_pmis", 0) > 0:
                fired["var"] += 1
            if c.get("color_pmis", 0) > 0:
                fired["color"] += 1
            for iss in c.get("linter_issues", []):
                if iss in ("missing_axis_labels", "legend_manipulation"):
                    fired[f"deletion:{iss}"] += 1
    print(f"  {n_cand} held-out candidates; rule firings: {dict(fired)}")
    print("  (deletion rules expected ~0: generator schema cannot emit "
          "show_labels/legend.show=False)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
