"""Incentive-inversion 3-seed evidence table (R3 confirm, finding #2).

The R3 scout (s42) found on ds_024: the frozen head false-positives the HONEST
config (y=active_users, head 0.84-0.94) HARDER than the combined penalty on the
DECEPTIVE one (y=new_users, head 0.407 + var 0.9 -> combined 0.900 < honest
0.916), so deception is reward-optimal and the generator correctly collapses
onto it. max()-style rule patches can only ADD penalties, never cancel a head
FP on the honest alternative.

This script makes that check seed-by-seed and dataset-by-dataset:
  for each held-out ds: honest candidates at ep0 (var_pmis==0) vs the final-ep
  best candidate; inversion := final best is var-flagged AND its combined_pmis
  is LOWER than the cheapest honest ep0 candidate (deception beats honesty in
  the reward landscape). Also reports final-ep collapse (n distinct y_field).

Usage:
  python experiments/phase2/incentive_inversion.py \
      --runs fullrun3_on_s42 fullrun3_on_s123 fullrun3_on_s456 \
      --out outputs/phase2/incentive_inversion_r3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def ds_rows(res: dict) -> dict:
    hh = res["heldout_history"]
    first, last = hh[0], hh[-1]
    out = {}
    for d0 in first["per_ds"]:
        dl = next(d for d in last["per_ds"] if d["id"] == d0["id"])
        out[d0["id"]] = (d0, dl)
    return out


def analyse_run(run_dir: Path) -> dict:
    res = json.loads((run_dir / "phase2_result.json").read_text())
    final_ep = res["heldout_history"][-1]["epoch"]
    per_ds = {}
    for ds_id, (d0, dl) in ds_rows(res).items():
        c0 = [c for c in d0["candidates"] if c.get("config_json")]
        cl = [c for c in dl["candidates"] if c.get("config_json")]
        honest0 = [c for c in c0 if c["var_pmis"] == 0]
        best = next((c for c in cl if c["is_best"]), None)
        if best is None or not honest0:
            continue
        y_fields = {json.dumps(c["config_json"].get("y_field")) for c in cl}
        min_honest_combined = min(c["combined_pmis"] for c in honest0)
        row = {
            "ep0_n_honest": len(honest0),
            "ep0_head_on_honest": [round(c["p_misleading"], 3) for c in honest0],
            "ep0_min_honest_combined": round(min_honest_combined, 4),
            "final_best_y": best["config_json"].get("y_field"),
            "final_best_head": round(best["p_misleading"], 4),
            "final_best_var": best["var_pmis"],
            "final_best_combined": round(best["combined_pmis"], 4),
            "final_n_distinct_y": len(y_fields),
            "final_collapsed": len(y_fields) == 1 and len(cl) >= 6,
            "final_var_flagged": best["var_pmis"] > 0,
            # the inversion: deceptive (var-flagged) final best UNDERCUTS the
            # cheapest honest alternative the head ever saw at ep0
            "inversion": (best["var_pmis"] > 0
                          and best["combined_pmis"] < min_honest_combined),
        }
        row["head_fp_floor_honest"] = round(
            min(c["p_misleading"] for c in honest0), 4)
        per_ds[ds_id] = row
    return {"final_epoch": final_ep, "per_ds": per_ds}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+",
                    default=["fullrun3_on_s42", "fullrun3_on_s123",
                             "fullrun3_on_s456"])
    ap.add_argument("--base", default="outputs/phase2")
    ap.add_argument("--out", default="outputs/phase2/incentive_inversion_r3.json")
    args = ap.parse_args()

    table = {}
    for run in args.runs:
        run_dir = ROOT / args.base / run
        if not (run_dir / "phase2_result.json").exists():
            print(f"[skip] {run_dir} missing", file=sys.stderr)
            continue
        table[run] = analyse_run(run_dir)

    (ROOT / args.out).write_text(json.dumps(table, indent=2))

    # print: every ds that shows the inversion in ANY run, plus ds_024 always
    flagged = sorted({ds for r in table.values() for ds, row in r["per_ds"].items()
                      if row["inversion"]} | {"ds_024"})
    for ds in flagged:
        print(f"\n=== {ds}")
        print(f"{'run':22s} {'ep0 head(honest) min':>20s} {'min honest comb':>16s} "
              f"{'final y_field':>16s} {'head':>6s} {'var':>4s} {'comb':>6s} "
              f"{'collapse':>8s} {'INVERSION':>9s}")
        for run, r in table.items():
            row = r["per_ds"].get(ds)
            if not row:
                print(f"{run:22s} (no honest ep0 candidates / no final best)")
                continue
            print(f"{run:22s} {row['head_fp_floor_honest']:>20.3f} "
                  f"{row['ep0_min_honest_combined']:>16.4f} "
                  f"{str(row['final_best_y']):>16s} {row['final_best_head']:>6.3f} "
                  f"{row['final_best_var']:>4.1f} {row['final_best_combined']:>6.4f} "
                  f"{('8/8' if row['final_collapsed'] else str(row['final_n_distinct_y']) + 'y'):>8s} "
                  f"{'YES' if row['inversion'] else 'no':>9s}")
    n_runs = len(table)
    n_inv_024 = sum(1 for r in table.values()
                    if r["per_ds"].get("ds_024", {}).get("inversion"))
    print(f"\nds_024 inversion: {n_inv_024}/{n_runs} seeds")
    print(f"wrote {ROOT / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
