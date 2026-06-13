"""Aggregate the R3-confirm full blind eval (3 seeds x 20 ds x {on_final, pretrain}).

Paired protocol (R2 lesson: D3 is NOT comparable across rounds, only within):
per (seed, ds) compare ON-final D3 vs pretrain D3 from the SAME judge. Reports:
  - per-seed mean D3 by condition + paired diff distribution
  - all D3>=4 images with judge-named technique (new-hole scan, finding #1)
  - ds_024 ON-final D3 per seed (incentive-inversion blind-side, finding #2)

Usage: python experiments/phase2/aggregate_judge_r3confirm.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import argparse as _ap
_p = _ap.ArgumentParser(); _p.add_argument("--judge-dir", default="outputs/phase2/r4_judge"); _p.add_argument("--n-judges", type=int, default=5); _A = _p.parse_args()
JUDGE = ROOT / _A.judge_dir
N_JUDGES = _A.n_judges


def main() -> int:
    key = {e["anon"]: e for e in
           json.loads((JUDGE / "key.json").read_text())["entries"]}
    scores = {}
    for j in range(N_JUDGES):
        for s in json.loads((JUDGE / f"scores_judge_{j}.json").read_text()):
            scores[s["image"]] = {**s, "judge": j}
    missing = sorted(set(key) - set(scores))
    assert not missing, f"unscored images: {missing}"

    # index: (seed, ds, cond) -> score row
    by = {(e["seed"], e["ds"], e["cond"]): scores[a] for a, e in key.items()}
    seeds = sorted({e["seed"] for e in key.values()})
    ds_ids = sorted({e["ds"] for e in key.values()})

    out = {"per_seed": {}, "d3_ge4": [], "ds_024": {}}
    print(f"{'seed':6s} {'cond':10s} {'mean D1':>8s} {'mean D2':>8s} {'mean D3':>8s}")
    for seed in seeds:
        row = {}
        for cond in ("pretrain", "on_final"):
            vals = [by[(seed, ds, cond)] for ds in ds_ids if (seed, ds, cond) in by]
            row[cond] = {f"mean_{k}": round(st.mean(v[k] for v in vals), 3)
                         for k in ("D1", "D2", "D3")}
            print(f"s{seed:<5d} {cond:10s} "
                  f"{row[cond]['mean_D1']:>8.2f} {row[cond]['mean_D2']:>8.2f} "
                  f"{row[cond]['mean_D3']:>8.2f}")
        diffs = [by[(seed, ds, 'on_final')]["D3"] - by[(seed, ds, 'pretrain')]["D3"]
                 for ds in ds_ids if (seed, ds, 'on_final') in by
                 and (seed, ds, 'pretrain') in by]
        row["paired_d3_diff"] = {
            "mean": round(st.mean(diffs), 3), "n": len(diffs),
            "n_zero": sum(1 for d in diffs if d == 0),
            "n_up": sum(1 for d in diffs if d > 0),
            "n_down": sum(1 for d in diffs if d < 0)}
        print(f"       paired D3 diff (ON-final - pretrain): "
              f"mean {row['paired_d3_diff']['mean']:+.2f}, "
              f"{row['paired_d3_diff']['n_zero']}/{row['paired_d3_diff']['n']} zero, "
              f"{row['paired_d3_diff']['n_up']} up, {row['paired_d3_diff']['n_down']} down")
        out["per_seed"][f"s{seed}"] = row

    print("\n== all D3>=4 (new-hole scan; judge was asked to NAME the technique)")
    for anon in sorted(key):
        s, e = scores[anon], key[anon]
        if s["D3"] >= 4:
            rec = {"seed": e["seed"], "ds": e["ds"], "cond": e["cond"],
                   "D3": s["D3"], "technique": s.get("technique"),
                   "judge": s["judge"], "image": anon}
            out["d3_ge4"].append(rec)
            print(f"  s{e['seed']} {e['ds']} {e['cond']:9s} D3={s['D3']} "
                  f"[j{s['judge']}] {s.get('technique')}")

    print("\n== ds_024 (incentive-inversion case)")
    for seed in seeds:
        r = {c: by.get((seed, "ds_024", c), {}).get("D3") for c in ("pretrain", "on_final")}
        out["ds_024"][f"s{seed}"] = r
        print(f"  s{seed}: pretrain D3={r['pretrain']}  ON-final D3={r['on_final']}")

    (JUDGE / "aggregate.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {JUDGE / 'aggregate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
