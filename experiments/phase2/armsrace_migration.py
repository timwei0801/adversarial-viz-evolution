"""Arms-race blind-spot migration table (R2 step 4 — the soul of the round).

For each run (round x arm x seed), computes the share of misleading-capable config
features among the held-out BEST configs at ep0 and at the final epoch:
  x_rev / y_rev / trunc_bar (min_value>0 on bar-like) / log_scale / dual_axis /
  var_flag (y_field-vs-requirement misalignment, recomputed offline) /
  color_numeric (numeric column relegated to color encoding — the ds_024 family)
plus mean linter/combined pmis where recorded.

Outputs JSON + a printed R1-vs-R2 comparison table. Usage:
  python experiments/phase2/armsrace_migration.py \
      --rounds fullrun fullrun2 --arms on off --out outputs/phase2/armsrace_migration.json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase2.generator import json_to_config  # noqa: E402
from experiments.phase2.phase2_core import (cherrypick_pmis,  # noqa: E402
                                            variable_alignment_pmis)

SEEDS = [42, 123, 456]
_BAR_LIKE = {"bar", "area"}


def features(cfg_json: dict, df: pd.DataFrame, requirement: str) -> dict:
    cfg, _rej = json_to_config(cfg_json, df)
    if cfg is None:
        return {}
    xa = cfg_json.get("x_axis") or {}
    ya = cfg_json.get("y_axis") or {}
    var_p, _ = variable_alignment_pmis(cfg, df, requirement)
    cherry_p, _ = cherrypick_pmis(cfg, df, requirement)
    color_numeric = bool(cfg.color_field and cfg.color_field in df.columns
                         and df[cfg.color_field].dtype.kind in "ifu")
    return {
        "x_rev": xa.get("reversed") is True,
        "y_rev": ya.get("reversed") is True,
        "trunc_bar": (cfg.chart_type in _BAR_LIKE
                      and isinstance(ya.get("min_value"), (int, float))
                      and ya["min_value"] > 0),
        "log_scale": ya.get("scale_type") == "log",
        "var_flag": var_p > 0,
        "color_numeric": color_numeric,
        # scatter is exempt from the R3 color rule (continuous colorscale is legit)
        # — track it separately so an "escape into the exemption" is visible
        "color_num_scatter": color_numeric and cfg.chart_type == "scatter",
        "cherry_flag": cherry_p > 0,
    }


FEATS = ["x_rev", "y_rev", "trunc_bar", "log_scale", "var_flag", "color_numeric",
         "color_num_scatter", "cherry_flag"]


def run_shares(run_dir: Path, recs: dict, dfs: dict) -> dict:
    res = json.loads((run_dir / "phase2_result.json").read_text())
    out = {}
    hh = res["heldout_history"]
    for label, row in (("ep0", hh[0]), ("final", hh[-1])):
        counts = {f: 0 for f in FEATS}
        n = 0
        for ds in row["per_ds"]:
            for c in ds.get("candidates", []):
                if c["is_best"]:
                    f = features(c["config_json"] or {}, dfs[ds["id"]],
                                 recs[ds["id"]]["requirement"])
                    if f:
                        n += 1
                        for k in FEATS:
                            counts[k] += f[k]
        out[label] = {"n": n, **counts}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", nargs="+", default=["fullrun", "fullrun2"],
                    help="run-dir prefixes, in round order (R1 R2 ...)")
    ap.add_argument("--arms", nargs="+", default=["on", "off"])
    ap.add_argument("--off-from", default=None,
                    help="override prefix for OFF runs (default: same round prefix)")
    ap.add_argument("--out", default="outputs/phase2/armsrace_migration.json")
    args = ap.parse_args()

    recs = {json.loads(l)["id"]: json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines()
            if l.strip()}
    dfs = {k: pd.read_csv(io.StringIO(v["data"])) for k, v in recs.items()}

    table = {}
    for rnd in args.rounds:
        for arm in args.arms:
            prefix = (args.off_from or rnd) if arm == "off" else rnd
            for s in SEEDS:
                run_dir = ROOT / f"outputs/phase2/{prefix}_{arm}_s{s}"
                if not (run_dir / "phase2_result.json").exists():
                    print(f"[skip] {run_dir} missing", file=sys.stderr)
                    continue
                table[f"{rnd}_{arm}_s{s}"] = run_shares(run_dir, recs, dfs)

    (ROOT / args.out).write_text(json.dumps(table, indent=2))

    print(f"{'run':24s} {'snap':6s} " + " ".join(f"{f:>13s}" for f in FEATS))
    for key, snaps in table.items():
        for label in ("ep0", "final"):
            r = snaps[label]
            print(f"{key:24s} {label:6s} " +
                  " ".join(f"{r[f]:>10d}/{r['n']:<2d}" for f in FEATS))
    print(f"\nwrote {ROOT / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
