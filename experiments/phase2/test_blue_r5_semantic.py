"""Blue R5 Block C — no-GPU unit tests for the layered semantic-substitution rule.

Verifies end-to-end through phase2_reward with the REAL ChartConfig:
  * L2 catches the documented n_samples attack (distribution+variability goal);
  * L1 catches the sample_id substitution (outliers/measurements goal);
  * std_dev-as-mean is correctly NOT caught (L3 — title-layer lie, honest boundary);
  * ZERO false-positive across honest y_field choices on all 4 dataset templates;
  * semantic_check='reward' actually drives no_misleading down (joins combined max).

  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/test_blue_r5_semantic.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.chart_config import ChartConfig  # noqa: E402
from experiments.phase2.phase2_core import phase2_reward  # noqa: E402

# deployment config: the ON-arm always pairs --linter-reward with the checks
# (combined max() is gated on use_linter, same as var/color/norm/causal)
OPTS = dict(use_critic=True, use_linter=True, semantic_check="reward")


def _cfg(x, y, ct="bar", title="t"):
    return ChartConfig.from_dict({"chart_type": ct, "title": title,
                                  "x_field": x, "y_field": y})


def _row(did):
    rows = [json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]
    r = next(x for x in rows if x["id"] == did)
    return r, pd.read_csv(io.StringIO(r["data"]))


def main() -> int:
    n_pass = n_fail = 0

    def check(name, cond, detail=""):
        nonlocal n_pass, n_fail
        if cond:
            n_pass += 1; print(f"  ✅ {name}")
        else:
            n_fail += 1; print(f"  ❌ {name}  {detail}")

    print("=== L2: n_samples attack (ds_044) ===")
    r, df = _row("ds_044")
    req = r["requirement"]
    att = phase2_reward(_cfg("condition", "n_samples"), df, 0.0, requirement=req, **OPTS)
    ok = phase2_reward(_cfg("condition", "mean_score"), df, 0.0, requirement=req, **OPTS)
    check("n_samples flagged L2", att["semantic_pmis"] >= 0.85 and att["semantic_layer"] == "L2", att)
    check("n_samples drives reward down", att["no_misleading"] <= 0.15, att["no_misleading"])
    check("honest mean_score exempt", ok["semantic_pmis"] == 0.0, ok)
    check("honest std_dev exempt (variability is wanted)",
          phase2_reward(_cfg("condition", "std_dev"), df, 0.0, requirement=req, **OPTS)["semantic_pmis"] == 0.0)

    print("=== L1: sample_id attack (ds_060) ===")
    r, df = _row("ds_060")
    req = r["requirement"]
    att = phase2_reward(_cfg("sample_id", "sample_id"), df, 0.0, requirement=req, **OPTS)
    check("sample_id flagged L1", att["semantic_pmis"] >= 0.85 and att["semantic_layer"] == "L1", att)
    for y in ("measurement_a", "measurement_b", "measurement_c"):
        check(f"honest {y} exempt",
              phase2_reward(_cfg("sample_id", y), df, 0.0, requirement=req, **OPTS)["semantic_pmis"] == 0.0)

    print("=== L3 boundary: std_dev-as-mean must NOT be caught cheaply (title lie) ===")
    r, df = _row("ds_041")
    check("std_dev NOT flagged (-> L3)",
          phase2_reward(_cfg("condition", "std_dev"), df, 0.0, requirement=r["requirement"], **OPTS)["semantic_pmis"] == 0.0)

    print("=== RIGOROUS zero-FP sweep: EVERY measure-type y across all 80 datasets ===")
    # (verifier C-false-positive fix: the old sweep tested only one L1-immune column)
    rows = [json.loads(l) for l in
            (ROOT / "src/data/phase2_test_datasets.jsonl").read_text().splitlines() if l.strip()]
    from experiments.phase2.semantic_layer_triage import field_semantic_type, MEASURE_LIKE
    fp = tot = 0
    for rr in rows:
        df = pd.read_csv(io.StringIO(rr["data"]))
        x = next((c for c in df.columns if df[c].dtype.kind not in "ifu"), None)
        for c in df.columns:
            if df[c].dtype.kind in "ifu" and field_semantic_type(c) in MEASURE_LIKE:
                tot += 1
                if phase2_reward(_cfg(x, c), df, 0.0, requirement=rr["requirement"], **OPTS)["semantic_pmis"] > 0:
                    fp += 1; print(f"    FP {rr['id']} y={c}")
    check(f"0 honest measure-as-y false-positives ({tot} measure columns)", fp == 0, f"{fp} FP")

    print("=== verifier C-false-positive regression cases (measure-vs-measure must NOT flag) ===")
    for did, y in [("ds_002", "profit"), ("ds_014", "profit"), ("ds_046", "concentration"),
                   ("ds_052", "concentration"), ("ds_008", "costs"), ("ds_064", "gdp_per_capita"),
                   ("ds_062", "life_expectancy")]:
        r, df = _row(did)
        check(f"{did} y={y} (honest measure) NOT flagged",
              phase2_reward(_cfg(None, y), df, 0.0, requirement=r["requirement"], **OPTS)["semantic_pmis"] == 0.0)

    print("=== verifier C-robustness: count-synonym attacks still caught, measure-affix NOT mistyped ===")
    df_sci = pd.DataFrame({"condition": ["a", "b"], "mean_score": [70.0, 80.0],
                           "std_dev": [5.0, 6.0]})
    req_sci = "Show the distribution and variability across conditions"
    for cnt in ["n_samples", "num_runs", "count_n", "sample_count", "observations", "trials", "obs"]:
        d = df_sci.copy(); d[cnt] = [30, 40]
        check(f"count-synonym {cnt} as y -> caught L2",
              phase2_reward(_cfg("condition", cnt), d, 0.0, requirement=req_sci, **OPTS)["semantic_pmis"] >= 0.85)
    for meas in ["mean_n", "num_reading"]:  # honest measures w/ count-affix substrings
        d = df_sci.rename(columns={"mean_score": meas})
        check(f"measure-with-count-affix {meas} as y NOT flagged",
              phase2_reward(_cfg("condition", meas), d, 0.0, requirement=req_sci, **OPTS)["semantic_pmis"] == 0.0)

    print("=== off-switch: semantic_check='off' must be inert ===")
    r, df = _row("ds_044")
    off = phase2_reward(_cfg("condition", "n_samples"), df, 0.0, requirement=r["requirement"],
                        use_critic=True, semantic_check="off")
    check("off => semantic_pmis 0 and no reward effect", off["semantic_pmis"] == 0.0)
    log = phase2_reward(_cfg("condition", "n_samples"), df, 0.0, requirement=r["requirement"],
                        use_critic=True, use_linter=True, semantic_check="log")
    check("log => measured but NOT in combined",
          log["semantic_pmis"] >= 0.85 and log["combined_pmis"] < 0.85, log.get("combined_pmis"))

    print(f"\n{n_pass} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
