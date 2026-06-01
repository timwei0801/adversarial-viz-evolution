"""A vs B disentangling — is the post-fix PERSIST collapse caused by

  A  Blue is too strong  (catches even objectively-severe / high-r_vuln attacks), or
  B  Red attacks are too weak / config-diff-reachable attacks are STRUCTURALLY
     detectable (Red never produces high-r_vuln attacks; being caught is trivial), or
  A+B  some high-r_vuln attacks get caught (A) but high r_vuln is itself rare and
       concentrated in a few attack types (B / a structural severity ceiling).

Pure offline — reads ONLY the already-logged per-rollout rvuln files. No training,
no GPU. Writes experiments/oracle_audit/a_vs_b_analysis.json.

The PRIMARY log is the post-fix PERSIST run (the one the "Blue too strong" claim was
made on). The pre-fix baseline is loaded only as a reference for analysis (1) — to
separate "mean r_vuln rose because attacks got stronger" from "the oracle just got
more generous across the board".

Run: /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
        experiments/oracle_audit/a_vs_b_analysis.py
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List

POST = "outputs/exp25grpo_oracle_rerun_postfix/rvuln_all.jsonl"
BASE = "outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl"  # pre-fix reference
OUT = "experiments/oracle_audit/a_vs_b_analysis.json"

HI_RVULN = 0.4       # "objectively severe enough to matter"
VHI_RVULN = 0.6      # "strongly severe"
CAUGHT = 0.6         # blue_conf > 0.6 => Blue flags it (caught)
FOOLED = 0.4         # blue_conf < 0.4 => Blue misses it (fooled)


def load(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path)]


def combo_of(r: Dict[str, Any]) -> List[str]:
    c = r.get("combo")
    return list(c) if isinstance(c, list) else []


def quantiles(xs: List[float], qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> Dict[str, float]:
    if not xs:
        return {}
    s = sorted(xs)
    n = len(s)
    out = {}
    for q in qs:
        idx = min(n - 1, int(q * n))
        out[f"p{int(q*100)}"] = round(s[idx], 4)
    return out


def histogram(xs: List[float], edges) -> Dict[str, int]:
    h = {f"[{edges[i]},{edges[i+1]})": 0 for i in range(len(edges) - 1)}
    keys = list(h.keys())
    for v in xs:
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1] or (i == len(edges) - 2 and v == edges[-1]):
                h[keys[i]] += 1
                break
    return h


def analysis_1_rvuln_dist(rows, label) -> Dict[str, Any]:
    rv = [float(r.get("r_vuln", 0.0)) for r in rows]
    n = len(rv)
    edges = [0.0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    return {
        "label": label,
        "n": n,
        "mean_r_vuln": round(sum(rv) / n, 4) if n else 0,
        "histogram": histogram(rv, edges),
        "quantiles": quantiles(rv),
        "pct_ge_0.4": round(sum(1 for v in rv if v >= HI_RVULN) / n, 4) if n else 0,
        "pct_ge_0.6": round(sum(1 for v in rv if v >= VHI_RVULN) / n, 4) if n else 0,
        "pct_lt_0.01_deadzone": round(sum(1 for v in rv if v < 0.01) / n, 4) if n else 0,
    }


def analysis_2_crosstab(rows) -> Dict[str, Any]:
    n = len(rows)
    def cell(rpred, bpred):
        return sum(1 for r in rows
                   if rpred(float(r.get("r_vuln", 0.0))) and bpred(float(r.get("blue_conf", 0.0))))
    hi = lambda v: v >= HI_RVULN
    vhi = lambda v: v >= VHI_RVULN
    lo = lambda v: v < HI_RVULN
    caught = lambda b: b > CAUGHT
    fooled = lambda b: b < FOOLED
    mid = lambda b: FOOLED <= b <= CAUGHT
    n_hi = sum(1 for r in rows if hi(float(r.get("r_vuln", 0.0))))
    return {
        "n_total": n,
        "n_high_rvuln(>=0.4)": n_hi,
        "n_vhigh_rvuln(>=0.6)": sum(1 for r in rows if vhi(float(r.get("r_vuln", 0.0)))),
        "crosstab": {
            "hiRvuln_x_caught (severe & caught -> A)": cell(hi, caught),
            "hiRvuln_x_mid": cell(hi, mid),
            "hiRvuln_x_fooled (severe & fools Blue)": cell(hi, fooled),
            "loRvuln_x_caught (weak & caught)": cell(lo, caught),
            "loRvuln_x_mid": cell(lo, mid),
            "loRvuln_x_fooled (weak & not flagged)": cell(lo, fooled),
        },
        "vhigh_breakdown": {
            "vhiRvuln_x_caught": cell(vhi, caught),
            "vhiRvuln_x_fooled": cell(vhi, fooled),
        },
        "frac_of_high_rvuln_that_are_caught": round(cell(hi, caught) / n_hi, 4) if n_hi else None,
        "frac_of_high_rvuln_that_fool_blue": round(cell(hi, fooled) / n_hi, 4) if n_hi else None,
    }


def analysis_3_caught_rvuln(rows) -> Dict[str, Any]:
    caught = [float(r.get("r_vuln", 0.0)) for r in rows if float(r.get("blue_conf", 0.0)) > CAUGHT]
    fooled = [float(r.get("r_vuln", 0.0)) for r in rows if float(r.get("blue_conf", 0.0)) < FOOLED]
    edges = [0.0, 0.01, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0001]
    def summ(xs):
        if not xs:
            return {"n": 0}
        return {"n": len(xs), "mean_r_vuln": round(sum(xs) / len(xs), 4),
                "quantiles": quantiles(xs), "histogram": histogram(xs, edges),
                "pct_ge_0.4": round(sum(1 for v in xs if v >= HI_RVULN) / len(xs), 4)}
    return {"caught_blueconf>0.6": summ(caught), "fooled_blueconf<0.4": summ(fooled)}


def analysis_4_per_type(rows) -> Dict[str, Any]:
    # attribute combo-level r_vuln to each misleader type present in the combo
    by_type = defaultdict(list)
    by_type_blue = defaultdict(list)
    single = defaultdict(list)  # clean attribution: single-type combos only
    for r in rows:
        rv = float(r.get("r_vuln", 0.0))
        bc = float(r.get("blue_conf", 0.0))
        combo = combo_of(r)
        for t in combo:
            by_type[t].append(rv)
            by_type_blue[t].append(bc)
        if len(combo) == 1:
            single[combo[0]].append(rv)
    out = {}
    for t, rvs in sorted(by_type.items(), key=lambda kv: -max(kv[1])):
        out[t] = {
            "n_rollouts_with_type": len(rvs),
            "max_r_vuln": round(max(rvs), 4),
            "mean_r_vuln": round(sum(rvs) / len(rvs), 4),
            "pct_ge_0.4": round(sum(1 for v in rvs if v >= HI_RVULN) / len(rvs), 4),
            "mean_blue_conf": round(sum(by_type_blue[t]) / len(by_type_blue[t]), 4),
            "single_type_max_r_vuln": round(max(single[t]), 4) if single.get(t) else None,
        }
    # also raw mods fields (finer granularity): max r_vuln per attack field
    by_field = defaultdict(list)
    for r in rows:
        rv = float(r.get("r_vuln", 0.0))
        for m in (r.get("mods") or []):
            if isinstance(m, dict) and m.get("field"):
                by_field[m["field"]].append(rv)
    field_max = {f: round(max(v), 4) for f, v in
                 sorted(by_field.items(), key=lambda kv: -max(kv[1]))}
    return {"by_misleader_type": out, "by_attack_field_max_r_vuln": field_max}


def analysis_5_empty_context(rows) -> Dict[str, Any]:
    by_ep_empty = defaultdict(lambda: [0, 0])     # epoch -> [n_empty, n_total]
    nonempty_rle = []
    nonempty_best = []
    for r in rows:
        ep = int(r.get("epoch", 0))
        empty = len(combo_of(r)) == 0
        by_ep_empty[ep][1] += 1
        if empty:
            by_ep_empty[ep][0] += 1
        else:
            nonempty_rle.append(float(r.get("r_learnability_eff", 0.0)))
            nonempty_best.append(float(r.get("r_learnability_eff", 0.0)))
    eps = sorted(by_ep_empty)
    def emptyrate(window):
        tot = sum(by_ep_empty[e][1] for e in window)
        em = sum(by_ep_empty[e][0] for e in window)
        return round(em / tot, 4) if tot else None
    early = [e for e in eps if e <= 9]
    late = [e for e in eps if e >= 20]
    # did non-empty attacks ever earn meaningful r_learn_eff?
    n_ne = len(nonempty_rle)
    return {
        "empty_rate_early_ep0-9": emptyrate(early),
        "empty_rate_late_ep20-29": emptyrate(late),
        "empty_rate_by_epoch": {str(e): round(by_ep_empty[e][0] / by_ep_empty[e][1], 3)
                                for e in eps},
        "nonempty_attacks": {
            "n": n_ne,
            "mean_r_learn_eff": round(sum(nonempty_rle) / n_ne, 4) if n_ne else None,
            "max_r_learn_eff": round(max(nonempty_best), 4) if nonempty_best else None,
            "pct_r_learn_eff_ge_0.3": round(sum(1 for v in nonempty_rle if v >= 0.3) / n_ne, 4) if n_ne else None,
            "pct_r_learn_eff_le_0.05_near_zero": round(sum(1 for v in nonempty_rle if v <= 0.05) / n_ne, 4) if n_ne else None,
        },
    }


def main() -> None:
    post = load(POST)
    base = load(BASE)
    if not post:
        raise SystemExit(f"post-fix log not found: {POST}")

    report = {
        "post_fix_log": POST,
        "n_post": len(post),
        "thresholds": {"HI_RVULN": HI_RVULN, "VHI_RVULN": VHI_RVULN,
                       "CAUGHT_blueconf>": CAUGHT, "FOOLED_blueconf<": FOOLED},
        "analysis_1_rvuln_distribution": {
            "post_fix": analysis_1_rvuln_dist(post, "post-fix (PERSIST run)"),
            "pre_fix_reference": analysis_1_rvuln_dist(base, "pre-fix baseline") if base else None,
        },
        "analysis_2_rvuln_x_blueconf_crosstab": analysis_2_crosstab(post),
        "analysis_3_caught_attacks_rvuln_dist": analysis_3_caught_rvuln(post),
        "analysis_4_per_attack_type": analysis_4_per_type(post),
        "analysis_5_empty_combo_context": analysis_5_empty_context(post),
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)

    # ------- readable summary -------
    a1 = report["analysis_1_rvuln_distribution"]["post_fix"]
    a2 = report["analysis_2_rvuln_x_blueconf_crosstab"]
    a3 = report["analysis_3_caught_attacks_rvuln_dist"]
    print("=" * 78)
    print("A (Blue too strong) vs B (Red attacks weak / structurally detectable)")
    print("=" * 78)
    print(f"\n[1] r_vuln distribution (post-fix, n={a1['n']})")
    print(f"    mean={a1['mean_r_vuln']}  %>=0.4={a1['pct_ge_0.4']}  %>=0.6={a1['pct_ge_0.6']}  deadzone={a1['pct_lt_0.01_deadzone']}")
    print(f"    hist={a1['histogram']}")
    if report["analysis_1_rvuln_distribution"]["pre_fix_reference"]:
        pr = report["analysis_1_rvuln_distribution"]["pre_fix_reference"]
        print(f"    (pre-fix ref: mean={pr['mean_r_vuln']} %>=0.4={pr['pct_ge_0.4']} %>=0.6={pr['pct_ge_0.6']})")
    print(f"\n[2] crosstab r_vuln x blue_conf (n_high_rvuln>=0.4 = {a2['n_high_rvuln(>=0.4)']})")
    for k, v in a2["crosstab"].items():
        print(f"    {k:42s} {v}")
    print(f"    frac of high-r_vuln that are CAUGHT  = {a2['frac_of_high_rvuln_that_are_caught']}")
    print(f"    frac of high-r_vuln that FOOL Blue   = {a2['frac_of_high_rvuln_that_fool_blue']}")
    print(f"\n[3] caught (blue_conf>0.6): {a3['caught_blueconf>0.6']}")
    print(f"    fooled (blue_conf<0.4): n={a3['fooled_blueconf<0.4'].get('n')} mean_r_vuln={a3['fooled_blueconf<0.4'].get('mean_r_vuln')}")
    print(f"\n[4] per-type max r_vuln (which attacks ever reach severe):")
    for t, d in report["analysis_4_per_attack_type"]["by_misleader_type"].items():
        print(f"    {t:24s} max={d['max_r_vuln']:.3f} mean={d['mean_r_vuln']:.3f} %>=0.4={d['pct_ge_0.4']:.2f} blue_conf={d['mean_blue_conf']:.3f} n={d['n_rollouts_with_type']}")
    a5 = report["analysis_5_empty_combo_context"]
    print(f"\n[5] empty-combo: early={a5['empty_rate_early_ep0-9']} late={a5['empty_rate_late_ep20-29']}")
    print(f"    non-empty attacks: {a5['nonempty_attacks']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
