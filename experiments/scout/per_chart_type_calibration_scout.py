"""SCOUT (2026-06-03, zero-GPU) — does a per-chart-type recalibration re-spread
the saturation-compressed learnability signal?

THE QUESTION
------------
Blue's confidence = max over 28 head sigmoids. The Red reward uses a "tent"
(``r_learnability = 4*c*(1-c)``, peak at c=0.5) so that Red is paid for keeping
Blue *uncertain*. On saturated chart types (e.g. pie) Blue's conf is pinned at
~0.99 → tent ≈ 0 AND nearly constant within the type → GRPO advantage
(``(r - group_mean)/group_std``) degenerates. The proposed (high-risk, retrain)
fix is a *per-chart-type* recalibration of conf before the tent. This scout asks,
fully offline: would that recover a real within-group gradient, or not?

WHAT IT DOES (no GPU, no training, no model)
--------------------------------------------
1. Load the per-rollout log(s) ``rvuln_all.jsonl`` (240 rows = 30 ep x 8
   rollouts). Keep ONLY rows where Blue scored a real rendered image
   (``conf_source == 'head'`` AND not a render-failure) — fallback/ambiguous/
   render-fail rows are EXCLUDED and counted (the "gradient-table" lesson:
   never analyse keyword-heuristic conf as if it were a Blue signal).
2. Per chart type: raw ``blue_conf`` distribution — n, mean, std, min, max,
   quantiles, **n_distinct** and **range** (the saturation ground-truth).
3. Pre-calibration within-type ``r_learnability`` std (global conf → tent).
4. Post-calibration within-type ``r_learnability`` std, simulating two per-type
   remaps of conf (rank/empirical-CDF and z-score→normal-CDF), then tent.
5. HONESTY GUARD: a per-type remap mechanically spreads ANY distribution with
   ≥2 distinct values to ~uniform — including bf16-quantisation noise on a
   saturated type. So post-cal std alone CANNOT decide the gate. We also report
   the discriminator **"does within-type conf track the attack?"**
   (between-combo conf variation): if conf is constant across attack combos
   within a type, the post-cal spread is manufactured noise, not signal.

Both the actual trainer tent (``4*c*(1-c)``) and the linear tent quoted in the
task brief (``max(0, 1-|c-0.5|*2)``) are reported; conclusions are identical.

Run:  python experiments/scout/per_chart_type_calibration_scout.py
Out:  experiments/scout/per_chart_type_calibration_scout.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from statistics import median

# reuse the audited primitives (one inspectable source of truth)
sys.path.insert(0, os.path.join(os.getcwd(), "experiments", "oracle_audit"))
sys.path.insert(0, os.getcwd())
from _audit_common import (  # noqa: E402
    chart_norm, combo_key, conf_source, is_real_blue_row, is_render_fail,
    load_rvuln, mean, std, tent,
)

DATASETS = {
    "step4_full": "outputs/exp25grpo_oracle_step4_full/rvuln_all.jsonl",
    "rerun_postfix": "outputs/exp25grpo_oracle_rerun_postfix/rvuln_all.jsonl",
}
PRIMARY = "step4_full"          # matches _audit_common default + prior committed audit
CARTESIAN_MAIN = ["bar", "line", "scatter"]   # the gate's "main" cartesian types
OUT = "experiments/scout/per_chart_type_calibration_scout.json"

# saturation thresholds for the verdict (declared up-front, not tuned to taste)
SATURATED_STD = 0.05            # raw within-type conf std below this == saturated
COMPRESSED_STD = 0.05           # pre-cal tent std below this == "signal compressed"
SIG_SPREAD = 0.10               # post-cal tent std above this == "spread is large"


# --------------------------------------------------------------------------- #
# tent variants
# --------------------------------------------------------------------------- #
def tent_actual(c: float) -> float:
    """The reward the trainer actually uses (lora_subprocess_worker_grpo_red.py
    :887): 4*c*(1-c). Identical to _audit_common.tent."""
    return tent(c)


def tent_linear(c: float) -> float:
    """The linear tent quoted in the task brief: max(0, 1-|c-0.5|*2)."""
    c = max(0.0, min(1.0, float(c)))
    return max(0.0, 1.0 - abs(c - 0.5) * 2.0)


# --------------------------------------------------------------------------- #
# per-type conf remaps (the simulated calibration)
# --------------------------------------------------------------------------- #
def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_remap(confs):
    """Empirical-CDF / average-rank percentile in (0,1). Ties share the mean
    rank. This is the 'per-type quantile calibration' — by construction it
    spreads any distinct-valued set to ~uniform, so its post-cal std is an
    UPPER BOUND on what calibration could give, NOT evidence of real signal."""
    n = len(confs)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: confs[i])
    # average rank for ties
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and confs[order[j + 1]] == confs[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return [(r + 0.5) / n for r in ranks]


def zscore_remap(confs):
    """z-score → normal CDF (centres the type's mean at conf≈0.5, preserves
    shape, parameter-free). std≈0 → all map to 0.5 (no spread: identical values
    genuinely cannot be separated)."""
    n = len(confs)
    if n == 0:
        return []
    m, s = mean(confs), std(confs)
    if s < 1e-9:
        return [0.5] * n
    return [normal_cdf((c - m) / s) for c in confs]


def quantiles(xs, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    if not xs:
        return {f"p{int(q*100)}": None for q in qs}
    s = sorted(xs)
    out = {}
    for q in qs:
        pos = q * (len(s) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        out[f"p{int(q*100)}"] = s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)
    return out


def n_distinct(xs, ndp: int = 6) -> int:
    return len({round(float(x), ndp) for x in xs})


# --------------------------------------------------------------------------- #
# per-dataset analysis
# --------------------------------------------------------------------------- #
def analyse(path: str):
    rows = load_rvuln(path)
    by_type = defaultdict(list)
    for r in rows:
        by_type[chart_norm(r.get("input_chart_type"))].append(r)

    per_type = {}
    for ct in sorted(by_type):
        rs = by_type[ct]
        n_total = len(rs)
        n_fallback = sum(1 for r in rs if conf_source(r.get("blue_conf", 0.0)) == "fallback")
        n_ambig = sum(1 for r in rs if conf_source(r.get("blue_conf", 0.0)) == "ambiguous")
        n_rfail = sum(1 for r in rs if is_render_fail(r))
        head_rows = [r for r in rs if is_real_blue_row(r)]      # head AND not render-fail
        confs = [float(r["blue_conf"]) for r in head_rows]

        if not confs:
            per_type[ct] = {"n_total": n_total, "n_head_used": 0,
                            "n_fallback_excluded": n_fallback,
                            "n_ambiguous_excluded": n_ambig,
                            "n_render_fail_excluded": n_rfail, "note": "no clean head rows"}
            continue

        # ---- raw conf distribution (the saturation ground-truth) ----
        rng = max(confs) - min(confs)
        raw_std = std(confs)

        # ---- pre-calibration r_learnability (global conf -> tent) ----
        pre_actual = [tent_actual(c) for c in confs]
        pre_linear = [tent_linear(c) for c in confs]

        # ---- post-calibration: per-type remap -> tent ----
        rk = rank_remap(confs)
        zc = zscore_remap(confs)
        post_rank_actual = [tent_actual(c) for c in rk]
        post_rank_linear = [tent_linear(c) for c in rk]
        post_z_actual = [tent_actual(c) for c in zc]
        post_z_linear = [tent_linear(c) for c in zc]

        # ---- discriminator: does within-type conf track the attack combo? ----
        by_combo = defaultdict(list)
        for r in head_rows:
            by_combo[combo_key(r.get("combo"))].append(float(r["blue_conf"]))
        combo_means = {k: round(mean(v), 4) for k, v in by_combo.items() if v}
        between_combo_std = std(list(combo_means.values())) if len(combo_means) > 1 else 0.0
        within_combo_std = mean([std(v) for v in by_combo.values() if len(v) > 1]) \
            if any(len(v) > 1 for v in by_combo.values()) else 0.0

        per_type[ct] = {
            "n_total": n_total,
            "n_fallback_excluded": n_fallback,
            "n_ambiguous_excluded": n_ambig,
            "n_render_fail_excluded": n_rfail,
            "n_head_used": len(confs),
            # raw conf
            "conf_mean": round(mean(confs), 4),
            "conf_std": round(raw_std, 4),
            "conf_median": round(median(confs), 4),
            "conf_min": round(min(confs), 4),
            "conf_max": round(max(confs), 4),
            "conf_range": round(rng, 4),
            "conf_n_distinct": n_distinct(confs),
            "conf_quantiles": {k: (round(v, 4) if v is not None else None)
                               for k, v in quantiles(confs).items()},
            "frac_ge_0.9": round(sum(1 for c in confs if c >= 0.9) / len(confs), 3),
            "saturated": bool(raw_std < SATURATED_STD),
            # pre vs post within-type r_learnability std
            "r_std": {
                "pre_actual_4cc": round(std(pre_actual), 4),
                "pre_linear": round(std(pre_linear), 4),
                "post_rank_actual_4cc": round(std(post_rank_actual), 4),
                "post_rank_linear": round(std(post_rank_linear), 4),
                "post_zscore_actual_4cc": round(std(post_z_actual), 4),
                "post_zscore_linear": round(std(post_z_linear), 4),
            },
            "r_mean": {
                "pre_actual_4cc": round(mean(pre_actual), 4),
                "post_rank_actual_4cc": round(mean(post_rank_actual), 4),
                "post_zscore_actual_4cc": round(mean(post_z_actual), 4),
            },
            # honesty discriminator
            "attack_tracking": {
                "n_combos": len(combo_means),
                "between_combo_conf_std": round(between_combo_std, 4),
                "within_combo_conf_std": round(within_combo_std, 4),
                "combo_means": combo_means,
            },
        }
    return {"n_rows": len(rows), "per_type": per_type}


def verdict(primary_per_type) -> dict:
    """Decide GATE B from RAW within-type conf std + the cartesian-main premise —
    NOT from the (mechanically inflated) post-cal std."""
    notes = []
    main = {ct: primary_per_type.get(ct) for ct in CARTESIAN_MAIN}

    # (1) Is the signal actually compressed on the cartesian-main types?
    main_pre_std = {ct: m["r_std"]["pre_actual_4cc"] for ct, m in main.items() if m and "r_std" in m}
    main_conf_std = {ct: m["conf_std"] for ct, m in main.items() if m and "conf_std" in m}
    compressed_main = [ct for ct, v in main_pre_std.items() if v < COMPRESSED_STD]
    has_spread_main = [ct for ct, v in main_conf_std.items() if v >= SATURATED_STD]

    # (2) Which types are genuinely saturated (raw conf std ~0)?
    saturated = [ct for ct, m in primary_per_type.items()
                 if isinstance(m, dict) and m.get("saturated")]

    # PASS condition (task): cartesian-main pre-cal std ~0 AND post-cal >> 0.
    pass_premise = len(compressed_main) >= 2  # >=2 of bar/line/scatter compressed pre-cal
    if pass_premise:
        post_ok = all(
            max(main[ct]["r_std"]["post_rank_actual_4cc"],
                main[ct]["r_std"]["post_zscore_actual_4cc"]) >= SIG_SPREAD
            for ct in compressed_main
        )
    else:
        post_ok = False

    if pass_premise and post_ok:
        gate = "PASS"
        notes.append("cartesian-main types were compressed pre-cal AND calibration "
                     "re-spreads them >> 0 → path ALIVE.")
    else:
        gate = "FAIL"
        if has_spread_main:
            notes.append(
                f"PASS premise FALSE: cartesian-main {has_spread_main} already carry "
                f"large raw conf std (not threshold-compressed) → they are NOT the "
                f"bottleneck and need no per-type calibration.")
        if saturated:
            notes.append(
                f"Genuinely saturated types {saturated} have raw conf std < "
                f"{SATURATED_STD}; a per-type remap can only manufacture spurious "
                f"spread from bf16-quantisation noise (see attack_tracking) → the "
                f"missing gradient is NOT recoverable. FAIL branch (frozen-critic "
                f"saturation ceiling).")
    return {
        "gate_B": gate,
        "cartesian_main_conf_std": main_conf_std,
        "cartesian_main_pre_cal_r_std": main_pre_std,
        "compressed_cartesian_main": compressed_main,
        "saturated_types": saturated,
        "notes": notes,
        "thresholds": {"saturated_std": SATURATED_STD, "compressed_std": COMPRESSED_STD,
                       "sig_spread": SIG_SPREAD},
    }


def main() -> None:
    out = {"datasets": {}, "primary": PRIMARY,
           "tent_actual": "4*c*(1-c)  (trainer reward)",
           "tent_linear": "max(0, 1-|c-0.5|*2)  (task-brief quote)"}
    for name, path in DATASETS.items():
        if not os.path.exists(path):
            out["datasets"][name] = {"error": f"missing: {path}"}
            continue
        out["datasets"][name] = analyse(path)

    primary = out["datasets"][PRIMARY]["per_type"]
    out["verdict"] = verdict(primary)

    # ---- console report ----
    print("=" * 92)
    print("PER-CHART-TYPE CALIBRATION SCOUT — can calibration re-spread the "
          "saturation-compressed signal?")
    print(f"primary dataset: {DATASETS[PRIMARY]}")
    print("=" * 92)
    hdr = (f"{'type':11s} {'nhead':>5s} {'conf_mean':>9s} {'conf_std':>8s} "
           f"{'rng':>6s} {'ndist':>5s} | {'pre_r_std':>9s} "
           f"{'post_rank':>9s} {'post_z':>7s} | {'btwn_combo_conf_std':>19s}")
    print(hdr)
    print("-" * len(hdr))
    for ct in sorted(primary):
        m = primary[ct]
        if m.get("n_head_used", 0) == 0:
            print(f"{ct:11s}  (no clean head rows; "
                  f"fb={m['n_fallback_excluded']} amb={m['n_ambiguous_excluded']} "
                  f"rfail={m['n_render_fail_excluded']})")
            continue
        rs = m["r_std"]
        sat = " SAT" if m["saturated"] else ""
        print(f"{ct:11s} {m['n_head_used']:5d} {m['conf_mean']:9.3f} "
              f"{m['conf_std']:8.3f} {m['conf_range']:6.3f} {m['conf_n_distinct']:5d} | "
              f"{rs['pre_actual_4cc']:9.3f} {rs['post_rank_actual_4cc']:9.3f} "
              f"{rs['post_zscore_actual_4cc']:7.3f} | "
              f"{m['attack_tracking']['between_combo_conf_std']:19.3f}{sat}")

    v = out["verdict"]
    print("\n" + "=" * 92)
    print(f"GATE B: {v['gate_B']}")
    for n in v["notes"]:
        print("  - " + n)
    print("=" * 92)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
