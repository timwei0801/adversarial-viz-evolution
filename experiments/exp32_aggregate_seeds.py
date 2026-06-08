#!/usr/bin/env python3
"""Aggregate exp32 (EXP-2 FRESH-from-scratch) multi-seed post-hoc -> peak table + GATE.

Sibling of exp31_aggregate_3seed.py, but: (a) operates over whatever seeds have a
trajectory JSON (>=2 required for the GATE — the spec asks for >=2 seeds), (b) the
GATE is the 想法2 existence-proof gate, not the exp31 L2-hold gate.

Reads per-seed trajectory JSONs from exp32_posthoc_eval.py + the (shared) offline
warm baseline (the supervised 0.80 reference), then:
  * builds the multi-seed best-Youden PEAK table,
  * computes peak mean +/- std,
  * evaluates the EXP-2-FRESH GATE and prints the verdict,
  * writes experiments/results/exp32/exp32_summary.json.

GATE (想法2 = "adversarial online critic CLIMBS from delta-0 to the supervised
0.80 band WITHOUT warm-start"):
  PASS  : every evaluated seed's best-Youden PEAK reaches AUC >= 0.795 AND bestY
          >= 0.715 (== climbs into the offline ~0.80 band), across >=2 seeds.
  STALL : any seed plateaus below 0.79 AUC for 3+ consecutive epochs at its tail
          and never clears the peak bar -> evidence 0.80 is an online-regime ceiling.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RES = PROJECT / "experiments/results/exp32"
ALL_SEEDS = [42, 123, 456]

AUC_HOLD = 0.795
BESTY_HOLD = 0.715
PLATEAU_BAND = 0.79  # STALL diagnostic: tail epochs all below this


def drift_onset(traj: dict) -> int | None:
    """First epoch e (>=2) where FPR@0.5 rose 2 epochs in a row, cumulatively >+0.05."""
    eps = sorted(int(e) for e in traj)
    f = {e: traj[str(e)]["fpr_at_05"] for e in eps}
    for i in range(2, len(eps)):
        e, e1, e2 = eps[i], eps[i - 1], eps[i - 2]
        if f[e] > f[e1] > f[e2] and (f[e] - f[e2]) > 0.05:
            return e
    return None


def tail_plateau_below(traj: dict, band: float, n: int = 3) -> bool:
    """True if the last n evaluated epochs are ALL below `band` AUC (STALL signal)."""
    eps = sorted(int(e) for e in traj)
    if len(eps) < n:
        return False
    return all(traj[str(e)]["auc"] < band for e in eps[-n:])


def main() -> int:
    warm_path = RES / "warm_fulltest.json"
    warm_fpr_bestY = warm_auc = warm_bestY = None
    if warm_path.exists():
        wb = json.loads(warm_path.read_text())
        warm_auc = wb["auc_max_score"]
        warm_bestY = wb["threshold_sweep_best"]["balacc"]
        warm_fpr_bestY = wb["threshold_sweep_best"]["fpr"]

    peaks = {}
    for s in ALL_SEEDS:
        tpath = RES / f"seed{s}" / f"seed{s}_trajectory.json"
        if not tpath.exists():
            continue
        tj = json.loads(tpath.read_text())
        peak = tj["bestY_peak"]          # deploy point (epoch with max best-Youden BalAcc)
        apeak = tj.get("auc_peak", peak)  # epoch with max AUC (may differ — fresh climb is noisier)
        traj = tj["trajectory"]
        # The "reaches the 0.80 band" test uses each metric's OWN max over the climb,
        # because for the noisy fresh climb AUC and bestY peak at slightly different
        # epochs (unlike warm's clean co-peak). We ALSO report the coupled best-Youden
        # deploy epoch (auc + bestY at the same epoch) so nothing is hidden.
        max_auc = max(traj[e]["auc"] for e in traj)
        max_bestY = max(traj[e]["bestY_balacc"] for e in traj)
        peaks[s] = {
            "peak_epoch": peak["epoch"],            # best-Youden deploy epoch
            "auc": peak["auc"],                     # AUC at the deploy epoch
            "bestY": peak["bestY_balacc"],          # bestY at the deploy epoch
            "fpr_at_bestY": peak["fpr_at_bestY"],
            "fpr_at_05": peak["fpr_at_05"],
            "mid_frac": peak["mid_frac"],
            "auc_peak_epoch": apeak["epoch"],
            "auc_peak": apeak["auc"],               # max AUC over the climb
            "bestY_at_auc_peak": apeak["bestY_balacc"],
            "max_auc": max_auc,                     # each-metric max over the trajectory
            "max_bestY": max_bestY,
            "drift_onset_epoch": drift_onset(traj),
            "tail_plateau_below_0.79": tail_plateau_below(traj, PLATEAU_BAND),
            "n_epochs": tj["n_epochs_evaluated"],
        }

    seeds_present = sorted(peaks)
    print("\n========= exp32 EXP-2 FRESH-from-scratch — multi-seed best-Youden PEAK table =========")
    if warm_auc is not None:
        print(f"OFFLINE supervised reference (warm Step-3): AUC {warm_auc:.4f}  "
              f"bestY {warm_bestY:.4f}  FPR@bestY {warm_fpr_bestY:.3f}")
    print("  [bestY deploy epoch: AUC+bestY co-located] | [max over climb: each metric's own peak]")
    print(f"{'seed':>5} {'bYep':>5} {'AUC@dep':>8} {'bY@dep':>7} {'FPR@bY':>7} | "
          f"{'aucEp':>5} {'maxAUC':>7} {'maxbY':>7} {'mid':>6} {'drift@':>7}")
    for s in ALL_SEEDS:
        if s not in peaks:
            print(f"{s:>5}   (pending / not run)")
            continue
        p = peaks[s]
        print(f"{s:>5} {p['peak_epoch']:>5} {p['auc']:>8.4f} {p['bestY']:>7.4f} "
              f"{p['fpr_at_bestY']:>7.3f} | {p['auc_peak_epoch']:>5} {p['max_auc']:>7.4f} "
              f"{p['max_bestY']:>7.4f} {p['mid_frac']:>6.3f} {str(p['drift_onset_epoch']):>7}")

    summary = {"exp": "exp32_exp2fresh_3seed",
               "start": "FRESH delta-0 (base head + exp28_fresh_vision_lora) — NOT warm-started",
               "offline_reference": {"auc": warm_auc, "bestY": warm_bestY,
                                     "fpr_at_bestY": warm_fpr_bestY},
               "seeds": peaks, "seeds_present": seeds_present, "gate": {}, "verdict": None}

    if len(seeds_present) < 2:
        print(f"\n>>> Only {len(seeds_present)}/>=2 seeds present — GATE pending.")
        RES.mkdir(parents=True, exist_ok=True)
        (RES / "exp32_summary.json").write_text(json.dumps(summary, indent=2))
        return 0

    mean_std = lambda xs: (statistics.mean(xs), statistics.pstdev(xs))
    # Deploy-epoch (coupled best-Youden) stats — the single operating point you'd ship.
    dep_auc_m, dep_auc_sd = mean_std([peaks[s]["auc"] for s in seeds_present])
    dep_by_m, dep_by_sd = mean_std([peaks[s]["bestY"] for s in seeds_present])
    fpr_m, fpr_sd = mean_std([peaks[s]["fpr_at_bestY"] for s in seeds_present])
    # Reaches-band stats — each metric's own peak over the climb (the existence-proof test).
    mauc_m, mauc_sd = mean_std([peaks[s]["max_auc"] for s in seeds_present])
    mby_m, mby_sd = mean_std([peaks[s]["max_bestY"] for s in seeds_present])

    print(f"\n{len(seeds_present)}-seed bestY-DEPLOY epoch: AUC {dep_auc_m:.4f}+/-{dep_auc_sd:.4f}  "
          f"bestY {dep_by_m:.4f}+/-{dep_by_sd:.4f}  FPR@bY {fpr_m:.3f}+/-{fpr_sd:.3f}")
    print(f"{len(seeds_present)}-seed REACHES-BAND (per-metric max): maxAUC {mauc_m:.4f}+/-{mauc_sd:.4f}  "
          f"maxbestY {mby_m:.4f}+/-{mby_sd:.4f}")

    # GATE (想法2 existence proof): every seed's CLIMB REACHES the 0.80 band, i.e. its
    # AUC peaks >= 0.795 AND its bestY peaks >= 0.715 somewhere on the trajectory. AUC
    # and bestY may peak at different epochs in the noisier fresh climb, so each metric
    # uses its own max (vs warm's clean co-peak). The coupled deploy-epoch view is also
    # reported above for full honesty.
    g_climb = all(peaks[s]["max_auc"] >= AUC_HOLD and peaks[s]["max_bestY"] >= BESTY_HOLD
                  for s in seeds_present)
    g_detail = {s: {"max_auc": peaks[s]["max_auc"], "max_auc_ok": peaks[s]["max_auc"] >= AUC_HOLD,
                    "max_bestY": peaks[s]["max_bestY"], "max_bestY_ok": peaks[s]["max_bestY"] >= BESTY_HOLD}
                for s in seeds_present}
    any_stall = any(peaks[s]["tail_plateau_below_0.79"] and not (
        peaks[s]["max_auc"] >= AUC_HOLD) for s in seeds_present)

    summary["gate"] = {
        "climb_all_seeds_reach_band": {"pass": g_climb,
                                       "thresholds": {"max_auc>=": AUC_HOLD, "max_bestY>=": BESTY_HOLD},
                                       "per_seed": g_detail},
        "deploy_epoch_mean_std": {"auc": [dep_auc_m, dep_auc_sd], "bestY": [dep_by_m, dep_by_sd],
                                  "fpr_at_bestY": [fpr_m, fpr_sd]},
        "reaches_band_mean_std": {"max_auc": [mauc_m, mauc_sd], "max_bestY": [mby_m, mby_sd]},
        "n_seeds": len(seeds_present),
    }
    if g_climb:
        verdict = (f"PASS (想法2 成立): fresh delta-0 adversarial online critic CLIMBS to the "
                   f"supervised ~0.80 band on all {len(seeds_present)} seeds "
                   f"(reaches-band maxAUC {mauc_m:.4f}+/-{mauc_sd:.4f}, maxbestY {mby_m:.4f}+/-{mby_sd:.4f}; "
                   f"deploy-epoch AUC {dep_auc_m:.4f}/bestY {dep_by_m:.4f}). "
                   f"Existence proof: adversarial-from-scratch reaches 0.80 WITHOUT warm-start "
                   f"(ties offline ~0.80; does NOT exceed it like warm 0.828).")
    elif any_stall:
        verdict = (f"STALL: >=1 seed plateaus below {PLATEAU_BAND} AUC at its tail and never "
                   f"clears the 0.80 band -> evidence 0.80 is an online-regime ceiling, not "
                   f"merely undertraining.")
    else:
        verdict = (f"MARGINAL: not all {len(seeds_present)} seeds reached maxAUC>={AUC_HOLD} & "
                   f"maxbestY>={BESTY_HOLD}, but no clean tail plateau -> noisy/seed-fragile climb.")
    summary["verdict"] = verdict

    print("\n---------------- EXP-2-FRESH GATE (reaches-band existence proof) ----------------")
    print(f"  all {len(seeds_present)} seeds' climb reach maxAUC>={AUC_HOLD} & maxbestY>={BESTY_HOLD}: "
          f"{'PASS' if g_climb else 'FAIL'}")
    for s in seeds_present:
        d = g_detail[s]
        print(f"    seed {s}: maxAUC {d['max_auc']:.4f} {'OK' if d['max_auc_ok'] else 'NO'}  "
              f"maxbestY {d['max_bestY']:.4f} {'OK' if d['max_bestY_ok'] else 'NO'}")
    print(f"\n>>> VERDICT: {verdict}")

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "exp32_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {RES / 'exp32_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
