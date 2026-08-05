#!/usr/bin/env python3
"""Aggregate exp31 (EXP-2-stabilized) 3-seed post-hoc results -> peak table + GATE.

Reads the per-seed trajectory JSONs written by exp31_posthoc_eval.py and the warm
baseline, then:
  * builds the 3-seed best-Youden PEAK table (epoch, AUC, bestY, FPR@bestY, FPR@0.5,
    mid_frac, drift-onset epoch),
  * computes 3-seed peak mean +/- std,
  * evaluates the L2 GATE (3 conditions) and prints the verdict,
  * writes experiments/results/exp31/exp31_3seed_summary.json.

GATE (L2 "stably holds the supervised 0.80 level"):
  (1) all 3 seeds' best-Youden peak hold AUC >= 0.795 AND bestY >= 0.715
  (2) 3-seed peak mean +/- std is tight: std(AUC) <= 0.015 AND std(bestY) <= 0.015
      (~ the n=2343 single-measurement SE; "peak is stable, not one lucky seed")
  (3) peak FPR not out of control: peak FPR@bestY <= warm FPR@bestY + 0.05 (noise)
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
RES = PROJECT / "experiments/results/exp31"
SEEDS = [42, 123, 456]

AUC_HOLD = 0.795
BESTY_HOLD = 0.715
STD_MAX = 0.015


def drift_onset(traj: dict) -> int | None:
    """First epoch e (>=2) where FPR@0.5 rose 2 epochs in a row, cumulatively >+0.05."""
    eps = sorted(int(e) for e in traj)
    f = {e: traj[str(e)]["fpr_at_05"] for e in eps}
    for i in range(2, len(eps)):
        e, e1, e2 = eps[i], eps[i - 1], eps[i - 2]
        if f[e] > f[e1] > f[e2] and (f[e] - f[e2]) > 0.05:
            return e
    return None


def main() -> int:
    warm_path = RES / "warm_fulltest.json"
    warm_fpr_bestY = None
    warm_auc = warm_bestY = None
    if warm_path.exists():
        wb = json.loads(warm_path.read_text())
        warm_auc = wb["auc_max_score"]
        warm_bestY = wb["threshold_sweep_best"]["balacc"]
        warm_fpr_bestY = wb["threshold_sweep_best"]["fpr"]

    peaks = {}
    for s in SEEDS:
        tpath = RES / f"seed{s}" / f"seed{s}_trajectory.json"
        if not tpath.exists():
            print(f"  seed {s}: trajectory MISSING ({tpath}) — not yet run")
            continue
        tj = json.loads(tpath.read_text())
        peak = tj["bestY_peak"]
        do = drift_onset(tj["trajectory"])
        peaks[s] = {
            "peak_epoch": peak["epoch"],
            "auc": peak["auc"],
            "bestY": peak["bestY_balacc"],
            "fpr_at_bestY": peak["fpr_at_bestY"],
            "fpr_at_05": peak["fpr_at_05"],
            "mid_frac": peak["mid_frac"],
            "drift_onset_epoch": do,
            "n_epochs": tj["n_epochs_evaluated"],
        }

    print("\n================ exp31 EXP-2-stabilized — 3-seed best-Youden PEAK table ================")
    if warm_auc is not None:
        print(f"WARM (offline Step-3, supervised baseline): AUC {warm_auc:.4f}  "
              f"bestY {warm_bestY:.4f}  FPR@bestY {warm_fpr_bestY:.3f}")
    print(f"{'seed':>5} {'peakEp':>6} {'AUC':>7} {'bestY':>7} {'FPR@bY':>7} {'FPR@.5':>7} "
          f"{'mid':>6} {'drift@':>7}")
    for s in SEEDS:
        if s not in peaks:
            print(f"{s:>5}   (pending)")
            continue
        p = peaks[s]
        print(f"{s:>5} {p['peak_epoch']:>6} {p['auc']:>7.4f} {p['bestY']:>7.4f} "
              f"{p['fpr_at_bestY']:>7.3f} {p['fpr_at_05']:>7.3f} {p['mid_frac']:>6.3f} "
              f"{str(p['drift_onset_epoch']):>7}")

    summary = {"exp": "exp31_exp2stab_warmstart_3seed",
               "warm_baseline": {"auc": warm_auc, "bestY": warm_bestY,
                                 "fpr_at_bestY": warm_fpr_bestY},
               "seeds": peaks, "gate": {}, "verdict": None}

    if len(peaks) < 3:
        print(f"\n>>> Only {len(peaks)}/3 seeds present — GATE pending.")
        (RES / "exp31_3seed_summary.json").write_text(json.dumps(summary, indent=2))
        return 0

    aucs = [peaks[s]["auc"] for s in SEEDS]
    bestys = [peaks[s]["bestY"] for s in SEEDS]
    fprs = [peaks[s]["fpr_at_bestY"] for s in SEEDS]
    mean_std = lambda xs: (statistics.mean(xs), statistics.pstdev(xs))
    auc_m, auc_sd = mean_std(aucs)
    by_m, by_sd = mean_std(bestys)
    fpr_m, fpr_sd = mean_std(fprs)

    print(f"\n3-seed peak AUC:   mean {auc_m:.4f} +/- {auc_sd:.4f}")
    print(f"3-seed peak bestY: mean {by_m:.4f} +/- {by_sd:.4f}")
    print(f"3-seed peak FPR@bestY: mean {fpr_m:.3f} +/- {fpr_sd:.3f}")

    # GATE 1
    g1 = all(peaks[s]["auc"] >= AUC_HOLD and peaks[s]["bestY"] >= BESTY_HOLD for s in SEEDS)
    g1_detail = {s: {"auc_ok": peaks[s]["auc"] >= AUC_HOLD,
                     "bestY_ok": peaks[s]["bestY"] >= BESTY_HOLD} for s in SEEDS}
    # GATE 2
    g2 = (auc_sd <= STD_MAX) and (by_sd <= STD_MAX)
    # GATE 3
    fpr_ceiling = (warm_fpr_bestY + 0.05) if warm_fpr_bestY is not None else None
    g3 = all(peaks[s]["fpr_at_bestY"] <= fpr_ceiling for s in SEEDS) if fpr_ceiling else None

    summary["gate"] = {
        "g1_all_hold": {"pass": g1, "thresholds": {"auc>=": AUC_HOLD, "bestY>=": BESTY_HOLD},
                        "per_seed": g1_detail},
        "g2_std_small": {"pass": g2, "std_max": STD_MAX,
                         "auc_std": auc_sd, "bestY_std": by_sd},
        "g3_fpr_controlled": {"pass": g3, "fpr_ceiling@bestY": fpr_ceiling,
                              "per_seed_fpr": {s: peaks[s]["fpr_at_bestY"] for s in SEEDS}},
        "peak_mean_std": {"auc": [auc_m, auc_sd], "bestY": [by_m, by_sd],
                          "fpr_at_bestY": [fpr_m, fpr_sd]},
    }
    all_pass = bool(g1 and g2 and (g3 if g3 is not None else False))
    verdict = ("L2-STABLE (站穩): blue holds the supervised 0.80 level across all 3 seeds"
               if all_pass else
               "L2-MARGINAL (邊緣): not all 3 GATE conditions pass — honest record, not stably held")
    summary["verdict"] = verdict

    print("\n---------------- L2 GATE ----------------")
    print(f"  (1) all 3 hold AUC>={AUC_HOLD} & bestY>={BESTY_HOLD}: {'PASS' if g1 else 'FAIL'}")
    print(f"  (2) peak std small (<= {STD_MAX}): {'PASS' if g2 else 'FAIL'}  "
          f"[AUC std {auc_sd:.4f}, bestY std {by_sd:.4f}]")
    if g3 is None:
        print(f"  (3) peak FPR controlled: UNKNOWN (warm baseline missing)")
    else:
        print(f"  (3) peak FPR@bestY <= warm+0.05 ({fpr_ceiling:.3f}): {'PASS' if g3 else 'FAIL'}")
    print(f"\n>>> VERDICT: {verdict}")

    (RES / "exp31_3seed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {RES / 'exp31_3seed_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
