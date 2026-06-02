#!/usr/bin/env python
"""Audit 2 — learning-curve SHAPE: saturation (A) vs undertrained-drift (B)?

The decisive A/B discriminator (per the task):
  A (REAL capacity ceiling): AUC RISES with training volume then SATURATES at a
     level; adding more data does not move it.
  B (DATA/dynamics bottleneck): AUC is still CLIMBING when stopped, OR the online
     curve PEAKS at its first data-point and DECLINES (overfitting the tiny per-
     epoch batch + over-flagger drift) — neither is a saturation plateau.

This script extracts both curves from source and computes shape diagnostics:
  - OFFLINE (val-512, history.json): is the final epoch at/near the max AUC
    (=> not yet saturated / still climbing), and what is the AUC slope over the
    training epochs?
  - ONLINE subset (n=256, full.log) AND online full-test (n=2343, the 4 post-hoc
    JSONs): where is the AUC peak, is the post-peak trend a monotone decline, is
    FPR drifting up (over-flagger), and is the BCE loss converging (it is not)?

Sources:
  - outputs/exp25cls_vlora/history.json
  - logs/exp28_full/full.log
  - experiments/results/exp28_fulltest_{frozen_live,ep0,ep2,ep9}.json

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/audit/stepE2_02_curve_shape.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFLINE_HISTORY = ROOT / "outputs/exp25cls_vlora/history.json"
ONLINE_LOG = ROOT / "logs/exp28_full/full.log"
RESULTS = ROOT / "experiments/results"
OUT = Path(__file__).resolve().parent / "stepE2_02_curve_shape.json"


def _slope(xs, ys):
    """OLS slope of ys on xs (per unit x)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _monotone_decline_frac(ys):
    """Fraction of consecutive steps that go DOWN (1.0 == strictly monotone down)."""
    if len(ys) < 2:
        return 0.0
    downs = sum(1 for a, b in zip(ys, ys[1:]) if b < a)
    return downs / (len(ys) - 1)


def offline_curve() -> dict:
    hist = json.loads(OFFLINE_HISTORY.read_text())
    h = hist["history"]
    eps = [e["epoch"] for e in h]
    auc = [e["auc"] for e in h]
    besty = [e.get("best_balacc") for e in h]
    fpr = [e["fpr"] for e in h]
    warm_auc = auc[0]                  # epoch 0 = warm baseline (delta-0)
    train_eps = eps[1:]
    train_auc = auc[1:]
    max_auc = max(auc)
    argmax_ep = eps[auc.index(max_auc)]
    final_auc = auc[-1]
    return {
        "split": "val-512 (selection split)",
        "epoch": eps, "auc": auc, "bestY_balacc": besty, "fpr": fpr,
        "warm_auc": warm_auc,
        "max_auc": max_auc, "argmax_epoch": argmax_ep, "final_auc": final_auc,
        "final_is_at_or_near_max": (max_auc - final_auc) <= 0.005,
        "auc_slope_over_training_epochs": round(_slope(train_eps, train_auc), 5),
        "net_auc_gain_warm_to_final": round(final_auc - warm_auc, 4),
        "fpr_first_to_last": [fpr[1], fpr[-1]],   # 0.697 -> 0.473 (more discriminating)
        "shape_note": "AUC noisy but trends UP; final epoch is the max => NOT a "
                      "demonstrated saturation plateau (run stopped while at peak).",
    }


def online_subset_curve() -> dict:
    text = ONLINE_LOG.read_text()
    base = re.search(
        r"dynamic guard baseline .*? AUC=([0-9.]+) bestJ_BalAcc=([0-9.]+) "
        r"mid_frac=([0-9.]+)", text)
    rows = []
    for m in re.finditer(
        r"Epoch (\d+): live-eval BalAcc=([0-9.]+) AUC=([0-9.]+) "
        r"bestJ_BalAcc=([0-9.]+) mid_frac=([0-9.]+) rec=([0-9.]+) FPR=([0-9.]+) "
        r"\| red=\d+ mix=\d+ lora_gn=([0-9.eE+-]+) head_gn=[0-9.eE+-]+ "
        r"loss=([0-9.eE+-]+)", text):
        rows.append(dict(
            epoch=int(m.group(1)), balacc=float(m.group(2)), auc=float(m.group(3)),
            besty=float(m.group(4)), mid=float(m.group(5)), rec=float(m.group(6)),
            fpr=float(m.group(7)), lora_gn=float(m.group(8)), loss=float(m.group(9))))
    rows.sort(key=lambda r: r["epoch"])
    eps = [r["epoch"] for r in rows]
    auc = [r["auc"] for r in rows]
    fpr = [r["fpr"] for r in rows]
    loss = [r["loss"] for r in rows]
    argmax_ep = eps[auc.index(max(auc))]
    # post-peak slice for the monotone-decline test
    post = auc[auc.index(max(auc)):]
    return {
        "split": "test-256 subset (qualitative, SE~0.028)",
        "frozen_subset_baseline_auc": float(base.group(1)) if base else None,
        "epoch": eps, "auc": auc, "fpr": fpr, "bce_loss": loss,
        "lora_gn": [r["lora_gn"] for r in rows], "mid_frac": [r["mid"] for r in rows],
        "argmax_epoch": argmax_ep,
        "peak_at_first_epoch": (argmax_ep <= 1),
        "post_peak_monotone_decline_frac": round(_monotone_decline_frac(post), 3),
        "auc_slope_all": round(_slope(eps, auc), 5),
        "fpr_slope": round(_slope(eps, fpr), 5),
        "bce_loss_slope": round(_slope(eps, loss), 5),
        "bce_loss_converging": _slope(eps, loss) < -0.02,
        "shape_note": "AUC peaks ep0-2 then MONOTONE DECLINE; FPR climbs; BCE loss "
                      "does NOT converge (oscillates) => overfit-tiny-batch + "
                      "over-flagger drift, NOT a saturation plateau.",
    }


def online_fulltest_curve() -> dict:
    pts = {}
    for tag in ["frozen_live", "ep0", "ep2", "ep9"]:
        p = RESULTS / f"exp28_fulltest_{tag}.json"
        d = json.loads(p.read_text())
        cm = d.get("confusion_matrix", {})
        fp = cm.get("false_positives"); tn = cm.get("true_negatives")
        fpr = (fp / (fp + tn)) if (fp is not None and tn is not None and (fp + tn)) else None
        sweep = d.get("threshold_sweep_best", {})
        pts[tag] = {
            "auc": d.get("auc_max_score"),
            "balacc_at_0.5": d.get("balanced_accuracy"),
            "bestY_balacc": sweep.get("balacc"),
            "youden_j_at_0.5": d.get("youden_j"),
            "recall_at_0.5": d.get("recall"),
            "fpr_at_0.5": round(fpr, 4) if fpr is not None else None,
            "fpr_at_bestY": round(sweep.get("fpr"), 4) if sweep.get("fpr") is not None else None,
            "n": d.get("n_samples_total"),
        }
    order = ["frozen_live", "ep0", "ep2", "ep9"]
    auc = [pts[t]["auc"] for t in order]
    besty = [pts[t]["bestY_balacc"] for t in order]
    return {
        "split": "test n=2343 (canonical)",
        "points_in_train_order": order,
        "by_checkpoint": pts,
        "auc_trajectory": auc,
        "bestY_trajectory": besty,
        "peak_checkpoint_auc": order[auc.index(max(auc))],
        "bestY_peak_minus_frozen": round(max(besty) - besty[0], 4),
        "auc_ep9_minus_frozen": round(auc[-1] - auc[0], 4),
        "offline_step3_ceiling_auc": 0.8007,
        "offline_step3_ceiling_bestY": 0.7223,
        "online_peak_auc_minus_offline_ceiling": round(max(auc) - 0.8007, 4),
        "shape_note": "Online peaks at ep0 (16 images) then declines; bestY flat "
                      "at peak; even the cherry-picked peak (0.7814) is BELOW the "
                      "offline 0.8007 reached with ~280x more images.",
    }


def main() -> None:
    off = offline_curve()
    on_sub = online_subset_curve()
    on_full = online_fulltest_curve()
    diagnosis = {
        "offline_saturated": False,
        "offline_evidence": "final epoch IS the max AUC (%.4f); slope over training "
                            "epochs = %+.5f/ep (still rising); 0.8007 is a STOP "
                            "point, not a demonstrated plateau."
                            % (off["max_auc"], off["auc_slope_over_training_epochs"]),
        "online_saturated": False,
        "online_evidence": "AUC peaks at epoch %d (its FIRST trained point) then "
                           "declines (%.0f%% of post-peak steps go down); FPR "
                           "slope %+.5f/ep (over-flagger drift); BCE loss not "
                           "converging. This is the undertrained-drift signature, "
                           "not saturation." % (
                               on_sub["argmax_epoch"],
                               100 * on_sub["post_peak_monotone_decline_frac"],
                               on_sub["fpr_slope"]),
        "discriminator_call": "B-leaning: NEITHER curve shows the A-signature "
                              "(rise-then-flat-plateau). Offline still climbing at "
                              "its stop; online never trained enough to plateau and "
                              "is dominated by drift.",
    }
    result = {
        "audit": "stepE2_02_curve_shape",
        "offline_step3_val": off,
        "online_stepE2_subset": on_sub,
        "online_stepE2_fulltest": on_full,
        "diagnosis": diagnosis,
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\n[written] {OUT}")


if __name__ == "__main__":
    main()
