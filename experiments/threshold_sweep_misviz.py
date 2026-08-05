"""Post-hoc threshold sweep — zero-training BalAcc tuning for Misviz evals.

Reads existing v18 external eval JSON outputs and finds the Youden-J-
optimal threshold via sweep over [0.05, 0.95] in 0.05 steps. Reports the
shift from default threshold 0.5 to the optimal one for each adapter.

Audit item #7 (2026-05-27): the eval pipeline currently uses Blue's
``is_misleading`` boolean directly, which is effectively a threshold-0.5
decision on Blue's confidence. If Blue's confidence distribution is
shifted (over-flagger sits high, under-flagger sits low), 0.5 may not
be the operating point that maximises BalAcc / Youden J on Misviz.

This script does NOT retrain anything — it just re-computes confusion
matrices at different thresholds using the saved confidence values.

Usage:
    python experiments/threshold_sweep_misviz.py path/to/eval.json [more.json ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_eval(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def confusion_at_threshold(
    per_sample: List[Dict[str, Any]],
    threshold: float,
) -> Dict[str, int]:
    tp = fp = tn = fn = 0
    for s in per_sample:
        actual = bool(s.get("actual"))
        conf = s.get("confidence")
        if conf is None:
            continue
        try:
            pred_misleading = float(conf) >= threshold
        except (TypeError, ValueError):
            continue
        if actual and pred_misleading:
            tp += 1
        elif actual and not pred_misleading:
            fn += 1
        elif not actual and pred_misleading:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_confusion(cm: Dict[str, int]) -> Dict[str, float]:
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    n_pos = tp + fn
    n_neg = tn + fp
    recall = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    bal_acc = 0.5 * (recall + (1.0 - fpr))
    youden_j = recall - fpr
    return {
        "recall": recall,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "balanced_acc": bal_acc,
        "youden_j": youden_j,
    }


def sweep_one(
    eval_json: Dict[str, Any],
    thresholds: List[float],
) -> Dict[str, Any]:
    per_sample = eval_json.get("per_sample_predictions") or []
    rows = []
    for t in thresholds:
        cm = confusion_at_threshold(per_sample, t)
        m = metrics_from_confusion(cm)
        rows.append({"threshold": round(t, 3), **cm, **m})
    best_j = max(rows, key=lambda r: r["youden_j"]) if rows else None
    best_balacc = max(rows, key=lambda r: r["balanced_acc"]) if rows else None
    default = next(
        (r for r in rows if abs(r["threshold"] - 0.5) < 1e-6), None
    )
    return {
        "adapter": eval_json.get("adapter"),
        "n_samples": len(per_sample),
        "default_0_5": default,
        "best_youden": best_j,
        "best_balacc": best_balacc,
        "all": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="Eval JSON file(s).")
    ap.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=None,
        help="Override threshold list (default: 0.05 .. 0.95 step 0.05).",
    )
    args = ap.parse_args()

    if args.thresholds:
        thresholds = sorted(args.thresholds)
    else:
        thresholds = [round(i * 0.05, 3) for i in range(1, 20)]

    print(f"{'Adapter':<35} {'Thr':>4} {'BalAcc':>7} {'J':>7} {'Rec':>5} {'FPR':>5}")
    print("-" * 78)
    for p in args.paths:
        path = Path(p)
        try:
            ej = load_eval(path)
        except Exception as exc:
            print(f"FAILED to load {p}: {exc}")
            continue
        result = sweep_one(ej, thresholds)
        adapter = result["adapter"] or path.stem[:35]
        d = result["default_0_5"]
        b = result["best_youden"]
        bb = result["best_balacc"]
        if d:
            print(
                f"{adapter:<35} 0.50 "
                f"{d['balanced_acc']:.4f} {d['youden_j']:+.4f} "
                f"{d['recall']:.3f} {d['fpr']:.3f}  (default)"
            )
        if b and b is not d:
            print(
                f"{'':<35} {b['threshold']:.2f} "
                f"{b['balanced_acc']:.4f} {b['youden_j']:+.4f} "
                f"{b['recall']:.3f} {b['fpr']:.3f}  (best Youden J)"
            )
        if bb and bb is not d and bb is not b:
            print(
                f"{'':<35} {bb['threshold']:.2f} "
                f"{bb['balanced_acc']:.4f} {bb['youden_j']:+.4f} "
                f"{bb['recall']:.3f} {bb['fpr']:.3f}  (best BalAcc)"
            )

if __name__ == "__main__":
    main()
