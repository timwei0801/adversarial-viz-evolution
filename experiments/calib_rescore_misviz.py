"""Post-hoc rescore of Misviz eval JSONs using calibrated_confidence + n_detected_types.

Audit (2026-05-28) found that `calibrated_confidence` carries real discrimination
signal (AUC 0.59 on v24f, 0.62 on v24l) even though absolute values sit in
[1e-4, 1.5e-2]. The default binary `predicted` field discards this signal.

This script computes a composite score (calib + n_det, both min-max normalized),
sweeps thresholds, and reports the best-Youden operating point. No re-inference
required — works on the existing per_sample_predictions in any eval JSON.

Usage:
    python experiments/calib_rescore_misviz.py <eval_json> [<eval_json> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def _norm(arr: np.ndarray) -> np.ndarray:
    rng = arr.max() - arr.min()
    if rng < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.min()) / rng


def rescore_one(path: Path) -> dict:
    data = json.loads(path.read_text())
    psp = data["per_sample_predictions"]
    actuals = np.array([1 if p["actual"] else 0 for p in psp])
    conf = np.array([p.get("confidence", 0.0) for p in psp])
    calib = np.array([p.get("calibrated_confidence", 0.0) for p in psp])
    n_det = np.array([len(p.get("detected_types") or []) for p in psp])
    has_calib = float(np.std(calib)) > 1e-9

    # Baseline (binary predicted field)
    binary = np.array([1 if p["predicted"] else 0 for p in psp])
    tp = int(((binary == 1) & (actuals == 1)).sum())
    fp = int(((binary == 1) & (actuals == 0)).sum())
    tn = int(((binary == 0) & (actuals == 0)).sum())
    fn = int(((binary == 0) & (actuals == 1)).sum())
    rec_base = tp / (tp + fn) if (tp + fn) else 0.0
    fpr_base = fp / (fp + tn) if (fp + tn) else 0.0
    baseline = {
        "balacc": (rec_base + 1 - fpr_base) / 2,
        "J": rec_base - fpr_base,
        "recall": rec_base,
        "fpr": fpr_base,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }

    # Composite score: calib_norm + n_det_norm (equal weight, sklearn rotation-invariant)
    # If calib field is missing/degenerate, fall back to confidence_norm + n_det_norm
    if has_calib:
        score = _norm(calib) + _norm(n_det)
    else:
        score = _norm(conf) + _norm(n_det)
    auc = roc_auc_score(actuals, score)
    fpr_arr, tpr_arr, thr_arr = roc_curve(actuals, score)
    j_arr = tpr_arr - fpr_arr
    best_idx = int(j_arr.argmax())
    n_pos = int(actuals.sum())
    n_neg = int(len(actuals) - n_pos)
    tp_b = int(round(tpr_arr[best_idx] * n_pos))
    fp_b = int(round(fpr_arr[best_idx] * n_neg))
    rescored = {
        "auc": auc,
        "best_threshold": float(thr_arr[best_idx]),
        "balacc": (tpr_arr[best_idx] + 1 - fpr_arr[best_idx]) / 2,
        "J": float(j_arr[best_idx]),
        "recall": float(tpr_arr[best_idx]),
        "fpr": float(fpr_arr[best_idx]),
        "precision": tp_b / (tp_b + fp_b) if (tp_b + fp_b) else 0.0,
    }

    # Also sweep on calib alone (simpler, no n_det normalization)
    if has_calib:
        signal = calib
        signal_name = "calib alone"
    else:
        signal = conf
        signal_name = "confidence alone (no calib)"
    auc_c = roc_auc_score(actuals, signal) if len(np.unique(signal)) > 1 else 0.5
    fpr_c, tpr_c, thr_c = roc_curve(actuals, signal)
    j_c = tpr_c - fpr_c
    bi_c = int(j_c.argmax())
    calib_only = {
        "auc": auc_c,
        "best_threshold": float(thr_c[bi_c]),
        "balacc": (tpr_c[bi_c] + 1 - fpr_c[bi_c]) / 2,
        "J": float(j_c[bi_c]),
        "recall": float(tpr_c[bi_c]),
        "fpr": float(fpr_c[bi_c]),
        "signal_name": signal_name,
    }

    return {
        "adapter": data.get("adapter", path.stem),
        "n": len(psp),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "baseline_binary": baseline,
        "rescored_calib_ndet": rescored,
        "rescored_calib_only": calib_only,
    }


def main(paths: list[str]) -> None:
    rows = []
    for p in paths:
        rows.append(rescore_one(Path(p)))

    def fmt(d: dict, keys: list[str]) -> str:
        return "  ".join(f"{k}={d[k]:.4f}" for k in keys)

    print(f"\n{'Adapter':40s} {'Mode':28s} {'AUC':>7s} {'thr':>9s} {'BalAcc':>7s} {'J':>8s} {'Recall':>7s} {'FPR':>7s}")
    print("-" * 130)
    for r in rows:
        b = r["baseline_binary"]
        rc = r["rescored_calib_only"]
        rcn = r["rescored_calib_nedt" if False else "rescored_calib_ndet"]
        print(f"{r['adapter']:40s} {'baseline (binary predicted)':28s} {' ':>7s} {' ':>9s} {b['balacc']:>7.4f} {b['J']:>+8.4f} {b['recall']:>7.3f} {b['fpr']:>7.3f}")
        print(f"{r['adapter']:40s} {'rescored (calib alone)':28s} {rc['auc']:>7.4f} {rc['best_threshold']:>9.5f} {rc['balacc']:>7.4f} {rc['J']:>+8.4f} {rc['recall']:>7.3f} {rc['fpr']:>7.3f}")
        print(f"{r['adapter']:40s} {'rescored (calib + n_det)':28s} {rcn['auc']:>7.4f} {rcn['best_threshold']:>9.5f} {rcn['balacc']:>7.4f} {rcn['J']:>+8.4f} {rcn['recall']:>7.3f} {rcn['fpr']:>7.3f}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calib_rescore_misviz.py <eval_json> [...]", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1:])
