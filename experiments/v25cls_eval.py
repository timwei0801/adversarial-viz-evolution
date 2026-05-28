"""V25-B2 Step 2 — eval classifier head on Misviz test split.

Loads trained head + cached test features, runs forward pass, computes:
  - Binary BalAcc / Youden J / precision / recall / FPR
  - Per-type F1 (one-vs-rest)
  - Threshold sweep (best Youden J operating point)

Emits a JSON in the same schema as ``experiments/results/phase_d_*`` so
the fusion ablation tool can post-hoc combine head outputs with the
11-rule linter (Step 3).

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/v25cls_eval.py \\
        --head outputs/exp25cls/head_v1/head_best.pt \\
        --test-features data/v25cls_features_test.pt \\
        --out experiments/results/phase_d_v25cls/eval.json \\
        --adapter-name blue-v25cls
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead


def load_head(path: Path, device: torch.device) -> MisleaderClassifierHead:
    blob = torch.load(path, weights_only=False, map_location="cpu")
    head = MisleaderClassifierHead(
        hidden_dim=blob["hidden_dim"],
        mlp_dim=blob["mlp_dim"],
        p_dropout=blob.get("p_dropout", 0.1),
    )
    head.load_state_dict(blob["head_state_dict"])
    head.to(device)
    head.eval()
    return head


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, type=Path)
    ap.add_argument("--test-features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--adapter-name", default="blue-v25cls")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading head: {args.head}")
    device = torch.device(args.device)
    head = load_head(args.head, device)
    print(f"  hidden_dim={head.hidden_dim} mlp_dim={head.mlp_dim} "
          f"N_TYPES={head.N_TYPES}")

    print(f"\nLoading test features: {args.test_features}")
    blob = torch.load(args.test_features, weights_only=False)
    features = blob["features"].to(device)
    sample_ids = blob["sample_ids"]
    gt_types_list = blob["gt_types"]
    is_misleading = np.array(blob["is_misleading"], dtype=bool)
    print(f"  {features.shape[0]} samples (positives: {int(is_misleading.sum())})")

    print(f"\nForward pass on classifier head...")
    with torch.no_grad():
        probs = head.forward(features).cpu().numpy()  # (N, 28)
    type_names = head.type_names
    max_scores = probs.max(axis=1)
    detected_per_sample = [
        [t for t, s in zip(type_names, probs[i]) if s >= args.threshold]
        for i in range(probs.shape[0])
    ]

    # Build per-sample records matching phase_d schema
    psp = []
    for i, sid in enumerate(sample_ids):
        gts = gt_types_list[i]
        psp.append({
            "predicted": bool(max_scores[i] >= args.threshold),
            "actual": bool(is_misleading[i]),
            "misleader_type": gts[0] if gts else None,
            "severity": 0.7 if gts else 0.0,
            "detected_types": detected_per_sample[i],
            "confidence": float(max_scores[i]),
            "sample_id": sid,
            "gt_misleader_types": gts,
            "per_issue_confidence": {
                t: float(probs[i, j]) for j, t in enumerate(type_names)
                if probs[i, j] >= args.threshold
            },
            "per_type_scores": {
                t: float(probs[i, j]) for j, t in enumerate(type_names)
            },
            "explanation": (
                f"Chart shows {len(detected_per_sample[i])} potential issue(s)"
                if detected_per_sample[i]
                else "Chart shows no misleading techniques detected by head."
            ),
            "calibrated_confidence": float(max_scores[i]),
            "detection_time_ms": None,
        })

    # Compute metrics
    actuals = is_misleading.astype(np.int64)
    predicted = (max_scores >= args.threshold).astype(np.int64)
    tp = int(((predicted == 1) & (actuals == 1)).sum())
    fp = int(((predicted == 1) & (actuals == 0)).sum())
    tn = int(((predicted == 0) & (actuals == 0)).sum())
    fn = int(((predicted == 0) & (actuals == 1)).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    rec = tp / n_pos if n_pos > 0 else 0.0
    fpr = fp / n_neg if n_neg > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, len(actuals))
    balacc = (rec + 1 - fpr) / 2
    j = rec - fpr

    print(f"\n=== METRICS @ threshold={args.threshold} ===")
    print(f"  n={len(actuals)}  pos={n_pos} neg={n_neg}  pos_ratio={n_pos/len(actuals):.3f}")
    print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"  accuracy={acc:.4f}  precision={prec:.4f}  recall={rec:.4f}  FPR={fpr:.4f}")
    print(f"  F1={f1:.4f}  BalAcc={balacc:.4f}  Youden J={j:+.4f}")

    # Threshold sweep on max_scores
    fa_arr, ta_arr, thr_arr = roc_curve(actuals, max_scores)
    j_arr = ta_arr - fa_arr
    best_idx = int(j_arr.argmax())
    best_thr = float(thr_arr[best_idx])
    best_tpr = float(ta_arr[best_idx])
    best_fpr = float(fa_arr[best_idx])
    best_balacc = (best_tpr + 1 - best_fpr) / 2
    best_j = best_tpr - best_fpr
    auc_max = float(
        np.trapz(ta_arr, fa_arr) if fa_arr[0] < fa_arr[-1] else
        np.trapz(ta_arr[::-1], fa_arr[::-1])
    )
    print(f"\n=== THRESHOLD SWEEP on max_score (binary) ===")
    print(f"  AUC = {auc_max:.4f}")
    print(f"  Best J: thr={best_thr:.4f}  TPR={best_tpr:.3f}  FPR={best_fpr:.3f}  "
          f"BalAcc={best_balacc:.4f}  J={best_j:+.4f}")

    # Per-type F1 (one-vs-rest, threshold 0.5)
    # Build target matrix
    targets = np.zeros((len(actuals), len(type_names)), dtype=np.int64)
    type_to_idx = {n: i for i, n in enumerate(type_names)}
    for i, gts in enumerate(gt_types_list):
        for g in gts:
            j_t = type_to_idx.get(g)
            if j_t is not None:
                targets[i, j_t] = 1
    pred_per_type = (probs >= args.threshold).astype(np.int64)
    per_type_metrics = {}
    for j_t, t in enumerate(type_names):
        n_pos_t = int(targets[:, j_t].sum())
        if n_pos_t == 0:
            per_type_metrics[t] = {"n_pos": 0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
            continue
        f1_t = f1_score(targets[:, j_t], pred_per_type[:, j_t], zero_division=0)
        tp_t = int(((pred_per_type[:, j_t] == 1) & (targets[:, j_t] == 1)).sum())
        fp_t = int(((pred_per_type[:, j_t] == 1) & (targets[:, j_t] == 0)).sum())
        fn_t = int(((pred_per_type[:, j_t] == 0) & (targets[:, j_t] == 1)).sum())
        prec_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
        rec_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
        per_type_metrics[t] = {
            "n_pos": n_pos_t,
            "tp": tp_t, "fp": fp_t, "fn": fn_t,
            "precision": prec_t, "recall": rec_t, "f1": float(f1_t),
        }

    print(f"\n=== PER-TYPE F1 (top 10 by F1) ===")
    sorted_types = sorted(per_type_metrics.items(), key=lambda kv: -kv[1]["f1"])
    for t, m in sorted_types[:10]:
        if m["n_pos"] > 0:
            print(f"  {t:30s}  n_pos={m['n_pos']:3d}  prec={m['precision']:.3f}  "
                  f"rec={m['recall']:.3f}  f1={m['f1']:.3f}")

    # Max-score distribution
    middle_frac = float(((max_scores >= 0.2) & (max_scores < 0.7)).mean())
    low_frac = float((max_scores < 0.2).mean())
    high_frac = float((max_scores >= 0.7).mean())
    print(f"\n=== MAX-SCORE DISTRIBUTION ===")
    print(f"  low(<0.2)={low_frac:.3f}  middle[0.2,0.7)={middle_frac:.3f}  "
          f"high(>=0.7)={high_frac:.3f}")
    print(f"  mean={max_scores.mean():.4f}  std={max_scores.std():.4f}")
    print(f"  bimodal? {middle_frac < 0.10}")

    # Write output
    out = {
        "adapter": args.adapter_name,
        "dataset": "misviz",
        "head_path": str(args.head),
        "test_features_path": str(args.test_features),
        "threshold_used": args.threshold,
        "n_samples_total": len(actuals),
        "n_samples_with_image": len(actuals),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "balanced_accuracy": balacc,
        "youden_j": j,
        "auc_max_score": auc_max,
        "confusion_matrix": {
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
        },
        "threshold_sweep_best": {
            "threshold": best_thr,
            "balacc": best_balacc,
            "youden_j": best_j,
            "tpr": best_tpr,
            "fpr": best_fpr,
        },
        "per_type": per_type_metrics,
        "max_score_distribution": {
            "low_frac": low_frac,
            "middle_frac": middle_frac,
            "high_frac": high_frac,
            "mean": float(max_scores.mean()),
            "std": float(max_scores.std()),
            "is_bimodal": middle_frac < 0.10,
        },
        "per_sample_predictions": psp,
    }
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote: {args.out}")
    print(f"\n=== GATE ===")
    if balacc >= 0.60:
        print(f"BalAcc {balacc:.4f} >= 0.60 → PASS, continue to Step 3 (linter fusion)")
    elif balacc >= 0.57:
        print(f"BalAcc {balacc:.4f} in [0.57, 0.60) → PARTIAL, discuss before continuing")
    else:
        print(f"BalAcc {balacc:.4f} < 0.57 → FAIL, stop and discuss")
    return 0


if __name__ == "__main__":
    sys.exit(main())
