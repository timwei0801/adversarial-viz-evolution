"""W1 — Misviz-synth ROC threshold-sweep + per-type analysis.

Differs from analyze_phase_b_roc_multilabel.py because Misviz-synth has
mixed positive/negative samples IN A SINGLE file (unlike ChartQA all-positive
+ HTP all-negative which lived in two files). Reads each adapter's Misviz
JSON, splits by `actual` field, and computes:
- Threshold sweep with Youden J = recall_on_positives - FPR_on_negatives
- Per-type macro F1 (positives only, multi-label set overlap)

Output:
    experiments/results/phase_d/analysis/misviz_roc_summary.json
    experiments/results/phase_d/analysis/misviz_multilabel_summary.json
    Plain-text comparison table to stdout
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List


def sweep_roc_mixed(
    per_sample: List[Dict[str, Any]],
    thresholds: List[float],
) -> Dict[str, Any]:
    """Threshold sweep on a single mixed positive/negative sample list.

    Each record has `actual` (bool, true=misleading) and `confidence`
    (float, model's P(misleading)).
    """
    positives = [s for s in per_sample if s.get("actual") and s.get("confidence") is not None]
    negatives = [s for s in per_sample if not s.get("actual") and s.get("confidence") is not None]
    pos_confs = [s["confidence"] for s in positives]
    neg_confs = [s["confidence"] for s in negatives]
    n_pos = len(pos_confs)
    n_neg = len(neg_confs)

    rows: List[Dict[str, Any]] = []
    for t in thresholds:
        tp = sum(1 for c in pos_confs if c >= t)
        fp = sum(1 for c in neg_confs if c >= t)
        recall = tp / n_pos if n_pos else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        balanced_acc = 0.5 * (recall + (1.0 - fpr))
        j = recall - fpr
        rows.append({
            "threshold": t,
            "recall": recall,
            "fpr": fpr,
            "balanced_acc": balanced_acc,
            "youden_j": j,
        })
    best = max(rows, key=lambda r: r["youden_j"]) if rows else None
    default = next((r for r in rows if abs(r["threshold"] - 0.5) < 1e-9), None)
    return {
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "default_threshold_0_5": default,
        "best": best,
        "all_thresholds": rows,
    }


def per_type_metrics_mixed(per_sample: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-type F1 over positive samples (multi-label set overlap)."""
    type_pred: Dict[str, int] = defaultdict(int)
    type_gt: Dict[str, int] = defaultdict(int)
    type_tp: Dict[str, int] = defaultdict(int)

    for s in per_sample:
        if not s.get("actual"):
            continue  # per-type only meaningful on positives
        gt = set(s.get("gt_misleader_types") or [])
        pred = set(s.get("detected_types") or [])
        for t in gt:
            type_gt[t] += 1
            if t in pred:
                type_tp[t] += 1
        for t in pred:
            type_pred[t] += 1

    rows: List[Dict[str, Any]] = []
    for t in sorted(set(type_gt.keys()) | set(type_pred.keys())):
        tp = type_tp[t]
        p_total = type_pred[t]
        g_total = type_gt[t]
        precision = tp / p_total if p_total else 0.0
        recall = tp / g_total if g_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "type": t,
            "gt_count": g_total,
            "pred_count": p_total,
            "tp": tp,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        })
    macro_f1_over_present = (
        sum(r["f1"] for r in rows if r["gt_count"] > 0)
        / max(1, sum(1 for r in rows if r["gt_count"] > 0))
    )
    return {
        "per_type": rows,
        "macro_f1_over_present_types": round(macro_f1_over_present, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("experiments/results/phase_d"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/results/phase_d/analysis"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    thresholds = [round(t / 20.0, 2) for t in range(1, 20)]  # 0.05 ... 0.95

    roc_summary: Dict[str, Any] = {}
    multilabel_summary: Dict[str, Any] = {}
    table: List[str] = []
    table.append(
        f"{'adapter':<26} {'n_pos':>6} {'n_neg':>6} "
        f"{'def_recall':>10} {'def_fpr':>8} {'def_BalAcc':>11} {'def_J':>8} "
        f"{'best_thr':>9} {'best_BalAcc':>12} {'best_J':>8} "
        f"{'macro_F1':>9}"
    )

    for path in sorted(args.results_dir.glob("exp18_external_eval_misviz_*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception as e:
            print(f"WARN: cannot parse {path}: {e}")
            continue
        adapter = d.get("adapter") or path.stem
        per_sample = d.get("per_sample_predictions") or []
        if not per_sample:
            print(f"SKIP {adapter}: no per_sample_predictions")
            continue

        roc = sweep_roc_mixed(per_sample, thresholds)
        ml = per_type_metrics_mixed(per_sample)
        roc_summary[adapter] = roc
        multilabel_summary[adapter] = ml

        dft = roc["default_threshold_0_5"] or {}
        bst = roc["best"] or {}
        table.append(
            f"{adapter:<26} {roc['n_positives']:>6} {roc['n_negatives']:>6} "
            f"{dft.get('recall', 0):>10.4f} {dft.get('fpr', 0):>8.4f} "
            f"{dft.get('balanced_acc', 0):>11.4f} {dft.get('youden_j', 0):>8.4f} "
            f"{bst.get('threshold', 0):>9.2f} {bst.get('balanced_acc', 0):>12.4f} "
            f"{bst.get('youden_j', 0):>8.4f} "
            f"{ml['macro_f1_over_present_types']:>9.4f}"
        )

    (args.out_dir / "misviz_roc_summary.json").write_text(json.dumps(roc_summary, indent=2))
    (args.out_dir / "misviz_multilabel_summary.json").write_text(json.dumps(multilabel_summary, indent=2))

    print("\n=== W1 Misviz-synth Analysis ===")
    print(f"Adapters: {len(roc_summary)}")
    print(f"\n{chr(10).join(table)}\n")
    print(f"Wrote {args.out_dir}/misviz_roc_summary.json")
    print(f"Wrote {args.out_dir}/misviz_multilabel_summary.json")

    if roc_summary:
        best_balacc = max(
            (s.get("best") or {}).get("balanced_acc", 0)
            for s in roc_summary.values()
        )
        print(f"\nBest BalAcc across adapters (any threshold): {best_balacc:.4f}")
        print()
        print("Branch decision (per W1.6 rule):")
        if best_balacc >= 0.65:
            print("  >>> Misviz BalAcc >= 0.65 — SKIP W2/W3, go to thesis writing")
        elif best_balacc >= 0.55:
            print("  >>> 0.55 <= Misviz BalAcc < 0.65 — Do W2 (render gate)")
        else:
            print("  >>> Misviz BalAcc < 0.55 — Do W2 + W3 (gate + judge2)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
