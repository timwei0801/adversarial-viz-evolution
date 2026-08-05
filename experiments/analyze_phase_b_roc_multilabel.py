"""Phase B analysis: ROC threshold-sweep (Gap 1) + per-type multi-label (Gap 3).

Reads per-sample JSON files produced by `run_v18_external_eval.py` (post v22c
refactor) from `experiments/results/phase_b/` and emits two analysis tables:

1. ROC + max-Youden-J per adapter (cross-dataset: ChartQA all-positive + HTP
   all-negative). For each adapter, sweep threshold in [0.05, 0.95] step 0.05;
   for each threshold compute recall on ChartQA, FPR on HTP, then
   Youden J = recall - FPR. Report the threshold that maximizes J and the
   max J value.

2. Per-type multi-label scoring: for each misleader-type t in the 21-type
   taxonomy, compute precision/recall/F1 of Blue's per-issue prediction
   against ground-truth multi-label. Reports per-type macro-F1 across the
   ChartQA set.

Output:
    experiments/results/phase_b/analysis/roc_summary.json
    experiments/results/phase_b/analysis/multilabel_summary.json
    Plain-text summary printed to stdout.

Run:
    python experiments/analyze_phase_b_roc_multilabel.py \
        --results-dir experiments/results/phase_b \
        --out-dir   experiments/results/phase_b/analysis
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ------------------------------------------------------------------- ROC


@dataclass
class AdapterPerSample:
    adapter: str
    chartqa: List[Dict[str, Any]]  # gt is_misleading=True for all
    htp: List[Dict[str, Any]]      # gt is_misleading=False for all


def load_phase_b(results_dir: Path) -> Dict[str, AdapterPerSample]:
    """Group per-sample JSON files by adapter."""
    samples: Dict[str, AdapterPerSample] = {}
    for path in sorted(results_dir.glob("exp18_external_eval_*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception as e:
            print(f"WARN: failed to parse {path}: {e}")
            continue
        adapter = d.get("adapter")
        dataset = d.get("dataset", "").lower()
        per_sample = d.get("per_sample_predictions") or []
        if not adapter or not per_sample:
            continue
        if adapter not in samples:
            samples[adapter] = AdapterPerSample(adapter=adapter, chartqa=[], htp=[])
        if "chartqa" in dataset.replace(" ", "").lower() or "misleadingchartqa" in dataset.lower():
            samples[adapter].chartqa = per_sample
        elif "htp" in dataset.lower():
            samples[adapter].htp = per_sample
    return samples


def sweep_roc(
    chartqa: List[Dict[str, Any]],
    htp: List[Dict[str, Any]],
    thresholds: List[float],
) -> Dict[str, Any]:
    """Sweep threshold over Blue confidence; compute recall, FPR, J per t."""
    rows: List[Dict[str, Any]] = []
    cq_confs = [s.get("confidence") for s in chartqa if s.get("confidence") is not None]
    htp_confs = [s.get("confidence") for s in htp if s.get("confidence") is not None]
    n_pos = len(cq_confs)
    n_neg = len(htp_confs)
    for t in thresholds:
        tp = sum(1 for c in cq_confs if c >= t)
        fp = sum(1 for c in htp_confs if c >= t)
        recall = tp / n_pos if n_pos else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        j = recall - fpr
        rows.append({"threshold": t, "recall": recall, "fpr": fpr, "youden_j": j})
    best = max(rows, key=lambda r: r["youden_j"]) if rows else None
    return {
        "n_chartqa": n_pos,
        "n_htp": n_neg,
        "default_threshold_0_5": next(
            (r for r in rows if abs(r["threshold"] - 0.5) < 1e-9), None
        ),
        "best": best,
        "all": rows,
    }


# ----------------------------------------------------------- multi-label


def per_type_metrics(chartqa: List[Dict[str, Any]]) -> Dict[str, Any]:
    """For each gt type, compute Blue's per-type precision/recall/F1.

    Uses `detected_types` (binary presence) for precision/recall and
    `per_issue_confidence` (continuous) for AUROC-style summary.
    """
    type_pred: Dict[str, int] = defaultdict(int)        # times Blue flagged t
    type_gt: Dict[str, int] = defaultdict(int)          # times t in gt
    type_tp: Dict[str, int] = defaultdict(int)          # times Blue flagged t when t in gt

    for s in chartqa:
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
    macro_f1 = (
        sum(r["f1"] for r in rows if r["gt_count"] > 0) /
        max(1, sum(1 for r in rows if r["gt_count"] > 0))
    )
    return {"per_type": rows, "macro_f1_over_present_types": round(macro_f1, 4)}


# --------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results/phase_b"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results/phase_b/analysis"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_phase_b(args.results_dir)
    if not samples:
        print(f"No per-sample JSON files found in {args.results_dir}")
        return 1

    thresholds = [round(t / 20.0, 2) for t in range(1, 20)]  # 0.05 ... 0.95

    roc_summary: Dict[str, Any] = {}
    multilabel_summary: Dict[str, Any] = {}
    table: List[str] = []
    table.append(
        f"{'adapter':<22} {'n_cq':>5} {'n_htp':>6} "
        f"{'def_thr':>7} {'def_recall':>10} {'def_fpr':>8} {'def_J':>7} "
        f"{'best_thr':>9} {'best_recall':>12} {'best_fpr':>9} {'best_J':>8} "
        f"{'macro_F1':>9}"
    )

    for adapter in sorted(samples.keys()):
        ap = samples[adapter]
        if not ap.chartqa or not ap.htp:
            print(f"SKIP {adapter}: missing chartqa or htp")
            continue
        roc = sweep_roc(ap.chartqa, ap.htp, thresholds)
        ml = per_type_metrics(ap.chartqa)
        roc_summary[adapter] = roc
        multilabel_summary[adapter] = ml
        d = roc["default_threshold_0_5"] or {}
        b = roc["best"] or {}
        table.append(
            f"{adapter:<22} {roc['n_chartqa']:>5} {roc['n_htp']:>6} "
            f"{d.get('threshold', 0):>7.2f} {d.get('recall', 0):>10.4f} "
            f"{d.get('fpr', 0):>8.4f} {d.get('youden_j', 0):>7.4f} "
            f"{b.get('threshold', 0):>9.2f} {b.get('recall', 0):>12.4f} "
            f"{b.get('fpr', 0):>9.4f} {b.get('youden_j', 0):>8.4f} "
            f"{ml['macro_f1_over_present_types']:>9.4f}"
        )

    (args.out_dir / "roc_summary.json").write_text(json.dumps(roc_summary, indent=2))
    (args.out_dir / "multilabel_summary.json").write_text(json.dumps(multilabel_summary, indent=2))

    print("\n=== Phase B Analysis ===")
    print(f"Adapters: {len(roc_summary)}")
    print(f"\n{chr(10).join(table)}\n")
    print(f"Wrote {args.out_dir}/roc_summary.json")
    print(f"Wrote {args.out_dir}/multilabel_summary.json")
    print("\nKEY QUESTION 1 (Gap 1): does any adapter have best_J > 0?")
    has_positive_j = any(
        (s.get("best") or {}).get("youden_j", -1) > 0 for s in roc_summary.values()
    )
    print(f"  -> {'YES — structural ceiling claim CONTESTED' if has_positive_j else 'NO — structural ceiling stands'}")
    print("\nKEY QUESTION 2 (Gap 3): per-type macro F1 vs binary F1?")
    print("  Compare macro_F1 column above with binary F1 in original per-adapter JSON.")
    print("  If macro_F1 substantially > binary F1, types-level signal exists despite binary collapse.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
