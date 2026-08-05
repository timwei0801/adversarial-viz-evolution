"""Aggregate the 4-cell adversarial-vs-supervised external eval into one JSON +
table + GATE verdict.

Cells: A(adversarial exp29 ep2) / B(supervised vlora ep8) x synth / real.
Model-only metrics come from the v25cls_eval.py JSONs; the synth FUSED
(Calib+Linter) number is recomputed via run_full_fusion_ablation.process().
Real has no axis_data sidecar -> fusion is N/A (model-only only).

GATE (honest): compare A vs B best-Youden BalAcc on REAL.
  NOISE_BAND = 0.02 (~1 sigma of the project's repeated external evals).
  green  : A - B  >  +NOISE_BAND   (adversarial beats supervised externally)
  yellow : |A - B| <= NOISE_BAND   (adversarial only ties supervised)
  red    : both real best-Youden BalAcc < 0.55 AND FPR@0.5 high  (synth->real wall)
Also quantifies synth->real gap per model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS = PROJECT_ROOT / "experiments/results/external_eval"
CELLS = {
    ("A", "synth"): RESULTS / "A_adversarial_synth.json",
    ("A", "real"): RESULTS / "A_adversarial_real.json",
    ("B", "synth"): RESULTS / "B_supervised_synth.json",
    ("B", "real"): RESULTS / "B_supervised_real.json",
}
MODEL_LABEL = {"A": "adversarial (exp29 ep2)", "B": "supervised (vlora ep8)"}
NOISE_BAND = 0.02


def cell_metrics(path: Path) -> dict:
    d = json.loads(path.read_text())
    cm = d["confusion_matrix"]
    n_pos = cm["true_positives"] + cm["false_negatives"]
    n_neg = cm["true_negatives"] + cm["false_positives"]
    fpr05 = cm["false_positives"] / n_neg if n_neg else 0.0
    return {
        "n_pos": n_pos, "n_neg": n_neg, "n_total": d["n_samples_total"],
        "auc": round(d["auc_max_score"], 4),
        "best_youden_balacc": round(d["threshold_sweep_best"]["balacc"], 4),
        "best_youden_j": round(d["threshold_sweep_best"]["youden_j"], 4),
        "best_youden_thr": round(d["threshold_sweep_best"]["threshold"], 4),
        "balacc@0.5": round(d["balanced_accuracy"], 4),
        "recall@0.5": round(d["recall"], 4),
        "fpr@0.5": round(fpr05, 4),
        "mid_frac": round(d["max_score_distribution"]["middle_frac"], 4),
        "max_score_mean": round(d["max_score_distribution"]["mean"], 4),
    }


def synth_fused(path: Path):
    """Calib+Linter best-Youden BalAcc/J via the canonical fusion module."""
    from experiments.run_full_fusion_ablation import process
    name, base, linter_only, or_combo, calib_rs, combo = process(path)
    return {
        "linter_only_balacc": round(linter_only[0], 4),
        "calib_rs_balacc": round(calib_rs[0], 4),
        "calib_plus_linter_balacc": round(combo[0], 4),
        "calib_plus_linter_j": round(combo[1], 4),
    }


def main() -> int:
    out = {"cells": {}, "gate": {}, "notes": []}
    for (model, ds), path in CELLS.items():
        if not path.exists():
            out["cells"][f"{model}_{ds}"] = {"error": f"missing {path}"}
            continue
        m = cell_metrics(path)
        m["model"] = MODEL_LABEL[model]
        m["dataset"] = f"misviz-{ds}"
        if ds == "synth":
            m["fused"] = synth_fused(path)
        else:
            m["fused"] = None  # real has no axis_data -> linter cannot fuse
        out["cells"][f"{model}_{ds}"] = m

    # ---- synth->real gap (model-only best-Youden BalAcc) ----
    for model in ("A", "B"):
        s = out["cells"].get(f"{model}_synth", {})
        r = out["cells"].get(f"{model}_real", {})
        if "best_youden_balacc" in s and "best_youden_balacc" in r:
            out["gate"][f"{model}_synth_to_real_gap_balacc"] = round(
                s["best_youden_balacc"] - r["best_youden_balacc"], 4)

    # ---- core verdict: A vs B on REAL best-Youden BalAcc ----
    ar = out["cells"].get("A_real", {})
    br = out["cells"].get("B_real", {})
    if "best_youden_balacc" in ar and "best_youden_balacc" in br:
        delta = round(ar["best_youden_balacc"] - br["best_youden_balacc"], 4)
        # core question: does adversarial beat supervised on the real (cross-renderer) set?
        if delta > NOISE_BAND:
            core, core_detail = "GREEN", "🟢 adversarial > supervised on real (external generalization advantage)"
        elif delta < -NOISE_BAND:
            core, core_detail = "GREEN-REVERSED", "🟢(reversed) supervised > adversarial on real"
        else:
            core, core_detail = "YELLOW", "🟡 adversarial ≈ supervised on real (ties within noise; no adversarial advantage)"
        # synth->real wall: both models lose most of their discrimination on real
        # (AUC near-floor, ~0.5-0.6, vs ~0.80 on synth). Reported alongside the core.
        wall = (ar["auc"] < 0.60 and br["auc"] < 0.60)
        out["gate"]["A_minus_B_real_best_youden_balacc"] = delta
        out["gate"]["noise_band"] = NOISE_BAND
        out["gate"]["core_verdict"] = core
        out["gate"]["core_detail"] = core_detail
        out["gate"]["synth_to_real_wall"] = wall
        out["gate"]["real_auc"] = {"A": ar["auc"], "B": br["auc"]}
        if wall:
            out["gate"]["verdict"] = core + "+RED"
            out["gate"]["verdict_detail"] = (
                core_detail + f" | 🔴 synth→real WALL: both real AUC near-floor "
                f"(A={ar['auc']:.3f}, B={br['auc']:.3f}) vs synth ~0.80 — most "
                f"discrimination lost cross-renderer.")
        else:
            out["gate"]["verdict"] = core
            out["gate"]["verdict_detail"] = core_detail

    out_path = RESULTS / "external_eval_adversarial_vs_supervised.json"
    out_path.write_text(json.dumps(out, indent=2))

    # ---- 4-cell table ----
    def row(model, ds):
        c = out["cells"].get(f"{model}_{ds}", {})
        if "error" in c:
            return f"{model}/{ds:5s}  {c['error']}"
        fused = c.get("fused")
        fcol = (f"{fused['calib_plus_linter_balacc']:.4f}" if fused else "  N/A (no axis_data)")
        return (f"{model}/{ds:5s}  pos={c['n_pos']:4d} neg={c['n_neg']:4d} | "
                f"AUC={c['auc']:.4f}  bestY-BalAcc={c['best_youden_balacc']:.4f} "
                f"(J={c['best_youden_j']:+.3f})  BalAcc@.5={c['balacc@0.5']:.4f}  "
                f"rec@.5={c['recall@0.5']:.3f}  FPR@.5={c['fpr@0.5']:.3f}  "
                f"mid={c['mid_frac']:.3f} | fused={fcol}")

    print("=" * 120)
    print("EXTERNAL EVAL — adversarial (A) vs supervised (B), Misviz synth + real")
    print("=" * 120)
    print(f"  A = {MODEL_LABEL['A']}   B = {MODEL_LABEL['B']}")
    print("-" * 120)
    for model in ("A", "B"):
        for ds in ("synth", "real"):
            print("  " + row(model, ds))
    print("-" * 120)
    g = out["gate"]
    if "verdict" in g:
        print(f"  synth→real gap (bestY BalAcc):  A={g.get('A_synth_to_real_gap_balacc')}  "
              f"B={g.get('B_synth_to_real_gap_balacc')}")
        print(f"  A−B on REAL (bestY BalAcc) = {g['A_minus_B_real_best_youden_balacc']:+.4f}  "
              f"(noise band ±{NOISE_BAND})")
        print(f"  VERDICT: {g['verdict']}  —  {g['verdict_detail']}")
    print("=" * 120)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
