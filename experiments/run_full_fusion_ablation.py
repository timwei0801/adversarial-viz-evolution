"""Run Blue+calib+linter fused score on all historical Misviz full evals.

Outputs a single comparison table showing the BalAcc lift from
(baseline_binary) → (calib_rescore) → (linter_only) → (blue_or_linter)
→ (calib + linter at optimal threshold).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.misviz_axis_linter_prototype import load_axis_data, load_code_text, lint_one, linter_score
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

MANIFEST_PATH = Path("data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json")

ENUM_TO_RAWS: dict = {}
for raw, mt in EXTERNAL_MISLEADER_MAP.items():
    ENUM_TO_RAWS.setdefault(mt.value, set()).add(raw)

MANIFEST = json.load(open(MANIFEST_PATH))
BY_SID: dict = {}
for r in MANIFEST:
    sid = f"misviz_synth_{r['table_id']}_v{r.get('variant', 0)}"
    BY_SID.setdefault(sid, []).append(r)


def match(p):
    cands = BY_SID.get(p["sample_id"], [])
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    gt = p.get("gt_misleader_types") or []
    if not gt:
        return next((r for r in cands if not r.get("misleader")), None)
    wanted = set()
    for mt in gt:
        wanted |= ENUM_TO_RAWS.get(mt, set())
    return next((r for r in cands if any(rr in wanted for rr in (r.get("misleader") or []))), None)


def _norm(arr):
    rng = arr.max() - arr.min()
    return (arr - arr.min()) / rng if rng > 1e-12 else np.zeros_like(arr, dtype=float)


def metrics_bin(pred, actuals):
    tp = int(((pred == 1) & (actuals == 1)).sum())
    fp = int(((pred == 1) & (actuals == 0)).sum())
    tn = int(((pred == 0) & (actuals == 0)).sum())
    fn = int(((pred == 0) & (actuals == 1)).sum())
    rec = tp / (tp + fn) if (tp + fn) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0
    return (rec + 1 - fpr) / 2, rec - fpr, rec, fpr


def best_score_balacc(score, actuals) -> Tuple[float, float, float, float]:
    if len(np.unique(score)) < 2:
        return 0.5, 0.0, 0.0, 0.0
    fa, ta, tha = roc_curve(actuals, score)
    j = ta - fa
    bi = j.argmax()
    return float((ta[bi] + 1 - fa[bi]) / 2), float(j[bi]), float(ta[bi]), float(fa[bi])


def process(path: Path):
    data = json.loads(path.read_text())
    psp = data["per_sample_predictions"]
    actuals, binary, lf, lscore, calib, n_det = [], [], [], [], [], []
    for p in psp:
        actuals.append(1 if p["actual"] else 0)
        binary.append(1 if p["predicted"] else 0)
        calib.append(p.get("calibrated_confidence", 0.0))
        n_det.append(len(p.get("detected_types") or []))
        rec = match(p)
        if rec is None:
            lf.append(0); lscore.append(0); continue
        ad = load_axis_data(rec)
        code = load_code_text(rec)
        if ad is None and code is None:
            lf.append(0); lscore.append(0); continue
        if ad is None:
            ad = {"axis": [], "label": [], "relative_position": []}
        cts = rec.get("chart_type", [])
        ct = cts[0] if cts else None
        flags = lint_one(ad, ct, code)
        sc = linter_score(flags)
        lf.append(1 if sc > 0 else 0); lscore.append(sc)
    actuals = np.array(actuals); binary = np.array(binary)
    lf = np.array(lf); calib = np.array(calib); n_det = np.array(n_det)

    name = data.get("adapter", path.stem)
    base = metrics_bin(binary, actuals)
    linter_only = metrics_bin(lf, actuals)
    or_combo = metrics_bin(np.maximum(binary, lf), actuals)
    # calib rescore (works only if calib has variance)
    if np.std(calib) > 1e-9:
        calib_score = _norm(calib) + _norm(n_det)
        calib_rs = best_score_balacc(calib_score, actuals)
        combo_score = _norm(calib) + _norm(n_det) + lf
        combo = best_score_balacc(combo_score, actuals)
    else:
        # fallback: confidence + n_det
        conf = np.array([p.get("confidence", 0.0) for p in psp])
        calib_score = _norm(conf) + _norm(n_det)
        calib_rs = best_score_balacc(calib_score, actuals)
        combo_score = _norm(conf) + _norm(n_det) + lf
        combo = best_score_balacc(combo_score, actuals)
    return name, base, linter_only, or_combo, calib_rs, combo


def main(paths: List[str]) -> None:
    rows = [process(Path(p)) for p in paths]
    print(f"\n{'Adapter':25s}  {'Base':>14s}  {'Linter':>14s}  {'B∪L':>14s}  {'Calib-RS':>14s}  {'Calib+Linter':>14s}")
    print("-" * 110)
    for name, base, lo, ol, cr, combo in rows:
        print(
            f"{name:25s}  {base[0]:.4f}/{base[1]:+.3f}  {lo[0]:.4f}/{lo[1]:+.3f}  "
            f"{ol[0]:.4f}/{ol[1]:+.3f}  {cr[0]:.4f}/{cr[1]:+.3f}  {combo[0]:.4f}/{combo[1]:+.3f}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_full_fusion_ablation.py <eval_json> [...]", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1:])
