"""Detection-modality ablation for the classifier-head Blue critic.

Thesis hypothesis (c): more information access → better misviz detection,
i.e. COMPREHENSIVE >= CONFIG_AWARE >= VISUAL_ONLY.

We hold ONE Blue critic fixed (the exp25cls classifier head over the frozen
Qwen2.5-VL-7B vision features) and vary only the *information source* fused
on top of it, mirroring ``src/agents/blue_agent/agent.py::DetectionMode``:

  VISUAL_ONLY   black-box  head signal only            (image features)
  CONFIG_AWARE  gray-box   head + axis-config linter    (+ rendered axis ticks)
  COMPREHENSIVE white-box  head + axis-config + code    (+ matplotlib source)

The split is realised through the existing 11-rule Misviz linter
(``experiments/misviz_axis_linter_prototype.py``): its 4 config rules read
only the ``axis_data`` sidecar (tick labels + positions), while its 7
white-box rules read the matplotlib ``code`` snippet. Passing ``code=None``
to ``lint_one`` therefore disables exactly the white-box rules -> CONFIG_AWARE;
passing the code -> COMPREHENSIVE.

Each modality yields one continuous binary score
    head:  norm(max_score) + norm(n_det)          [the established Blue-head signal]
    +linter_flag                                  [0/1, config-only or full]
on which we take the best-Youden operating point. Per-type F1 OR-boosts the
head's per-type probability with the linter flags mapped to that type.

Evaluation is fully DETERMINISTIC (frozen head + fixed feature cache,
head.eval(), deterministic linter + ROC) -> there is no training/sampling
randomness, so multi-seed averaging is not applicable; this is a single
deterministic pass. (Stated in the report.)

Usage:
    python experiments/run_modality_ablation.py \
        --head outputs/exp25cls/head_v1/head_best.pt \
        --test-features data/v25cls_features_test.pt \
        --out experiments/results/modality_ablation_latest.json \
        [--limit N]          # smoke: first N samples only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead
from experiments.misviz_axis_linter_prototype import (
    load_axis_data,
    load_code_text,
    lint_one,
    MANIFEST_PATH,
)
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

# --- linter rule -> MisleaderType.value mapping ----------------------------
# Config rules read only axis_data (gray-box). Code rules read the matplotlib
# source (white-box) and are ADDED in COMPREHENSIVE. Mapping is grounded in
# EXTERNAL_MISLEADER_MAP (raw Misviz label -> our enum).
RULE_TO_TYPES_CONFIG: Dict[str, List[str]] = {
    "dual_axis": ["dual_axis_manipulation"],
    "truncated_axis": ["truncated_axis"],
    "inverted_axis": ["inverted_axis"],
    "non_linear_or_inconsistent": ["non_linear_scale", "inconsistent_intervals"],
}
RULE_TO_TYPES_CODE: Dict[str, List[str]] = {
    "three_d": ["3d_distortion"],                         # projection='3d'
    "axis_inversion_method": ["inverted_axis"],           # invert_y/xaxis()
    "pie_slice_removal": ["chart_type_mismatch"],         # inappropriate use of pie
    "line_chart_value_sort": ["aggregation_deception"],   # inappropriate item order
    "choropleth_discretization": ["binning_manipulation"],  # discretize continuous var
    # positional_ylim, inverted_colormap: ambiguous GT correspondence -> they
    # still contribute to the BINARY flag (full_flag) but are omitted from the
    # per-type OR-boost to avoid injecting mislabelled per-type positives.
}
CONFIG_RULES = set(RULE_TO_TYPES_CONFIG)            # fire on axis_data only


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


# --- manifest matching (replicated from run_full_fusion_ablation.py) --------
def build_manifest_index() -> Tuple[dict, dict]:
    enum_to_raws: Dict[str, set] = {}
    for raw, mt in EXTERNAL_MISLEADER_MAP.items():
        enum_to_raws.setdefault(mt.value, set()).add(raw)
    by_sid: Dict[str, list] = {}
    for r in json.loads(MANIFEST_PATH.read_text()):
        sid = f"misviz_synth_{r['table_id']}_v{r.get('variant', 0)}"
        by_sid.setdefault(sid, []).append(r)
    return by_sid, enum_to_raws


def match(sample_id: str, gt_types: List[str], by_sid: dict, enum_to_raws: dict):
    cands = by_sid.get(sample_id, [])
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    if not gt_types:
        return next((r for r in cands if not r.get("misleader")), None)
    wanted: set = set()
    for mt in gt_types:
        wanted |= enum_to_raws.get(mt, set())
    return next(
        (r for r in cands if any(rr in wanted for rr in (r.get("misleader") or []))),
        None,
    )


def _norm(arr: np.ndarray) -> np.ndarray:
    rng = arr.max() - arr.min()
    return (arr - arr.min()) / rng if rng > 1e-12 else np.zeros_like(arr, dtype=float)


def best_youden(score: np.ndarray, actuals: np.ndarray) -> Dict[str, float]:
    """Best-Youden operating point of a continuous score. Returns BalAcc/J/AUC."""
    if len(np.unique(score)) < 2:
        return {"balacc": 0.5, "youden_j": 0.0, "tpr": 0.0, "fpr": 0.0,
                "threshold": float("nan"), "auc": 0.5}
    fa, ta, thr = roc_curve(actuals, score)
    j = ta - fa
    bi = int(j.argmax())
    auc = float(roc_auc_score(actuals, score))
    return {
        "balacc": float((ta[bi] + 1 - fa[bi]) / 2),
        "youden_j": float(j[bi]),
        "tpr": float(ta[bi]),
        "fpr": float(fa[bi]),
        "threshold": float(thr[bi]),
        "auc": auc,
    }


def per_type_f1(score_mat: np.ndarray, target_mat: np.ndarray,
                type_names: List[str]) -> Dict[str, dict]:
    """Per-type F1 at each type's own best-Youden threshold."""
    out: Dict[str, dict] = {}
    for t_idx, t in enumerate(type_names):
        tgt = target_mat[:, t_idx]
        n_pos = int(tgt.sum())
        if n_pos == 0:
            out[t] = {"n_pos": 0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
            continue
        sc = score_mat[:, t_idx]
        if len(np.unique(sc)) < 2:
            out[t] = {"n_pos": n_pos, "f1": 0.0, "precision": 0.0,
                      "recall": 0.0, "threshold": float("nan")}
            continue
        fa, ta, thr = roc_curve(tgt, sc)
        bi = int((ta - fa).argmax())
        th = thr[bi]
        pred = (sc >= th).astype(np.int64)
        tp = int(((pred == 1) & (tgt == 1)).sum())
        fp = int(((pred == 1) & (tgt == 0)).sum())
        fn = int(((pred == 0) & (tgt == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        out[t] = {
            "n_pos": n_pos, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec,
            "f1": float(f1_score(tgt, pred, zero_division=0)),
            "threshold": float(th),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, type=Path)
    ap.add_argument("--test-features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="sub-threshold for n_det / per-type target build")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N samples")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    head = load_head(args.head, device)
    type_names = head.type_names
    type_to_idx = {n: i for i, n in enumerate(type_names)}
    print(f"head: hidden={head.hidden_dim} mlp={head.mlp_dim} N_TYPES={head.N_TYPES}")

    blob = torch.load(args.test_features, weights_only=False)
    features = blob["features"]
    sample_ids = blob["sample_ids"]
    gt_types_list = blob["gt_types"]
    is_misleading = np.array(blob["is_misleading"], dtype=bool)
    if args.limit:
        features = features[: args.limit]
        sample_ids = sample_ids[: args.limit]
        gt_types_list = gt_types_list[: args.limit]
        is_misleading = is_misleading[: args.limit]
    n = len(sample_ids)
    print(f"samples: {n}  positives: {int(is_misleading.sum())}")

    with torch.no_grad():
        probs = head.forward(features.to(device)).cpu().numpy()  # (n, 28)
    max_score = probs.max(axis=1)
    n_det = (probs >= args.threshold).sum(axis=1).astype(float)

    # --- run linter per sample, config-only and full ----------------------
    by_sid, enum_to_raws = build_manifest_index()
    nT = len(type_names)
    cfg_flag = np.zeros(n, dtype=int)            # any config rule fired
    full_flag = np.zeros(n, dtype=int)           # any rule fired (config+code)
    cfg_type = np.zeros((n, nT), dtype=int)      # per-type config-linter flag
    full_type = np.zeros((n, nT), dtype=int)     # per-type full-linter flag
    matched = 0
    for i in range(n):
        rec = match(sample_ids[i], gt_types_list[i], by_sid, enum_to_raws)
        if rec is None:
            continue
        ad = load_axis_data(rec)
        code = load_code_text(rec)
        if ad is None and code is None:
            continue
        matched += 1
        if ad is None:
            ad = {"axis": [], "label": [], "relative_position": []}
        cts = rec.get("chart_type", [])
        ct = cts[0] if cts else None
        flags_full = lint_one(ad, ct, code)              # all 11 rules
        flags_cfg = {k: (v if k in CONFIG_RULES else False)
                     for k, v in flags_full.items()}     # gray-box subset
        if any(flags_cfg.values()):
            cfg_flag[i] = 1
        if any(flags_full.values()):
            full_flag[i] = 1
        for rule, types in RULE_TO_TYPES_CONFIG.items():
            if flags_cfg.get(rule):
                for ty in types:
                    if ty in type_to_idx:
                        cfg_type[i, type_to_idx[ty]] = 1
                        full_type[i, type_to_idx[ty]] = 1
        for rule, types in RULE_TO_TYPES_CODE.items():
            if flags_full.get(rule):
                for ty in types:
                    if ty in type_to_idx:
                        full_type[i, type_to_idx[ty]] = 1
    print(f"linter matched manifest for {matched}/{n} samples "
          f"({matched/n:.1%}); config-fired={int(cfg_flag.sum())} "
          f"full-fired={int(full_flag.sum())}")

    # --- targets ----------------------------------------------------------
    actuals = is_misleading.astype(np.int64)
    targets = np.zeros((n, nT), dtype=np.int64)
    for i, gts in enumerate(gt_types_list):
        for g in gts:
            if g in type_to_idx:
                targets[i, type_to_idx[g]] = 1

    # --- modality scores --------------------------------------------------
    head_sig = _norm(max_score) + _norm(n_det)           # established Blue-head signal
    modal_scores = {
        "VISUAL_ONLY": head_sig,
        "CONFIG_AWARE": head_sig + cfg_flag,
        "COMPREHENSIVE": head_sig + full_flag,
    }
    modal_type_scores = {
        "VISUAL_ONLY": probs,
        "CONFIG_AWARE": np.maximum(probs, cfg_type),
        "COMPREHENSIVE": np.maximum(probs, full_type),
    }

    results: Dict[str, dict] = {}
    for mode in ("VISUAL_ONLY", "CONFIG_AWARE", "COMPREHENSIVE"):
        binm = best_youden(modal_scores[mode], actuals)
        ptf1 = per_type_f1(modal_type_scores[mode], targets, type_names)
        present = {t: m for t, m in ptf1.items() if m["n_pos"] > 0}
        macro_f1 = float(np.mean([m["f1"] for m in present.values()])) if present else 0.0
        results[mode] = {
            "balanced_accuracy": binm["balacc"],
            "youden_j": binm["youden_j"],
            "auc": binm["auc"],
            "tpr": binm["tpr"], "fpr": binm["fpr"],
            "best_youden_threshold": binm["threshold"],
            "macro_f1_present_types": macro_f1,
            "per_type_f1": ptf1,
        }
        print(f"\n[{mode}]  BalAcc={binm['balacc']:.4f}  J={binm['youden_j']:+.4f}  "
              f"AUC={binm['auc']:.4f}  TPR={binm['tpr']:.3f} FPR={binm['fpr']:.3f}  "
              f"macroF1(present)={macro_f1:.4f}")
        for t, m in sorted(present.items(), key=lambda kv: -kv[1]["f1"])[:8]:
            print(f"    {t:26s} n={m['n_pos']:3d} f1={m['f1']:.3f} "
                  f"P={m['precision']:.3f} R={m['recall']:.3f}")

    out = {
        "task": "detection_modality_ablation",
        "hypothesis": "COMPREHENSIVE >= CONFIG_AWARE >= VISUAL_ONLY",
        "deterministic_single_pass": True,
        "multi_seed_applicable": False,
        "multi_seed_note": (
            "Frozen head + fixed feature cache + deterministic linter/ROC -> "
            "no training or sampling randomness; the eval is a single "
            "deterministic pass, identical across seeds."
        ),
        "head_path": str(args.head),
        "test_features_path": str(args.test_features),
        "vision_encoder": "frozen Qwen2.5-VL-7B (exp25cls head_v1 features)",
        "n_samples": n,
        "n_positives": int(is_misleading.sum()),
        "linter_match_rate": matched / n,
        "modality_mapping": {
            "VISUAL_ONLY": "head signal only: norm(max_score)+norm(n_det) (black-box)",
            "CONFIG_AWARE": "head + axis-config linter (4 config rules, axis_data; gray-box)",
            "COMPREHENSIVE": "head + axis-config + matplotlib-source linter (11 rules; white-box)",
        },
        "results": results,
        "ordering_holds": (
            results["COMPREHENSIVE"]["balanced_accuracy"]
            >= results["CONFIG_AWARE"]["balanced_accuracy"]
            >= results["VISUAL_ONLY"]["balanced_accuracy"]
        ),
    }
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nordering COMPREHENSIVE>=CONFIG>=VISUAL holds: {out['ordering_holds']}")
    print(f"wrote: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
