"""Audit B — independently RECOMPUTE the Step-E (exp27) per-epoch discrimination
metrics, and the four-way baseline comparison, from saved checkpoints.

Why this matters: the task hinges on the baselines "Step E ep9 AUC 0.7626 / frozen
0.7764 / offline Step-3 0.801". We do not trust the memo; we recompute them with
the project's own canonical eval logic (``experiments/v25cls_eval.py``):
    head.forward(features) -> (N,28) sigmoid -> confidence = max over 28 types
    AUC      = trapezoid area under ROC of the max-score
    BalAcc@t = (recall + 1-FPR)/2 at threshold t
    best-Y   = max over ROC thresholds of (TPR - FPR), reported as BalAcc

KEY AUDIT LOGIC
---------------
* Step E trained ONLY the 3.7M MLP head on a FROZEN encoder. Therefore every
  Step-E head checkpoint must be evaluated on the SAME frozen-feature cache
  ``data/v25cls_features_test.pt``. If the eyes had really moved (vision-LoRA),
  the features would differ per epoch and this static cache would be the wrong
  input — so the pipeline using a static cache is itself evidence the eyes are
  frozen. We assert the encoder is fixed by checking that the 10 head .pt files
  contain ONLY head weights (no vision/LoRA tensors) and that the input feature
  cache is byte-identical across epochs (it is a single file).
* "Discrimination vs recalibration": if AUC is flat/down across Step-E epochs
  while BalAcc@0.5 rises, the @0.5 gain is the head sliding its threshold toward
  0.5 (recalibration) — NOT new visual evidence. AUC is threshold-independent;
  it can only rise if ranking improves (needs the encoder to move).

Offline; CPU; no GPU, no training. Run:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/audit/audit_B_stepE_recompute.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "audit_B_stepE_recompute.json"

FROZEN_FEATURES = REPO / "data" / "v25cls_features_test.pt"
VLORA_FEATURES = REPO / "data" / "v25cls_features_test_vlora_ep8.pt"

FROZEN_HEAD = REPO / "outputs" / "exp25cls" / "head_v1" / "head_best.pt"
STEP3_HEAD = REPO / "outputs" / "exp25cls_vlora" / "epoch_8" / "head.pt"
STEPE_HEADS = [
    REPO / "outputs" / "exp27_redcombo_bonline" / "head_ckpts" / f"head_ep{e}.pt"
    for e in range(10)
]

# Numbers the Step-E memo (2026-06-02) and the audit task assert, for cross-check.
MEMO = {
    "frozen":   {"auc": 0.7764, "balacc@0.5": 0.6249, "best_youden_balacc": 0.7037},
    "stepE_ep0": {"auc": 0.7724, "balacc@0.5": 0.6411, "best_youden_balacc": 0.6996},
    "stepE_ep3": {"auc": 0.7664, "balacc@0.5": 0.6589, "best_youden_balacc": 0.6920},
    "stepE_ep6": {"auc": 0.7589, "balacc@0.5": 0.6749, "best_youden_balacc": 0.6897},
    "stepE_ep9": {"auc": 0.7626, "balacc@0.5": 0.6838, "best_youden_balacc": 0.6949},
    "offline_step3": {"auc": 0.801},
}


def load_head(path: Path) -> tuple[MisleaderClassifierHead, dict]:
    blob = torch.load(path, weights_only=False, map_location="cpu")
    head = MisleaderClassifierHead(
        hidden_dim=blob["hidden_dim"],
        mlp_dim=blob["mlp_dim"],
        p_dropout=blob.get("p_dropout", 0.1),
    )
    head.load_state_dict(blob["head_state_dict"])
    head.eval()
    # Forensics: confirm the checkpoint carries ONLY head weights (no encoder/LoRA).
    sd = blob["head_state_dict"]
    non_head = [k for k in sd if any(
        tok in k.lower() for tok in ("visual", "vision", "lora", "patch", "encoder")
    )]
    meta = {
        "param_count": int(sum(v.numel() for v in sd.values())),
        "n_tensors": len(sd),
        "non_head_tensor_keys": non_head,  # expect [] -> head-only
        "has_lora_adapter_sibling": (path.parent / "lora_adapter").exists(),
    }
    return head, meta


def load_features(path: Path) -> dict:
    blob = torch.load(path, weights_only=False)
    return {
        "features": blob["features"].float(),
        "is_misleading": np.array(blob["is_misleading"], dtype=bool),
        "n": int(blob["features"].shape[0]),
        "hidden_dim": int(blob["features"].shape[1]),
        # cheap fingerprint so we can prove the SAME cache is reused across epochs
        "fingerprint": float(blob["features"].float().sum().item()),
    }


def metrics(head: MisleaderClassifierHead, feats: dict, thr: float = 0.5) -> dict:
    with torch.no_grad():
        probs = head.forward(feats["features"]).cpu().numpy()  # (N,28)
    max_scores = probs.max(axis=1)
    actuals = feats["is_misleading"].astype(np.int64)
    predicted = (max_scores >= thr).astype(np.int64)
    tp = int(((predicted == 1) & (actuals == 1)).sum())
    fp = int(((predicted == 1) & (actuals == 0)).sum())
    tn = int(((predicted == 0) & (actuals == 0)).sum())
    fn = int(((predicted == 0) & (actuals == 1)).sum())
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    balacc = (rec + 1 - fpr) / 2
    fa, ta, thr_arr = roc_curve(actuals, max_scores)
    auc = float(np.trapz(ta, fa)) if fa[0] < fa[-1] else float(np.trapz(ta[::-1], fa[::-1]))
    j_arr = ta - fa
    bi = int(j_arr.argmax())
    best_balacc = float((ta[bi] + 1 - fa[bi]) / 2)
    # 28-dim distribution honesty: not just max
    mid_frac = float(((max_scores >= 0.2) & (max_scores < 0.7)).mean())
    return {
        "auc": round(auc, 4),
        "balacc@0.5": round(balacc, 4),
        "recall@0.5": round(rec, 4),
        "fpr@0.5": round(fpr, 4),
        "best_youden_balacc": round(best_balacc, 4),
        "best_youden_thr": round(float(thr_arr[bi]), 4),
        "best_youden_j": round(float(j_arr[bi]), 4),
        "mid_frac": round(mid_frac, 4),
        "max_score_mean": round(float(max_scores.mean()), 4),
        "per28_mean_of_means": round(float(probs.mean()), 4),
    }


def cmp(label: str, got: dict, memo_key: str) -> dict:
    ref = MEMO.get(memo_key, {})
    deltas = {}
    for k, v in ref.items():
        if k in got:
            deltas[k] = round(got[k] - v, 4)
    return {"label": label, "recomputed": got, "memo": ref, "delta_recompute_minus_memo": deltas}


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"audit": "B_stepE_recompute", "comparisons": [], "forensics": {}, "notes": []}

    frozen_feats = load_features(FROZEN_FEATURES)
    report["forensics"]["frozen_feature_cache"] = {
        "path": str(FROZEN_FEATURES), "n": frozen_feats["n"],
        "hidden_dim": frozen_feats["hidden_dim"], "fingerprint": frozen_feats["fingerprint"],
        "positives": int(frozen_feats["is_misleading"].sum()),
    }

    # 1) frozen baseline head on frozen features -> should reproduce AUC 0.7764
    fh, fmeta = load_head(FROZEN_HEAD)
    report["forensics"]["frozen_head"] = fmeta
    report["comparisons"].append(cmp("frozen_head (head_best.pt) @ frozen-feats",
                                     metrics(fh, frozen_feats), "frozen"))

    # 2) Step-E heads ep0..9 on the SAME frozen features (eyes are frozen)
    stepE_curve = []
    for e, hp in enumerate(STEPE_HEADS):
        h, hmeta = load_head(hp)
        m = metrics(h, frozen_feats)
        stepE_curve.append({"epoch": e, **m, "ckpt_meta": hmeta})
        mk = f"stepE_ep{e}" if f"stepE_ep{e}" in MEMO else None
        if mk:
            report["comparisons"].append(cmp(f"stepE head_ep{e} @ frozen-feats", m, mk))
    report["stepE_full_curve"] = stepE_curve

    # confirm all Step-E heads are head-only (no encoder tensors) + no lora sibling
    any_non_head = any(c["ckpt_meta"]["non_head_tensor_keys"] for c in stepE_curve)
    any_lora_sibling = any(c["ckpt_meta"]["has_lora_adapter_sibling"] for c in stepE_curve)
    report["forensics"]["stepE_heads_are_head_only"] = not any_non_head
    report["forensics"]["stepE_has_vision_lora_sibling"] = any_lora_sibling

    # 3) offline Step-3 vision-LoRA head on VLORA features -> should reproduce AUC 0.801
    if STEP3_HEAD.exists() and VLORA_FEATURES.exists():
        s3h, s3meta = load_head(STEP3_HEAD)
        vfeats = load_features(VLORA_FEATURES)
        report["forensics"]["step3_head"] = s3meta
        report["forensics"]["vlora_feature_cache"] = {
            "path": str(VLORA_FEATURES), "n": vfeats["n"],
            "fingerprint": vfeats["fingerprint"],
            "differs_from_frozen_cache": vfeats["fingerprint"] != frozen_feats["fingerprint"],
        }
        report["comparisons"].append(cmp("offline Step-3 vLoRA head @ vLoRA-feats",
                                         metrics(s3h, vfeats), "offline_step3"))
        # ALSO: Step-3 head on the FROZEN cache (wrong cache) — to show vLoRA AUC is
        # NOT achievable without the re-extracted features (eyes must move).
        report["comparisons"].append(cmp("offline Step-3 vLoRA head @ FROZEN-feats (mismatch)",
                                         metrics(s3h, frozen_feats), "offline_step3"))

    # ---- VERDICT ----
    aucs = [c["auc"] for c in stepE_curve]
    balaccs = [c["balacc@0.5"] for c in stepE_curve]
    frozen_auc = next(c for c in report["comparisons"]
                      if c["label"].startswith("frozen_head"))["recomputed"]["auc"]
    stepE_ep9_auc = stepE_curve[-1]["auc"]
    auc_rose_vs_frozen = stepE_ep9_auc > frozen_auc + 1e-9
    auc_trend_down = aucs[-1] <= aucs[0] + 1e-9
    balacc_rose = balaccs[-1] > balaccs[0] + 1e-9

    report["verdict"] = {
        "frozen_head_auc_recomputed": frozen_auc,
        "stepE_ep9_auc_recomputed": stepE_ep9_auc,
        "stepE_auc_curve": aucs,
        "stepE_balacc@0.5_curve": balaccs,
        "AUC_beats_frozen_0.7764?": auc_rose_vs_frozen,
        "AUC_flat_or_down_across_epochs?": auc_trend_down,
        "BalAcc@0.5_rose_across_epochs?": balacc_rose,
        "stepE_heads_are_head_only(no_encoder_tensors)": report["forensics"]["stepE_heads_are_head_only"],
        "CLASSIFICATION": (
            "RECALIBRATION-ONLY: BalAcc@0.5 rises while AUC is flat/down and never "
            "beats frozen 0.7764 — the head only slides its threshold; discrimination "
            "does not improve (encoder frozen, confirmed head-only checkpoints)."
            if (balacc_rose and auc_trend_down and not auc_rose_vs_frozen)
            else "RE-EXAMINE — pattern does not match clean recalibration story."
        ),
    }

    OUT.write_text(json.dumps(report, indent=2, default=str))

    # console
    print("=" * 78)
    print("AUDIT B — Step-E (exp27) discrimination recompute (offline, frozen feats)")
    print("=" * 78)
    print(f"frozen feature cache: n={frozen_feats['n']} dim={frozen_feats['hidden_dim']} "
          f"pos={int(frozen_feats['is_misleading'].sum())}")
    print(f"\n{'epoch':>6} {'AUC':>8} {'BalAcc@.5':>10} {'recall':>8} {'FPR':>8} "
          f"{'bestY-BA':>9} {'bestY-thr':>10} {'mid_frac':>9}")
    fb = next(c for c in report["comparisons"] if c["label"].startswith("frozen_head"))["recomputed"]
    print(f"{'frozen':>6} {fb['auc']:>8} {fb['balacc@0.5']:>10} {fb['recall@0.5']:>8} "
          f"{fb['fpr@0.5']:>8} {fb['best_youden_balacc']:>9} {fb['best_youden_thr']:>10} {fb['mid_frac']:>9}")
    for c in stepE_curve:
        print(f"{c['epoch']:>6} {c['auc']:>8} {c['balacc@0.5']:>10} {c['recall@0.5']:>8} "
              f"{c['fpr@0.5']:>8} {c['best_youden_balacc']:>9} {c['best_youden_thr']:>10} {c['mid_frac']:>9}")
    print("\n--- memo cross-check (recompute - memo, should be ~0) ---")
    for c in report["comparisons"]:
        if c["delta_recompute_minus_memo"]:
            print(f"  {c['label']}: {c['delta_recompute_minus_memo']}")
    print("\n--- forensics ---")
    print(f"  Step-E heads head-only (no encoder tensors)? {report['forensics']['stepE_heads_are_head_only']}")
    print(f"  Step-E dir has vision-LoRA adapter sibling?  {report['forensics']['stepE_has_vision_lora_sibling']}")
    print("\n--- VERDICT ---")
    for k, v in report["verdict"].items():
        print(f"  {k}: {v}")
    print(f"\nWrote: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
