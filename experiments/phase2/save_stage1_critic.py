"""Phase 2 Step 0 — persist the Stage-1 critic as a deployable checkpoint.

The Stage-1 best critic (condition D_mixed_htp: synth single-series + complex
adversarial pairs + real HTP honest negatives) was trained in-memory by
htp_negatives_fix.py and never saved. Phase 2 needs it on disk to score generated
charts. This retrains the SAME recipe, saves the 9-head ensemble state_dicts + the
complex-val-calibrated best-Youden threshold + provenance, and re-reports the
headline metrics so the saved critic is verified-equivalent to the audited one.

Output: outputs/phase2/stage1_critic.pt  (consumed by the Phase 2 critic shim)

Usage:
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    python experiments/phase2/save_stage1_critic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.run_ablation import concat, subset  # noqa: E402
from experiments.idea3.eval_real_transfer import build_AB, _scores  # noqa: E402
from experiments.idea3.eval_chartgen_transfer import auc_score  # noqa: E402
from experiments.stage1.train_eval_stage1 import (  # noqa: E402
    train_select_auc, best_youden_thr, youden_metrics_at, fpr_at, PLAN_SEEDS,
)
from experiments.stage1.htp_negatives_fix import split_idx  # noqa: E402

EPOCHS, LR, MLP_DIM, BS, PDROP, HEAD_SEEDS = 30, 1e-3, 1024, 64, 0.1, 3
OUT = ROOT / "outputs/phase2/stage1_critic.pt"


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = ROOT / "data/stage1"
    complex_train = load_cached(cdir / "complex_pairs_train.pt")
    complex_val = load_cached(cdir / "complex_pairs_val.pt")
    complex_test = load_cached(cdir / "complex_pairs_test.pt")
    htp = load_cached(ROOT / "data/idea3/real_htp_frozen.pt")
    ab_cache = {ps: build_AB(ps) for ps in PLAN_SEEDS}
    hd = complex_train["hidden_dim"]

    # HTP split identical to htp_negatives_fix.py (seed 2026, 70% train)
    tr_idx, te_idx = split_idx(htp["features"].shape[0], 0.70, 2026)
    htp_train = subset(htp, tr_idx); htp_test = subset(htp, te_idx)
    print(f"D_mixed_htp recipe: synth(B) + complex_train({complex_train['features'].shape[0]}) "
          f"+ HTP-train({len(tr_idx)} neg). HTP-test held out ({len(te_idx)}).", flush=True)

    cv_f = complex_val["features"]; cv_y = complex_val["actuals"].numpy().astype(int)
    ct_f = complex_test["features"]; ct_y = complex_test["actuals"].numpy().astype(int)

    state_dicts, sel_aucs = [], []
    acc_cv = np.zeros(len(cv_y)); acc_ct = np.zeros(len(ct_y))
    acc_htp = np.zeros(htp_test["features"].shape[0])
    for ps in PLAN_SEEDS:
        train_blob = concat([ab_cache[ps]["B"], complex_train, htp_train])
        for hs in range(42, 42 + HEAD_SEEDS):
            head, sel = train_select_auc(
                train_blob, cv_f, complex_val["actuals"], epochs=EPOCHS, lr=LR,
                mlp_dim=MLP_DIM, batch_size=BS, p_dropout=PDROP, seed=hs, device=device)
            state_dicts.append({k: v.detach().cpu() for k, v in head.state_dict().items()})
            sel_aucs.append(sel)
            acc_cv += _scores(head, cv_f, device)
            acc_ct += _scores(head, ct_f, device)
            acc_htp += _scores(head, htp_test["features"], device)
            print(f"  saved head ps{ps} hs{hs} sel_val_auc={sel:.3f}", flush=True)

    nH = len(state_dicts)
    ens_cv = acc_cv / nH; ens_ct = acc_ct / nH; ens_htp = acc_htp / nH
    cal = best_youden_thr(ens_cv, cv_y); tau = cal["thr"]
    ct_auc = float(auc_score(ens_ct, ct_y))
    ct_at = youden_metrics_at(ens_ct, ct_y, tau)
    htp_fpr = fpr_at(ens_htp, tau)

    metrics = {"complex_test_auc_ensemble": ct_auc,
               "complex_test_balacc_at_tau": ct_at["balacc"],
               "complex_test_recall_at_tau": ct_at["recall"],
               "complex_test_fpr_at_tau": ct_at["fpr"],
               "htp_test_fpr_at_tau": htp_fpr, "tau": tau,
               "n_heads": nH}
    print("\n=== saved-critic verification (should match audited D_mixed_htp) ===")
    print(f"complex-test AUC {ct_auc:.3f} | BalAcc@τ {ct_at['balacc']:.3f} "
          f"(rec {ct_at['recall']:.2f}/fpr {ct_at['fpr']:.2f}) | τ {tau:.3f} | "
          f"HTP-test FPR@τ {htp_fpr:.3f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "head_state_dicts": state_dicts,         # 9-head ensemble
        "hidden_dim": hd, "mlp_dim": MLP_DIM, "p_dropout": PDROP,
        "tau": tau,                              # complex-val best-Youden threshold
        "recipe": "D_mixed_htp (synth_B + complex_pairs + HTP-train negatives), "
                  "best-epoch by complex-val AUC, frozen-base masked-mean features",
        "encoder_model": "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        "feature_recipe": "frozen_base_masked_mean_autocast",
        "score": "max sigmoid prob over 28 types = P(misleading); ensemble = mean over heads",
        "metrics": metrics, "sel_val_aucs": sel_aucs,
        "htp_train_idx": tr_idx.tolist(), "htp_test_idx": te_idx.tolist(),
    }, OUT)
    print(f"\nwrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {nH} heads)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
