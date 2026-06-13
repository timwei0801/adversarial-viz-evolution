"""Blue R4 Weapon 2 — retrain the 9-head critic to cover 6 visual blind-spot
classes, and bake in the Weapon-3 conservative aggregation + per-type calibration.

The blindspot17 scout (2026-06-12) showed 6 classes are eye-visible (AUC>=0.84)
but the frozen critic's target cells were DEAD ZERO (never trained — 0 samples):
  binning_manipulation, inconsistent_intervals, comparison_distortion,
  dual_axis_manipulation, context_omission, cumulative_misuse.
This script regenerates those 6 (reusing the scout's plotly generators), splits
leak-safe by table_id (= class+variant: a clean/attack pair shares one table),
extracts frozen-encoder features, and retrains the SAME D_mixed_htp recipe with
the 6-class data appended. The held-out test split measures per-class AUC; the
complex-test AUC is the no-side-effect gate.

Output: outputs/phase2/stage1_critic_r4.pt  (agg + type_bias baked in)
        outputs/phase2/weapon2_result.json

Run (GPU 0 free):
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/weapon2_retrain_head.py --n-variants 24 --agg min
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v25cls_train_head import load_cached  # noqa: E402
from experiments.idea3.run_ablation import concat, subset  # noqa: E402
from experiments.idea3.eval_real_transfer import build_AB, _scores  # noqa: E402
from experiments.idea3.eval_chartgen_transfer import auc_score  # noqa: E402
from experiments.stage1.train_eval_stage1 import (  # noqa: E402
    train_select_auc, best_youden_thr, youden_metrics_at, fpr_at, PLAN_SEEDS)
from experiments.stage1.htp_negatives_fix import split_idx  # noqa: E402
from experiments.blindspot17.gen_blindspot_batches import GENERATORS, SEVS  # noqa: E402
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402
from experiments.phase2.phase2_core import _aggregate_heads, apply_type_bias  # noqa: E402

SIX = ["binning_manipulation", "inconsistent_intervals", "comparison_distortion",
       "dual_axis_manipulation", "context_omission", "cumulative_misuse"]
TYPE_IDX = {n: i for i, n in enumerate(MisleaderClassifierHead.TYPE_NAMES)}
EPOCHS, LR, MLP_DIM, BS, PDROP, HEAD_SEEDS = 30, 1e-3, 1024, 64, 0.1, 3
IMG_DIR = ROOT / "data/blue_r4/six_class/images"
OUT_CRITIC = ROOT / "outputs/phase2/stage1_critic_r4.pt"
OUT_JSON = ROOT / "outputs/phase2/weapon2_result.json"


def gen_six(n_variants: int) -> List[dict]:
    """Render the 6 classes at n_variants each (sev rotates). table_id = cls+variant
    so a clean/attack pair never straddles the train/test split (leak-safe)."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    recs = []
    for cls in SIX:
        gen = GENERATORS[cls]
        cdir = IMG_DIR / cls
        cdir.mkdir(exist_ok=True)
        ok = 0
        for v in range(n_variants):
            rng = np.random.default_rng(40000 + SIX.index(cls) * 1000 + v)
            sev = SEVS[v % len(SEVS)]
            try:
                clean, attack, meta = gen(rng, sev)
            except Exception as e:  # noqa: BLE001 — record, keep going
                print(f"  [gen-err] {cls} v{v}: {type(e).__name__}: {e}", flush=True)
                continue
            for role, png in (("clean", clean), ("attack", attack)):
                p = cdir / f"{cls}_v{v:02d}_{role}.png"
                p.write_bytes(png)
                recs.append({"sid": p.stem, "class": cls, "variant": v, "role": role,
                             "severity": sev, "table_id": f"{cls}_v{v:02d}",
                             "image": str(p.relative_to(ROOT)),
                             "is_misleading": role == "attack"})
            ok += 1
        print(f"[gen] {cls:26s} {ok}/{n_variants} pairs", flush=True)
    return recs


def extract_features(critic, recs: List[dict], batch: int = 8) -> torch.Tensor:
    feats = []
    t0 = time.time()
    for i in range(0, len(recs), batch):
        imgs = [Image.open(ROOT / r["image"]).convert("RGB") for r in recs[i:i + batch]]
        feats.append(critic._feature(imgs).cpu())
        if (i // batch) % 8 == 0:
            print(f"  feat {i + len(imgs)}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)
    return torch.cat(feats, dim=0)


def build_blob(recs, feats, idx) -> dict:
    """6-class blob (features, multi-hot labels, actuals) for the given indices."""
    n = len(idx)
    labels = torch.zeros((n, MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
    actuals = torch.zeros(n, dtype=torch.int64)
    for j, i in enumerate(idx):
        r = recs[i]
        if r["role"] == "attack":
            labels[j, TYPE_IDX[r["class"]]] = 1.0
            actuals[j] = 1
    return {"features": feats[idx], "labels": labels, "actuals": actuals,
            "hidden_dim": feats.shape[1]}


def fit_type_bias(ens, actuals, chart_types) -> Dict[str, float]:
    honest = actuals == 0
    g = float(ens[honest].mean())
    bias = {}
    for t in sorted(set(chart_types)):
        m = honest & np.array([c == t for c in chart_types])
        if m.sum() >= 5:
            bias[t] = round(max(0.0, float(ens[m].mean()) - g), 4)
    return bias


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-variants", type=int, default=24,
                    help="variants per class (pilot 24, full 48). sev rotates 0.7/0.8/0.9")
    ap.add_argument("--test-frac", type=float, default=0.25,
                    help="fraction of table_ids (variants) held out per class")
    ap.add_argument("--agg", default="min", help="ensemble aggregation baked into critic")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 1. render the 6 classes ----
    print(f"=== Weapon 2: generate 6 classes x {args.n_variants} variants ===", flush=True)
    recs = gen_six(args.n_variants)

    # ---- 2. extract frozen-encoder features (needs the critic's encoder) ----
    from experiments.phase2.phase2_core import Phase2Critic
    critic = Phase2Critic(critic_path=ROOT / "outputs/phase2/stage1_critic.pt")
    print(f"=== extract features for {len(recs)} six-class images ===", flush=True)
    six_feats = extract_features(critic, recs)

    # ---- 3. leak-safe split by table_id (variant): clean+attack stay together ----
    rng = np.random.default_rng(2026)
    train_idx, test_idx = [], []
    for cls in SIX:
        vs = sorted({recs[i]["variant"] for i in range(len(recs)) if recs[i]["class"] == cls})
        perm = rng.permutation(vs)
        k = max(1, int(round(len(vs) * args.test_frac)))
        test_v = set(perm[:k].tolist())
        for i in range(len(recs)):
            if recs[i]["class"] != cls:
                continue
            (test_idx if recs[i]["variant"] in test_v else train_idx).append(i)
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    six_train = build_blob(recs, six_feats, train_idx)
    six_test = build_blob(recs, six_feats, test_idx)
    print(f"[split] six-class train {len(train_idx)} / test {len(test_idx)} "
          f"(leak-safe by variant; {int(six_train['actuals'].sum())} train pos)", flush=True)

    # ---- 4. retrain D_mixed_htp + six_train (same recipe as save_stage1_critic) ----
    cdir = ROOT / "data/stage1"
    complex_train = load_cached(cdir / "complex_pairs_train.pt")
    complex_val = load_cached(cdir / "complex_pairs_val.pt")
    complex_test = load_cached(cdir / "complex_pairs_test.pt")
    htp = load_cached(ROOT / "data/idea3/real_htp_frozen.pt")
    ab_cache = {ps: build_AB(ps) for ps in PLAN_SEEDS}
    tr_idx, te_idx = split_idx(htp["features"].shape[0], 0.70, 2026)
    htp_train = subset(htp, tr_idx); htp_test = subset(htp, te_idx)
    cv_f, cv_y = complex_val["features"], complex_val["actuals"].numpy().astype(int)
    ct_f, ct_y = complex_test["features"], complex_test["actuals"].numpy().astype(int)

    print("=== retrain 9-head ensemble (D_mixed_htp + six-class) ===", flush=True)
    state_dicts, sel_aucs = [], []
    acc_cv = np.zeros(len(cv_y)); acc_ct = np.zeros(len(ct_y))
    acc_htp = np.zeros(htp_test["features"].shape[0])
    six_test_per_head = []  # (H, n_test, 28) for per-class AUC
    for ps in PLAN_SEEDS:
        train_blob = concat([ab_cache[ps]["B"], complex_train, htp_train, six_train])
        for hs in range(42, 42 + HEAD_SEEDS):
            head, sel = train_select_auc(
                train_blob, cv_f, complex_val["actuals"], epochs=EPOCHS, lr=LR,
                mlp_dim=MLP_DIM, batch_size=BS, p_dropout=PDROP, seed=hs, device=device)
            state_dicts.append({k: v.detach().cpu() for k, v in head.state_dict().items()})
            sel_aucs.append(sel)
            acc_cv += _scores(head, cv_f, device)
            acc_ct += _scores(head, ct_f, device)
            acc_htp += _scores(head, htp_test["features"], device)
            with torch.no_grad():
                p = torch.sigmoid(head.forward_logits(six_test["features"].to(device))).cpu().numpy()
            six_test_per_head.append(p)
            print(f"  head ps{ps} hs{hs} sel_val_auc={sel:.3f}", flush=True)

    nH = len(state_dicts)
    ens_cv = acc_cv / nH; ens_ct = acc_ct / nH; ens_htp = acc_htp / nH
    tau = best_youden_thr(ens_cv, cv_y)["thr"]
    ct_auc = float(auc_score(ens_ct, ct_y))
    ct_at = youden_metrics_at(ens_ct, ct_y, tau)
    htp_fpr = fpr_at(ens_htp, tau)

    # ---- 5. Weapon-3 calibration: fit type_bias on complex-val under chosen agg ----
    cv_ph = []  # (H, Nval) max-over-28 per head, from cached features
    for sd in state_dicts:
        h = MisleaderClassifierHead(hidden_dim=complex_train["hidden_dim"],
                                    mlp_dim=MLP_DIM, p_dropout=PDROP).to(device)
        h.load_state_dict(sd); h.eval()
        with torch.no_grad():
            cv_ph.append(torch.sigmoid(h.forward_logits(cv_f.to(device))).max(dim=1).values.cpu().numpy())
    cv_ph = np.stack(cv_ph, axis=0)
    man = json.loads((ROOT / "data/stage1/complex_all_manifest.json").read_text())
    sid2ct = {r["sid"]: r["chart_type"] for r in man["records"]}
    cv_ct = [sid2ct.get(s, "?") for s in complex_val["sample_ids"]]
    cv_ens_agg = _aggregate_heads(cv_ph, args.agg)
    type_bias = fit_type_bias(cv_ens_agg, np.array(cv_y), cv_ct)

    # ---- 6. per-class six-test AUC (target cell + p_mis), under deployed agg ----
    six_ph = np.stack(six_test_per_head, axis=0)             # (H, n_test, 28)
    six_pmis_agg = _aggregate_heads(six_ph.max(axis=2), args.agg)  # (n_test,)
    test_recs = [recs[i] for i in test_idx]
    per_class = {}
    for cls in SIX:
        idx = [j for j, r in enumerate(test_recs) if r["class"] == cls]
        att = [j for j in idx if test_recs[j]["role"] == "attack"]
        cln = [j for j in idx if test_recs[j]["role"] == "clean"]
        tgt = TYPE_IDX[cls]
        tgt_agg = _aggregate_heads(six_ph[:, :, tgt], args.agg)   # (n_test,) target cell
        a_t = np.array([tgt_agg[j] for j in att]); c_t = np.array([tgt_agg[j] for j in cln])
        a_p = np.array([six_pmis_agg[j] for j in att]); c_p = np.array([six_pmis_agg[j] for j in cln])
        def _auc(pos, neg):
            if not len(pos) or not len(neg):
                return float("nan")
            d = pos[:, None] - neg[None, :]
            return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(pos) * len(neg)))
        per_class[cls] = {
            "n_attack": len(att), "n_clean": len(cln),
            "target_cell_auc": round(_auc(a_t, c_t), 3),
            "pmis_auc": round(_auc(a_p, c_p), 3),
            "target_attack_mean": round(float(a_t.mean()) if len(att) else float("nan"), 3),
            "target_clean_mean": round(float(c_t.mean()) if len(cln) else float("nan"), 3),
        }
        print(f"  [six-AUC] {cls:26s} target-cell AUC={per_class[cls]['target_cell_auc']} "
              f"(attack {per_class[cls]['target_attack_mean']} vs clean "
              f"{per_class[cls]['target_clean_mean']}) | pmis AUC={per_class[cls]['pmis_auc']}",
              flush=True)

    # ---- 7. save new critic with agg + type_bias baked in ----
    metrics = {"complex_test_auc_ensemble": ct_auc,
               "complex_test_balacc_at_tau": ct_at["balacc"],
               "complex_test_recall_at_tau": ct_at["recall"],
               "complex_test_fpr_at_tau": ct_at["fpr"],
               "htp_test_fpr_at_tau": htp_fpr, "tau": tau, "n_heads": nH,
               "six_class": per_class}
    torch.save({
        "head_state_dicts": state_dicts,
        "hidden_dim": complex_train["hidden_dim"], "mlp_dim": MLP_DIM, "p_dropout": PDROP,
        "tau": tau, "agg": args.agg, "type_bias": type_bias,
        "recipe": "Blue R4 Weapon 2: D_mixed_htp + 6 visual blind-spot classes "
                  "(table_id leak-safe split); Weapon-3 agg + per-type calibration baked in",
        "encoder_model": "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        "feature_recipe": "frozen_base_masked_mean_autocast",
        "score": f"max sigmoid over 28 types; ensemble = {args.agg} over heads",
        "metrics": metrics, "sel_val_aucs": sel_aucs,
        "htp_train_idx": tr_idx.tolist(), "htp_test_idx": te_idx.tolist(),
    }, OUT_CRITIC)
    OUT_JSON.write_text(json.dumps({
        "n_variants": args.n_variants, "agg": args.agg, "type_bias": type_bias,
        "n_six_train": int(len(train_idx)), "n_six_test": int(len(test_idx)),
        "metrics": metrics,
        "baseline_critic_metrics": {  # the deployed stage1_critic.pt headline (mean agg)
            "complex_test_auc": 0.9708, "complex_test_balacc": 0.924,
            "complex_test_fpr": 0.032, "htp_fpr": 0.053},
    }, indent=2))
    print("\n=== Weapon 2 retrain summary ===")
    print(f"complex-test AUC {ct_auc:.4f} (baseline 0.9708) | BalAcc@τ {ct_at['balacc']:.3f} "
          f"(baseline 0.924) | HTP-test FPR@τ {htp_fpr:.3f} (baseline 0.053) | τ {tau:.3f}")
    print(f"agg={args.agg} type_bias={type_bias}")
    print(f"6-class held-out target-cell AUC: "
          f"{ {c: per_class[c]['target_cell_auc'] for c in SIX} }")
    print(f"wrote {OUT_CRITIC}\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
