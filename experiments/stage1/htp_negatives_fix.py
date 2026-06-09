"""Stage 1 follow-up — 病2 收尾嘗試：把真實誠實圖 (HTP) 當負例加進藍方訓練。

Stage 1 結果：C_mixed 在合成複雜圖上判別力極好 (AUC 0.972)，但在真實 HTP 圖上
過度警報 (FPR@τ 0.586)。病因是 sim-to-real：合成複雜圖校準出的門檻搬不到真實圖的
分數分布。最直接的補法不是叫紅方造真實圖（HTP 沒原始資料、無法重建），而是直接把
500 張現成的真實誠實 HTP 圖當負例餵藍方，教它「真實複雜圖 ≠ 誤導」。

乾淨對照（防 self-leakage）
---------------------------
HTP 500 張切 train/test（依 index，互斥）。只有 HTP-train 進訓練，FPR 一律在「沒看過的」
HTP-test 上量 —— 否則 train/test 同分布會讓 FPR 虛低。

  C_mixed         synth(B) + 複雜對抗配對                (Stage 1 主推；control)
  D_mixed_htp     synth(B) + 複雜對抗配對 + HTP-train(真實誠實負例)   (treatment)

兩條件都：9-head 集成、best-epoch 用 complex-val AUC 選、在 complex-val 找 best-Youden τ，
然後量 ① complex-test AUC / BalAcc@τ、② synth AUC（防退化）、③ HTP-test FPR@τ（病2 主數字）、
④ Misviz-real AUC（floor）。

PASS（病2 改善）的判準（跑前寫死）
  D 的 HTP-test FPR@τ 顯著 < C_mixed 的 HTP-test FPR@τ，且 complex-test AUC 不破 0.90，
  且 synth AUC 不退化 (≥ C − 0.02)。

Usage
-----
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    python experiments/stage1/htp_negatives_fix.py \
      --complex-dir data/stage1 --htp data/idea3/real_htp_frozen.pt \
      --misviz data/idea3/real_misviz_frozen.pt --epochs 30 --head-seeds 3 \
      --result data/stage1/htp_negatives_fix_result.json
"""
from __future__ import annotations

import argparse
import json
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


def split_idx(n, frac_train, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(round(n * frac_train))
    return np.sort(perm[:k]), np.sort(perm[k:])


def run_condition(name, train_per_ps, complex_val, complex_test, ab_cache,
                  htp_test, misviz, args, device):
    """train_per_ps: dict ps -> training blob (already concatenated)."""
    cv_f = complex_val["features"]; cv_y = complex_val["actuals"].numpy().astype(int)
    ct_f = complex_test["features"]; ct_y = complex_test["actuals"].numpy().astype(int)
    ht_f = htp_test["features"]
    mv_f = misviz["features"]; mv_y = misviz["actuals"].numpy().astype(int)

    acc = {"cv": np.zeros(len(cv_y)), "ct": np.zeros(len(ct_y)),
           "ht": np.zeros(ht_f.shape[0]), "mv": np.zeros(len(mv_y))}
    per = []
    nH = 0
    for ps in PLAN_SEEDS:
        st = ab_cache[ps]["plotly_test"]; st_y = st["actuals"].numpy().astype(int)
        for hs in range(42, 42 + args.head_seeds):
            head, sel = train_select_auc(
                train_per_ps[ps], cv_f, complex_val["actuals"], epochs=args.epochs,
                lr=args.lr, mlp_dim=args.mlp_dim, batch_size=args.batch_size,
                p_dropout=args.p_dropout, seed=hs, device=device)
            s_cv = _scores(head, cv_f, device); s_ct = _scores(head, ct_f, device)
            s_ht = _scores(head, ht_f, device); s_mv = _scores(head, mv_f, device)
            s_st = _scores(head, st["features"], device)
            acc["cv"] += s_cv; acc["ct"] += s_ct; acc["ht"] += s_ht; acc["mv"] += s_mv
            per.append({"ps": ps, "hs": hs, "sel_val_auc": sel,
                        "complex_test_auc": float(auc_score(s_ct, ct_y)),
                        "synth_auc": float(auc_score(s_st, st_y)),
                        "misviz_auc": float(auc_score(s_mv, mv_y))})
            nH += 1
            print(f"  [{name}] ps{ps} hs{hs}: complexTEST={per[-1]['complex_test_auc']:.3f} "
                  f"synth={per[-1]['synth_auc']:.3f}", flush=True)
    ens = {k: v / nH for k, v in acc.items()}
    cal = best_youden_thr(ens["cv"], cv_y); tau = cal["thr"]
    ct_at = youden_metrics_at(ens["ct"], ct_y, tau)

    def agg(key):
        v = np.array([p[key] for p in per]); return float(v.mean()), float(v.std())
    out = {
        "condition": name, "n_heads": nH,
        "n_train_example": int(train_per_ps[PLAN_SEEDS[0]]["features"].shape[0]),
        "complex_test_auc_ensemble": float(auc_score(ens["ct"], ct_y)),
        "complex_test_auc_perhead_mean": agg("complex_test_auc")[0],
        "complex_test_auc_perhead_std": agg("complex_test_auc")[1],
        "tau_complexval": tau,
        "complex_test_balacc_at_tau": ct_at["balacc"],
        "complex_test_recall_at_tau": ct_at["recall"],
        "complex_test_fpr_at_tau": ct_at["fpr"],
        "synth_auc_perhead_mean": agg("synth_auc")[0],
        "htp_test_fpr_at_tau": fpr_at(ens["ht"], tau),
        "htp_test_fpr_at_0p5": fpr_at(ens["ht"], 0.5),
        "misviz_auc_ensemble": float(auc_score(ens["mv"], mv_y)),
        "misviz_auc_perhead_mean": agg("misviz_auc")[0],
        "per_head": per,
    }
    print(f"[{name}] complexTEST AUC={out['complex_test_auc_ensemble']:.3f} "
          f"BalAcc@τ={ct_at['balacc']:.3f}(rec {ct_at['recall']:.2f}/fpr {ct_at['fpr']:.2f}) | "
          f"synth={out['synth_auc_perhead_mean']:.3f} | "
          f"HTP-test FPR@τ={out['htp_test_fpr_at_tau']:.3f} | "
          f"misviz={out['misviz_auc_ensemble']:.3f}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complex-dir", default="data/stage1")
    ap.add_argument("--htp", default="data/idea3/real_htp_frozen.pt")
    ap.add_argument("--misviz", default="data/idea3/real_misviz_frozen.pt")
    ap.add_argument("--htp-frac-train", type=float, default=0.70)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--result", default="data/stage1/htp_negatives_fix_result.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cdir = Path(args.complex_dir)
    complex_train = load_cached(cdir / "complex_pairs_train.pt")
    complex_val = load_cached(cdir / "complex_pairs_val.pt")
    complex_test = load_cached(cdir / "complex_pairs_test.pt")
    htp = load_cached(Path(args.htp))
    misviz = load_cached(Path(args.misviz))
    ab_cache = {ps: build_AB(ps) for ps in PLAN_SEEDS}

    # HTP split: train (negatives injected) vs test (held-out FPR probe)
    n_htp = htp["features"].shape[0]
    tr_idx, te_idx = split_idx(n_htp, args.htp_frac_train, args.split_seed)
    htp_train = subset(htp, tr_idx)
    htp_test = subset(htp, te_idx)
    assert not (set(tr_idx.tolist()) & set(te_idx.tolist())), "HTP train/test overlap"
    print(f"HTP split: train {len(tr_idx)} (neg inject) / test {len(te_idx)} (held-out FPR). "
          f"all negatives. complex train {complex_train['features'].shape[0]} / "
          f"val {complex_val['features'].shape[0]} / test {complex_test['features'].shape[0]}",
          flush=True)

    # build per-condition training blobs
    C_train = {ps: concat([ab_cache[ps]["B"], complex_train]) for ps in PLAN_SEEDS}
    D_train = {ps: concat([ab_cache[ps]["B"], complex_train, htp_train]) for ps in PLAN_SEEDS}

    print("\n=== control: C_mixed (synth + complex) ===", flush=True)
    C = run_condition("C_mixed", C_train, complex_val, complex_test, ab_cache,
                      htp_test, misviz, args, device)
    print("\n=== treatment: D_mixed_htp (synth + complex + HTP-train negatives) ===", flush=True)
    D = run_condition("D_mixed_htp", D_train, complex_val, complex_test, ab_cache,
                      htp_test, misviz, args, device)

    # pre-registered PASS判準
    fpr_drop = C["htp_test_fpr_at_tau"] - D["htp_test_fpr_at_tau"]
    pass_fpr = D["htp_test_fpr_at_tau"] < C["htp_test_fpr_at_tau"] - 0.05  # 顯著降 (>5pp)
    pass_auc = D["complex_test_auc_ensemble"] >= 0.90                       # 判別力沒崩
    pass_synth = D["synth_auc_perhead_mean"] >= C["synth_auc_perhead_mean"] - 0.02
    verdict = ("PASS" if (pass_fpr and pass_auc and pass_synth) else
               ("PARTIAL" if pass_auc and pass_synth and fpr_drop > 0 else "FAIL"))

    print("\n================ 病2 收尾：HTP 負例注入 ================")
    print(f"{'metric':30s} {'C_mixed':>10s} {'D(+HTP)':>10s} {'Δ':>9s}")
    for lab, k in (("complex-test AUC", "complex_test_auc_ensemble"),
                   ("complex BalAcc@τ", "complex_test_balacc_at_tau"),
                   ("synth AUC", "synth_auc_perhead_mean"),
                   ("HTP-test FPR@τ ★", "htp_test_fpr_at_tau"),
                   ("Misviz-real AUC", "misviz_auc_ensemble")):
        print(f"{lab:30s} {C[k]:10.3f} {D[k]:10.3f} {D[k]-C[k]:+9.3f}")
    print(f"\nHTP-test FPR: {C['htp_test_fpr_at_tau']:.3f} → {D['htp_test_fpr_at_tau']:.3f} "
          f"(降 {fpr_drop:+.3f})")
    print(f"判定 {verdict}: FPR顯著降={pass_fpr} complexAUC≥0.90={pass_auc} "
          f"synth不退化={pass_synth}")

    out = {
        "design": "病2 fix attempt: inject real honest HTP charts as negatives into Blue "
                  "training; FPR measured on held-out HTP-test. C_mixed (control) vs "
                  "D_mixed_htp (treatment). 9-head ensemble, τ=complex-val best-Youden.",
        "htp_split": {"train_neg": int(len(tr_idx)), "test_neg": int(len(te_idx)),
                      "frac_train": args.htp_frac_train, "seed": args.split_seed},
        "C_mixed": C, "D_mixed_htp": D,
        "htp_test_fpr_drop": fpr_drop,
        "verdict": verdict,
        "pass_detail": {"fpr_significant_drop>0.05": bool(pass_fpr),
                        "complex_auc>=0.90": bool(pass_auc),
                        "synth_no_regress": bool(pass_synth)},
    }
    Path(args.result).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {args.result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
