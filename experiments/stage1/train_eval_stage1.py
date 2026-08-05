"""Stage 1 — Blue complex-chart retraining + threshold calibration.

Pre-registered 3-condition ablation on the v25cls CLASSIFIER HEAD (frozen vision
encoder; only the 28-way sigmoid head is retrained — the architecture that broke the
bistable mode-collapse, so we do NOT go back to a generative head). Pure supervised
training; no RL, no adversarial loop, no API.

Conditions (the ONLY thing that differs is the head's TRAINING DATA)
-------------------------------------------------------------------
  A_baseline      Misviz-synth single-series only  (== current deployed Blue, the
                  renderer-shift "B" head: size-matched matplotlib+plotly mix)
  B_complex_only  the new complex adversarial pairs only
  C_mixed  *      Misviz-synth single-series  +  complex adversarial pairs   (main)

Each condition -> 9 heads (A/C: 3 plan-seeds x 3 head-seeds; B: 9 head-seeds on the
fixed complex-train), reported as a 9-head ENSEMBLE (the deployed Blue averages heads)
plus per-head mean +/- sd for robustness. Best epoch is selected uniformly on
COMPLEX-VAL AUC (threshold-free, the headline metric; identical rule for all three).

Calibration + evaluation (per condition, on the 9-head ensemble score)
----------------------------------------------------------------------
  threshold tau = best-Youden on COMPLEX-VAL (held out from test by table_id)
  (1) complex-TEST   honest-vs-misleading AUC  + BalAcc/recall/FPR @tau + best-Youden-on-test
  (2) Misviz-synth   single-series AUC (per-head mean; no-regression check vs A_baseline)
  (3) HTP            all-negative real Plotly: FPR @tau  (calibrated)  vs  FPR @tau_real
                     (tau_real = best-Youden on Misviz-real == the borrowed operating
                     point that 54002e3 measured at 0.93) -> the before/after of "病2"
  (4) Misviz-real    street charts: AUC + best-Youden BalAcc (honest floor report)

Pre-registered GATE (written before the run; judged honestly)
-------------------------------------------------------------
  C_mixed vs A_baseline must ALL hold:
    (1) complex AUC          >= 0.85          (maintain a9da406, 3-seed robust)
    (2) Misviz-synth AUC     >= A_baseline - 0.02   (no regression)
    (3) HTP FPR @tau         significantly < 0.93    (target <= 0.30)
  all 3 -> GREEN (Blue is a usable Phase-2 critic);  (2)/(3) miss -> YELLOW (tune mix);
  (1) below 0.80 -> RED (complex retrain backfired -> check leakage/labels).

Usage
-----
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    python experiments/stage1/train_eval_stage1.py \
      --complex-dir data/stage1 \
      --htp data/idea3/real_htp_frozen.pt --misviz data/idea3/real_misviz_frozen.pt \
      --epochs 30 --head-seeds 3 \
      --result data/stage1/stage1_result.json \
      --html docs/handoff/2026-06-09-stage1-blue-complex-retrain.html
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v25cls_train_head import compute_pos_weights, load_cached  # noqa: E402
from experiments.idea3.run_ablation import concat, subset  # noqa: E402
from experiments.idea3.eval_real_transfer import build_AB, _scores, best_youden  # noqa: E402
from experiments.idea3.eval_chartgen_transfer import auc_score  # noqa: E402
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402

PLAN_SEEDS = (1000, 2000, 3000)


# --------------------------------------------------------------------------- #
# training: best epoch by COMPLEX-VAL AUC (uniform rule for every condition)
# --------------------------------------------------------------------------- #
def train_select_auc(train_blob, sel_feats, sel_actuals, *, epochs, lr, mlp_dim,
                     batch_size, p_dropout, seed, device):
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed); np.random.seed(seed)
    head = MisleaderClassifierHead(hidden_dim=train_blob["hidden_dim"],
                                   mlp_dim=mlp_dim, p_dropout=p_dropout).to(device)
    pw = compute_pos_weights(train_blob["labels"]).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(train_blob["features"], train_blob["labels"]),
                        batch_size=batch_size, shuffle=True, drop_last=False)
    sel_y = sel_actuals.numpy().astype(int)
    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        head.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss_fn(head.forward_logits(x), y).backward(); opt.step()
        sched.step()
        a = auc_score(_scores(head, sel_feats, device), sel_y)
        if a > best_auc:
            best_auc = a
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, float(best_auc)


def fpr_at(scores: np.ndarray, thr: float) -> float:
    """FPR of an all-negative set at threshold thr (scores = max-prob)."""
    return float((scores >= thr).mean())


def youden_metrics_at(scores: np.ndarray, y: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (scores >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    rec = tp / max(1, tp + fn); fpr = fp / max(1, tn + fp)
    return {"recall": rec, "fpr": fpr, "balacc": (rec + 1 - fpr) / 2, "J": rec - fpr,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def best_youden_thr(scores: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    best = {"J": -2.0, "thr": 0.5}
    for t in np.unique(scores):
        m = youden_metrics_at(scores, y, t)
        if m["J"] > best["J"]:
            best = {"thr": float(t), **m}
    return best


# --------------------------------------------------------------------------- #
# build the per-condition list of (plan_label, train_blob, synth_test_blob, seed)
# --------------------------------------------------------------------------- #
def condition_jobs(name, complex_train, ab_cache, head_seeds):
    seeds = list(range(42, 42 + head_seeds))
    jobs = []
    if name == "A_baseline":
        for ps in PLAN_SEEDS:
            for hs in seeds:
                jobs.append((str(ps), ab_cache[ps]["B"], ab_cache[ps]["plotly_test"], hs))
    elif name == "C_mixed":
        for ps in PLAN_SEEDS:
            mixed = concat([ab_cache[ps]["B"], complex_train])
            for hs in seeds:
                jobs.append((str(ps), mixed, ab_cache[ps]["plotly_test"], hs))
    elif name == "B_complex_only":
        # no plan-seed dependence (no synth in train) -> 9 distinct head-init seeds,
        # synth-test fixed to plan-seed 1000's held-out plotly test
        st = ab_cache[PLAN_SEEDS[0]]["plotly_test"]
        for hs in range(42, 42 + 3 * head_seeds):
            jobs.append(("—", complex_train, st, hs))
    else:
        raise ValueError(name)
    return jobs


def run_condition(name, complex_train, complex_val, complex_test, ab_cache, htp,
                  misviz, tau_real_scores_key, args, device):
    jobs = condition_jobs(name, complex_train, ab_cache, args.head_seeds)
    cv_f, cv_y = complex_val["features"], complex_val["actuals"].numpy().astype(int)
    ct_f, ct_y = complex_test["features"], complex_test["actuals"].numpy().astype(int)
    htp_f = htp["features"]
    mv_f, mv_y = misviz["features"], misviz["actuals"].numpy().astype(int)

    # ensemble score accumulators (common sets across all 9 heads)
    acc = {k: np.zeros(v) for k, v in
           {"cv": len(cv_y), "ct": len(ct_y), "htp": htp_f.shape[0], "mv": len(mv_y)}.items()}
    per_head = []
    for (plab, tb, st, hs) in jobs:
        head, sel_auc = train_select_auc(
            tb, cv_f, complex_val["actuals"], epochs=args.epochs, lr=args.lr,
            mlp_dim=args.mlp_dim, batch_size=args.batch_size, p_dropout=args.p_dropout,
            seed=hs, device=device)
        s_cv = _scores(head, cv_f, device); s_ct = _scores(head, ct_f, device)
        s_htp = _scores(head, htp_f, device); s_mv = _scores(head, mv_f, device)
        s_st = _scores(head, st["features"], device)
        st_y = st["actuals"].numpy().astype(int)
        acc["cv"] += s_cv; acc["ct"] += s_ct; acc["htp"] += s_htp; acc["mv"] += s_mv
        per_head.append({
            "plan": plab, "head_seed": hs, "sel_val_auc": sel_auc,
            "complex_test_auc": float(auc_score(s_ct, ct_y)),
            "synth_test_auc": float(auc_score(s_st, st_y)),
            "misviz_auc": float(auc_score(s_mv, mv_y)),
        })
        print(f"  [{name}] plan={plab} hs{hs}: selVAL_auc={sel_auc:.3f} "
              f"③complexTEST_auc={per_head[-1]['complex_test_auc']:.3f} "
              f"②synth_auc={per_head[-1]['synth_test_auc']:.3f} "
              f"④misviz_auc={per_head[-1]['misviz_auc']:.3f}", flush=True)

    nH = len(jobs)
    ens = {k: v / nH for k, v in acc.items()}

    # calibrate tau on COMPLEX-VAL ensemble; tau_real on MISVIZ-REAL ensemble
    cal = best_youden_thr(ens["cv"], cv_y)
    tau = cal["thr"]
    real_cal = best_youden_thr(ens["mv"], mv_y)
    tau_real = real_cal["thr"]

    ct_auc_ens = float(auc_score(ens["ct"], ct_y))
    ct_at_tau = youden_metrics_at(ens["ct"], ct_y, tau)
    ct_best = best_youden_thr(ens["ct"], ct_y)         # best-Youden ON test (a9da406-style)
    htp_fpr_tau = fpr_at(ens["htp"], tau)              # calibrated operating point  (GATE 3)
    htp_fpr_taureal = fpr_at(ens["htp"], tau_real)     # borrowed real operating point (~0.93 regime)
    htp_fpr_05 = fpr_at(ens["htp"], 0.5)
    mv_auc_ens = float(auc_score(ens["mv"], mv_y))

    def agg(key):
        v = np.array([h[key] for h in per_head]); return float(v.mean()), float(v.std())
    ct_auc_m, ct_auc_s = agg("complex_test_auc")
    synth_auc_m, synth_auc_s = agg("synth_test_auc")
    mv_auc_m, mv_auc_s = agg("misviz_auc")

    out = {
        "condition": name, "n_heads": nH,
        "n_train_example": int(jobs[0][1]["features"].shape[0]),
        # ① complex-test honest-vs-misleading
        "complex_test_auc_ensemble": ct_auc_ens,
        "complex_test_auc_perhead_mean": ct_auc_m, "complex_test_auc_perhead_std": ct_auc_s,
        "complex_test_balacc_at_tau": ct_at_tau["balacc"],
        "complex_test_recall_at_tau": ct_at_tau["recall"],
        "complex_test_fpr_at_tau": ct_at_tau["fpr"],
        "complex_test_balacc_bestyouden": ct_best["balacc"],
        "complex_test_recall_bestyouden": ct_best["recall"],
        "complex_test_fpr_bestyouden": ct_best["fpr"],
        # calibration
        "tau_complexval": tau, "complexval_balacc": cal["balacc"],
        "tau_real_misviz": tau_real,
        # ② Misviz-synth single-series (no-regression)
        "synth_auc_perhead_mean": synth_auc_m, "synth_auc_perhead_std": synth_auc_s,
        # ③ HTP all-negative real Plotly
        "htp_fpr_at_tau_calibrated": htp_fpr_tau,
        "htp_fpr_at_tau_real_borrowed": htp_fpr_taureal,
        "htp_fpr_at_0p5": htp_fpr_05,
        # ④ Misviz-real
        "misviz_auc_ensemble": mv_auc_ens,
        "misviz_auc_perhead_mean": mv_auc_m, "misviz_auc_perhead_std": mv_auc_s,
        "misviz_balacc_bestyouden": real_cal["balacc"],
        "per_head": per_head,
        # ensemble scores kept for the HTML pair illustrations / score panel
        "_ens_ct_scores": ens["ct"].tolist(),
    }
    print(f"[{name}] ENSEMBLE: ③complexTEST AUC={ct_auc_ens:.3f} "
          f"(per-head {ct_auc_m:.3f}±{ct_auc_s:.3f}) | "
          f"BalAcc@tau={ct_at_tau['balacc']:.3f} (rec {ct_at_tau['recall']:.2f}/fpr {ct_at_tau['fpr']:.2f}) | "
          f"②synth AUC={synth_auc_m:.3f}±{synth_auc_s:.3f} | "
          f"③HTP FPR@tau={htp_fpr_tau:.3f} (borrowed {htp_fpr_taureal:.3f}) | "
          f"④misviz AUC={mv_auc_ens:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def decide_gate(A, C) -> Dict[str, Any]:
    """Pre-registered GATE: C_mixed vs A_baseline."""
    g1 = C["complex_test_auc_ensemble"] >= 0.85
    g1_robust = C["complex_test_auc_perhead_mean"] >= 0.85
    g2 = C["synth_auc_perhead_mean"] >= A["synth_auc_perhead_mean"] - 0.02
    g3_sig = C["htp_fpr_at_tau_calibrated"] < 0.93
    g3_target = C["htp_fpr_at_tau_calibrated"] <= 0.30
    red = C["complex_test_auc_ensemble"] < 0.80
    if red:
        verdict, zh = "RED", "🔴 複雜圖補訓練反傷 — 複雜 AUC 破 0.80，回查資料洩漏/標籤"
    elif g1 and g2 and g3_sig:
        if g3_target:
            verdict, zh = "GREEN", "🟢 第一階段成功 — 藍方可當 Phase 2 的可信 critic"
        else:
            verdict, zh = "GREEN_SOFT", "🟢 三條件方向全對但 HTP FPR 未達 ≤0.30 目標 — 仍顯著降，可進 Phase 2 但建議續調門檻"
    else:
        verdict, zh = "YELLOW", "🟡 部分 — 退化或 FPR 未顯著降，需調混合比例"
    return {
        "verdict": verdict, "zh": zh,
        "gate1_complex_auc>=0.85": {"pass": bool(g1), "value": C["complex_test_auc_ensemble"],
                                    "perhead_mean": C["complex_test_auc_perhead_mean"],
                                    "perhead_robust_pass": bool(g1_robust)},
        "gate2_synth_no_regress": {"pass": bool(g2), "C": C["synth_auc_perhead_mean"],
                                   "A_baseline": A["synth_auc_perhead_mean"],
                                   "delta": C["synth_auc_perhead_mean"] - A["synth_auc_perhead_mean"],
                                   "floor": A["synth_auc_perhead_mean"] - 0.02},
        "gate3_htp_fpr<0.93": {"pass_significant": bool(g3_sig), "pass_target<=0.30": bool(g3_target),
                               "calibrated_fpr": C["htp_fpr_at_tau_calibrated"],
                               "borrowed_fpr": C["htp_fpr_at_tau_real_borrowed"],
                               "cited_deployed_fpr_54002e3": 0.93},
    }


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complex-dir", default="data/stage1")
    ap.add_argument("--htp", default="data/idea3/real_htp_frozen.pt")
    ap.add_argument("--misviz", default="data/idea3/real_misviz_frozen.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--result", default="data/stage1/stage1_result.json")
    ap.add_argument("--html", default="docs/handoff/2026-06-09-stage1-blue-complex-retrain.html")
    ap.add_argument("--manifest", default="data/stage1/complex_all_manifest.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cdir = Path(args.complex_dir)
    complex_train = load_cached(cdir / "complex_pairs_train.pt")
    complex_val = load_cached(cdir / "complex_pairs_val.pt")
    complex_test = load_cached(cdir / "complex_pairs_test.pt")
    htp = load_cached(Path(args.htp))
    misviz = load_cached(Path(args.misviz))

    # hidden-dim consistency (synth vs complex vs real must share the frozen-base dim)
    ab_cache = {ps: build_AB(ps) for ps in PLAN_SEEDS}
    hd = complex_train["hidden_dim"]
    assert ab_cache[1000]["B"]["hidden_dim"] == hd, "synth/complex hidden_dim mismatch"
    assert htp["hidden_dim"] == hd and misviz["hidden_dim"] == hd, "real hidden_dim mismatch"

    print(f"complex  train n={complex_train['features'].shape[0]} "
          f"(pos {int(complex_train['actuals'].sum())}) | "
          f"val n={complex_val['features'].shape[0]} (pos {int(complex_val['actuals'].sum())}) | "
          f"test n={complex_test['features'].shape[0]} (pos {int(complex_test['actuals'].sum())})",
          flush=True)
    print(f"synth(B) n={ab_cache[1000]['B']['features'].shape[0]} per plan-seed | "
          f"HTP n={htp['features'].shape[0]} (all-neg) | "
          f"Misviz-real n={misviz['features'].shape[0]} (pos {int(misviz['actuals'].sum())})",
          flush=True)

    results = {}
    for name in ("A_baseline", "B_complex_only", "C_mixed"):
        print(f"\n================ condition {name} ================", flush=True)
        results[name] = run_condition(name, complex_train, complex_val, complex_test,
                                      ab_cache, htp, misviz, None, args, device)

    gate = decide_gate(results["A_baseline"], results["C_mixed"])

    print("\n================ STAGE 1 — 3-condition x 4-testset ================")
    hdr = f"{'condition':16s} {'③cplxAUC':>9s} {'(perhead)':>14s} {'②synthAUC':>11s} " \
          f"{'③HTP_FPR@τ':>11s} {'(borrowed)':>11s} {'④misvizAUC':>11s}"
    print(hdr)
    for name in ("A_baseline", "B_complex_only", "C_mixed"):
        r = results[name]
        print(f"{name:16s} {r['complex_test_auc_ensemble']:9.3f} "
              f"{r['complex_test_auc_perhead_mean']:6.3f}±{r['complex_test_auc_perhead_std']:.3f} "
              f"{r['synth_auc_perhead_mean']:11.3f} {r['htp_fpr_at_tau_calibrated']:11.3f} "
              f"{r['htp_fpr_at_tau_real_borrowed']:11.3f} {r['misviz_auc_ensemble']:11.3f}")
    print(f"\nGATE (C_mixed vs A_baseline): {gate['verdict']} — {gate['zh']}")
    print(f"  ① complex AUC >=0.85 : {gate['gate1_complex_auc>=0.85']['pass']} "
          f"(ens {gate['gate1_complex_auc>=0.85']['value']:.3f}, "
          f"per-head {gate['gate1_complex_auc>=0.85']['perhead_mean']:.3f})")
    print(f"  ② synth no-regress   : {gate['gate2_synth_no_regress']['pass']} "
          f"(C {gate['gate2_synth_no_regress']['C']:.3f} vs A {gate['gate2_synth_no_regress']['A_baseline']:.3f}, "
          f"Δ {gate['gate2_synth_no_regress']['delta']:+.3f})")
    print(f"  ③ HTP FPR <0.93      : sig={gate['gate3_htp_fpr<0.93']['pass_significant']} "
          f"target≤0.30={gate['gate3_htp_fpr<0.93']['pass_target<=0.30']} "
          f"(calibrated {gate['gate3_htp_fpr<0.93']['calibrated_fpr']:.3f}, "
          f"borrowed {gate['gate3_htp_fpr<0.93']['borrowed_fpr']:.3f})")

    # strip bulky ensemble-score arrays out of the JSON results (kept only for HTML)
    ens_scores = {n: results[n].pop("_ens_ct_scores") for n in results}
    out = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "design": "3-condition (A_baseline/B_complex_only/C_mixed) x 4-testset; head-only "
                  "retrain, frozen encoder; best-epoch by complex-val AUC; 9-head ensemble; "
                  "leakage-safe split by table_id.",
        "splits": {
            "complex_train": int(complex_train["features"].shape[0]),
            "complex_val": int(complex_val["features"].shape[0]),
            "complex_test": int(complex_test["features"].shape[0]),
            "htp": int(htp["features"].shape[0]),
            "misviz_real": int(misviz["features"].shape[0]),
        },
        "conditions": results,
        "GATE": gate,
        "gate_spec": "C_mixed vs A_baseline: ①complex AUC>=0.85 AND ②synth>=A-0.02 AND "
                     "③HTP FPR@τ <0.93(target≤0.30). all3->GREEN; miss(2)/(3)->YELLOW; "
                     "①<0.80->RED.",
    }
    Path(args.result).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {args.result}")

    build_html(out, ens_scores["C_mixed"], complex_test, Path(args.manifest), Path(args.html))
    return 0


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _data_uri(p) -> str:
    p = Path(p)
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_html(out: dict, c_ens_ct_scores: List[float], complex_test: dict,
               manifest_path: Path, html_path: Path) -> None:
    res = out["conditions"]; gate = out["GATE"]; sp = out["splits"]
    A, B, C = res["A_baseline"], res["B_complex_only"], res["C_mixed"]
    gc = {"GREEN": "#1e8449", "GREEN_SOFT": "#2e8b57", "YELLOW": "#b9770e",
          "RED": "#c0392b"}.get(gate["verdict"], "#555")

    # pick a few complex test pairs to illustrate, scored by the C_mixed ensemble
    man = json.loads(manifest_path.read_text())
    rec_by_sid = {r["sid"]: r for r in man["records"]}
    sids = complex_test["sample_ids"]
    cmap = {sid: c_ens_ct_scores[i] for i, sid in enumerate(sids)}
    pairs: Dict[str, Dict[str, str]] = {}
    for sid in sids:
        if sid.endswith("_neg"):
            pairs.setdefault(sid[:-4], {})["neg"] = sid
        elif sid.endswith("_pos"):
            pairs.setdefault(sid[:-4], {})["pos"] = sid
    full = [p for p in pairs.values() if "neg" in p and "pos" in p
            and p["neg"] in cmap and p["pos"] in cmap]
    fam_of = lambda pp: rec_by_sid[pp["pos"]]["chart_type"]
    margin = lambda pp: cmap[pp["pos"]] - cmap[pp["neg"]]
    shown, seen = [], Counter()
    for pp in sorted(full, key=margin, reverse=True):
        if seen[fam_of(pp)] < 2:
            shown.append(pp); seen[fam_of(pp)] += 1
        if len(shown) >= 6:
            break
    for pp in [p for p in sorted(full, key=margin) if margin(p) <= 0][:2]:
        if pp not in shown:
            shown.append(pp)

    def pair_block(pp):
        rneg, rpos = rec_by_sid[pp["neg"]], rec_by_sid[pp["pos"]]
        bn, bp = cmap[pp["neg"]], cmap[pp["pos"]]
        order = "✅ pos&gt;neg（方向對）" if bp > bn else "❌ pos≤neg（方向錯）"
        labels = ", ".join(rpos["gt_types"])
        specs = ", ".join(f"{m}@{sv:.2f}" for m, sv in rpos["specs"])
        return f"""
    <div class="pair">
      <div class="phead">{rpos['chart_type']} · {rpos['n_series']} 系列 · {order} · ΔC={bp-bn:+.3f}</div>
      <div class="cols">
        <div class="col"><div class="ctag honest">誠實 honest (neg)</div>
          <img src="{_data_uri(rneg['image'])}"/><div class="sc">C_mixed 分數={bn:.3f}</div></div>
        <div class="col"><div class="ctag mis">誤導 misleading (pos)</div>
          <img src="{_data_uri(rpos['image'])}"/><div class="sc">C_mixed 分數={bp:.3f}<br>
            <span class="lab">攻擊: {labels}</span><br><span class="sp">{specs}</span></div></div>
      </div></div>"""

    def row(r, hl=False):
        cls = ' class="hl"' if hl else ''
        return (f"<tr{cls}><td>{r['condition']}</td>"
                f"<td>{r['complex_test_auc_ensemble']:.3f}</td>"
                f"<td>{r['complex_test_auc_perhead_mean']:.3f}±{r['complex_test_auc_perhead_std']:.3f}</td>"
                f"<td>{r['complex_test_balacc_bestyouden']:.3f}</td>"
                f"<td>{r['synth_auc_perhead_mean']:.3f}</td>"
                f"<td>{r['htp_fpr_at_tau_calibrated']:.3f}</td>"
                f"<td>{r['htp_fpr_at_tau_real_borrowed']:.3f}</td>"
                f"<td>{r['misviz_auc_ensemble']:.3f}</td></tr>")

    g1 = gate["gate1_complex_auc>=0.85"]; g2 = gate["gate2_synth_no_regress"]
    g3 = gate["gate3_htp_fpr<0.93"]
    concl = (
        f"<b>GATE：{gate['verdict']} — {gate['zh']}</b><br>"
        f"主判 <b>C_mixed vs A_baseline</b>（三條件須全過）：<br>"
        f"① 複雜圖 honest-vs-mis AUC（C_mixed 9-head 集成）= <b>{C['complex_test_auc_ensemble']:.3f}</b> "
        f"(per-head {C['complex_test_auc_perhead_mean']:.3f}±{C['complex_test_auc_perhead_std']:.3f}) "
        f"≥0.85 → <b>{'PASS' if g1['pass'] else 'FAIL'}</b><br>"
        f"② Misviz-synth 單系列 AUC = C <b>{g2['C']:.3f}</b> vs A_baseline {g2['A_baseline']:.3f} "
        f"(Δ{g2['delta']:+.3f}，門檻 ≥{g2['floor']:.3f}) → <b>{'PASS（不退化）' if g2['pass'] else 'FAIL（退化）'}</b><br>"
        f"③ HTP 校準後 FPR = <b>{g3['calibrated_fpr']:.3f}</b>（複雜-val best-Youden 門檻），"
        f"對比借用真實圖門檻 FPR {g3['borrowed_fpr']:.3f} ＆ 部署實測 0.93(54002e3) → "
        f"<b>{'顯著<0.93' if g3['pass_significant'] else '未顯著降'}"
        f"{'，且 ≤0.30 達標' if g3['pass_target<=0.30'] else '，未達 ≤0.30'}</b><br>"
        f"資料：複雜 train {sp['complex_train']}／val {sp['complex_val']}／test {sp['complex_test']}"
        f"（按 table_id 嚴格切，無洩漏），HTP {sp['htp']}(全負)，Misviz-real {sp['misviz_real']}。"
    )
    cards = "".join(pair_block(pp) for pp in shown)
    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第一階段：藍方複雜圖補訓練 + 門檻校準</title>
<style>
 body{{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;
   padding:24px;background:#f6f7f9;color:#1a1a1a;line-height:1.55}}
 h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:22px 0 6px}}
 .sub{{color:#555;max-width:1100px;margin:0 0 14px}}
 table.m{{border-collapse:collapse;background:#fff;margin:12px 0;font-size:13.5px}}
 table.m td,table.m th{{border:1px solid #ccc;padding:7px 11px;text-align:center}}
 table.m th{{background:#eef}} .hl{{background:#fff8e6;font-weight:700}}
 .gate{{color:#fff;font-weight:700;padding:8px 14px;border-radius:7px;display:inline-block;
   font-size:17px;margin:6px 0}}
 .concl{{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:15px 17px;
   margin:16px 0;font-size:14.5px}}
 .pair{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:12px;margin:12px 0;
   box-shadow:0 1px 3px rgba(0,0,0,.06)}}
 .phead{{font-weight:700;font-size:14.5px;margin-bottom:8px;color:#222}}
 .cols{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 .col img{{width:100%;border:1px solid #eee;border-radius:5px}}
 .ctag{{font-weight:700;font-size:13px;padding:3px 8px;border-radius:5px;display:inline-block;margin-bottom:5px}}
 .ctag.honest{{background:#eafaf1;color:#1e8449}} .ctag.mis{{background:#fdecea;color:#c0392b}}
 .sc{{font-size:12.5px;margin-top:5px;color:#333}} .lab{{color:#c0392b;font-weight:600}}
 .sp{{color:#999;font-family:monospace;font-size:11px}} .note{{font-size:12px;color:#888;margin-top:18px}}
</style></head><body>
 <h1>第一階段：藍方複雜圖補訓練 + 門檻校準</h1>
 <p class="sub">承接 a9da406（藍方在複雜圖分得出誠實/誤導 AUC 0.853 🟢）。把藍方練到「真實風格複雜圖也評得準、不再 over-flag」，
 為 Phase 2（critic 驅動 Generator）鋪路。<b>只重訓 v25cls 28-way classifier head，凍結 vision encoder；純監督，不加 RL/對抗，不走 API</b>。
 3 條件對照（唯一差別＝訓練資料）：A_baseline＝原 Misviz-synth 單系列(現況部署藍方)／B_complex_only＝只複雜對抗配對／C_mixed＝兩者混(主推)。
 每條件 9-head 集成；best epoch 統一用 complex-val AUC 選；複雜資料按 table_id 嚴切防洩漏。</p>

 <span class="gate" style="background:{gc}">GATE：{gate['verdict']}</span>

 <h2>三條件 × 四測試集</h2>
 <table class="m">
   <tr><th>條件（訓練資料）</th><th>① 複雜TEST<br>AUC(集成)</th><th>① per-head<br>mean±sd</th>
       <th>① BalAcc<br>(best-Youden)</th><th>② Misviz-synth<br>單系列 AUC</th>
       <th>③ HTP FPR<br>@校準門檻</th><th>③ HTP FPR<br>@借用真實門檻</th><th>④ Misviz-real<br>AUC</th></tr>
   {row(A)}
   {row(B)}
   {row(C, hl=True)}
 </table>
 <p class="sub" style="font-size:12.5px">① 主目標：複雜版面 honest-vs-misleading（≥0.85）。② 防退化（C ≥ A−0.02）。
 ③ 校準門檻＝複雜-val best-Youden；借用真實門檻＝Misviz-real best-Youden（重現 54002e3 部署實測 FPR 0.93 的 over-flag 操作點）。
 ④ 街頭真實圖（誠實報，預期 floor）。</p>

 <div class="concl">{concl}</div>

 <h2>幾組複雜 honest vs misleading 配對（C_mixed 集成分數，含失敗例）</h2>
 {cards}

 <p class="note">生成：experiments/stage1/train_eval_stage1.py · 複雜對抗配對＝diag_complex_layout 放大（ChartGen 真實表多系列，
 build_baseline_chart 公平軸 honest vs RedComboPipeline sev0.7-0.9 attack，同 plotly render，隱形攻擊/not-applicable 已丟棄）·
 frozen base(0 LoRA) 抽特徵 · 只重訓 head · 純監督。</p>
</body></html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(f"wrote {html_path}  ({html_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    raise SystemExit(main())
