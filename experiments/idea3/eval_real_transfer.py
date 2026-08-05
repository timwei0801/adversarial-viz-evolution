"""idea3 real-image transfer eval (Layers 1-3).

Question: matplotlib-only Blue head (A) vs plotly-containing Blue head (B) — on
REAL images, which is better? = how much of the synthetic +6.9pp renderer-shift
transfers to real charts.

A/B are v25cls CLASSIFIER HEADS (not vision-LoRA agents): A trained on
matplotlib-render features, B on a size-matched matplotlib+plotly mix. Rebuilt
here with run_ablation's recipe + GATE-3 plan/seeds, best-epoch-selected on the
synthetic plotly test (identical to GATE 3), then scored on the SAME real
frozen-base features by both heads.

  Layer 1 (MAIN)   Misviz-real (mixed-renderer real, 1425 pos / 597 neg):
                   best-Youden BalAcc, Delta = B - A, 3 plan-seeds mean+/-sd + direction.
  Layer 2 (CTRL)   synthetic plotly test: B - A (the known +6.9pp), same metric.
  Layer 3 (FPR)    HTP (real Plotly, all-negative): FPR of A vs B at each head's
                   Misviz-real best-Youden operating point.

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/eval_real_transfer.py \
      --real data/idea3/real_misviz_frozen.pt --htp data/idea3/real_htp_frozen.pt \
      --epochs 30 --head-seeds 3
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.v25cls_train_head import compute_pos_weights, evaluate_head, load_cached  # noqa: E402
from experiments.idea3.run_ablation import concat, subset  # noqa: E402
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402

SEED_PREFIX = {1000: "data/idea3/feat_pilot", 2000: "data/idea3/feat_s2000",
               3000: "data/idea3/feat_s3000"}


def _scores(head, feats, device):
    head.eval()
    with torch.no_grad():
        p = torch.sigmoid(head.forward_logits(feats.to(device))).cpu()
    return p.max(dim=1).values.numpy()


def best_youden(head, feats, actuals, device):
    """Sweep threshold on max-prob, pick best Youden J, return BalAcc at it."""
    s = _scores(head, feats, device)
    y = actuals.numpy().astype(int)
    best = {"J": -2.0}
    for t in np.unique(s):
        pred = (s >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        rec = tp / max(1, tp + fn); fpr = fp / max(1, tn + fp)
        J = rec - fpr
        if J > best["J"]:
            best = {"J": J, "thr": float(t), "balacc": (rec + 1 - fpr) / 2,
                    "recall": rec, "fpr": fpr}
    return best


def fpr_at(head, feats, device, thr):
    s = _scores(head, feats, device)  # all-negative set
    return float((s >= thr).mean())


def train_select(train_blob, select_blob, *, epochs, lr, mlp_dim, batch_size,
                 p_dropout, seed, device):
    """Train head; keep weights at the epoch maximizing select-set BalAcc@0.5
    (identical selection rule to GATE 3 run_ablation.train_one)."""
    torch.manual_seed(seed); np.random.seed(seed)
    from torch.utils.data import DataLoader, TensorDataset
    head = MisleaderClassifierHead(hidden_dim=train_blob["hidden_dim"],
                                   mlp_dim=mlp_dim, p_dropout=p_dropout).to(device)
    pw = compute_pos_weights(train_blob["labels"]).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(train_blob["features"], train_blob["labels"]),
                        batch_size=batch_size, shuffle=True)
    best_bal, best_state = -1.0, None
    for _ in range(epochs):
        head.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss_fn(head.forward_logits(x), y).backward(); opt.step()
        sched.step()
        m = evaluate_head(head, select_blob["features"], select_blob["labels"],
                          select_blob["actuals"], device)
        if m["balacc"] > best_bal:
            best_bal = m["balacc"]
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head


def build_AB(plan_seed):
    """A = mpl_train; B = size-matched N/2 mpl + N/2 plotly (== run_ablation)."""
    p = SEED_PREFIX[plan_seed]
    mpl = load_cached(Path(f"{p}_matplotlib_train.pt"))
    ply = load_cached(Path(f"{p}_plotly_train.pt"))
    sel = load_cached(Path(f"{p}_plotly_test.pt"))   # selection set (GATE 3)
    n = mpl["features"].shape[0]; half = n // 2
    rng = np.random.default_rng(plan_seed)
    mi = rng.choice(n, size=half, replace=False)
    pi = rng.choice(ply["features"].shape[0], size=n - half, replace=False)
    B = concat([subset(mpl, mi), subset(ply, pi)])
    return {"A": mpl, "B": B, "sel": sel, "plotly_test": sel}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--htp", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--out", default="data/idea3/real_transfer_result.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real = load_cached(Path(args.real))
    htp = load_cached(Path(args.htp))
    print(f"real Misviz n={real['features'].shape[0]} pos={int(real['actuals'].sum())} "
          f"neg={int((real['actuals']==0).sum())}", flush=True)
    print(f"HTP  n={htp['features'].shape[0]} (all-neg)", flush=True)

    rows = []
    for ps in (1000, 2000, 3000):
        ab = build_AB(ps)
        for hs in range(42, 42 + args.head_seeds):
            kw = dict(epochs=args.epochs, lr=args.lr, mlp_dim=args.mlp_dim,
                      batch_size=args.batch_size, p_dropout=args.p_dropout,
                      seed=hs, device=device)
            hA = train_select(ab["A"], ab["sel"], **kw)
            hB = train_select(ab["B"], ab["sel"], **kw)
            # Layer 1 (real) + Layer 2 (synth control), best-Youden BalAcc
            rA = best_youden(hA, real["features"], real["actuals"], device)
            rB = best_youden(hB, real["features"], real["actuals"], device)
            cA = best_youden(hA, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            cB = best_youden(hB, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            # Layer 3 (HTP FPR) at each head's real-Youden operating point
            fA = fpr_at(hA, htp["features"], device, rA["thr"])
            fB = fpr_at(hB, htp["features"], device, rB["thr"])
            rows.append({"plan_seed": ps, "head_seed": hs,
                         "real_A": rA["balacc"], "real_B": rB["balacc"],
                         "real_dBalAcc": rB["balacc"] - rA["balacc"],
                         "real_A_J": rA["J"], "real_B_J": rB["J"],
                         "synth_A": cA["balacc"], "synth_B": cB["balacc"],
                         "synth_dBalAcc": cB["balacc"] - cA["balacc"],
                         "htp_fpr_A": fA, "htp_fpr_B": fB, "htp_dFPR": fB - fA})
            print(f"  ps{ps} hs{hs}: real A={rA['balacc']:.4f} B={rB['balacc']:.4f} "
                  f"d={rB['balacc']-rA['balacc']:+.4f} | synth d={cB['balacc']-cA['balacc']:+.4f} "
                  f"| htp FPR A={fA:.3f} B={fB:.3f}", flush=True)

    def agg(key):
        v = np.array([r[key] for r in rows]); return float(v.mean()), float(v.std())
    real_d_m, real_d_s = agg("real_dBalAcc")
    synth_d_m, synth_d_s = agg("synth_dBalAcc")
    htp_d_m, htp_d_s = agg("htp_dFPR")
    same_dir = sum(1 for r in rows if r["real_dBalAcc"] > 0)
    summary = {
        "n_runs": len(rows),
        "real_dBalAcc_mean": real_d_m, "real_dBalAcc_std": real_d_s,
        "real_A_mean": agg("real_A")[0], "real_B_mean": agg("real_B")[0],
        "synth_dBalAcc_mean": synth_d_m, "synth_dBalAcc_std": synth_d_s,
        "htp_dFPR_mean": htp_d_m, "htp_fpr_A_mean": agg("htp_fpr_A")[0],
        "htp_fpr_B_mean": agg("htp_fpr_B")[0],
        "real_positive_dir": f"{same_dir}/{len(rows)}",
        "transfer_fraction": (real_d_m / synth_d_m) if synth_d_m else None,
    }
    # per-plan-seed direction (3/3 robustness)
    by_ps = {}
    for ps in (1000, 2000, 3000):
        sub = [r["real_dBalAcc"] for r in rows if r["plan_seed"] == ps]
        by_ps[ps] = float(np.mean(sub))
    summary["per_plan_seed_real_dBalAcc"] = by_ps
    summary["plan_seed_dir"] = f"{sum(1 for v in by_ps.values() if v>0)}/3"

    print("\n================ REAL-IMAGE TRANSFER ================")
    print(f"Misviz-real  A={summary['real_A_mean']:.4f}  B={summary['real_B_mean']:.4f}  "
          f"dBalAcc = {real_d_m:+.4f} +/- {real_d_s:.4f}  dir {summary['real_positive_dir']} "
          f"(plan-seed {summary['plan_seed_dir']})")
    print(f"synth CTRL   dBalAcc = {synth_d_m:+.4f} +/- {synth_d_s:.4f}")
    print(f"transfer     real/synth = {summary['transfer_fraction']:.2f}" if synth_d_m else "n/a")
    print(f"HTP FPR      A={summary['htp_fpr_A_mean']:.3f}  B={summary['htp_fpr_B_mean']:.3f}  "
          f"dFPR = {htp_d_m:+.4f}")
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows,
                                          "per_plan_seed": by_ps}, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
