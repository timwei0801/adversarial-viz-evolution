"""idea3 STEP 3 — renderer-shift go/no-go ablation.

Trains the v25cls Blue head on different RENDERER mixes of an identical sample
plan and evaluates every head on the held-out PLOTLY test set. The plan is
renderer-agnostic (built by build_renderer_features.py), so a matplotlib vs
plotly difference is purely the renderer.

Conditions (all evaluated on plotly_test; mpl_test reported for sanity):
  A_mpl          train on matplotlib renders only            (size N)   -- baseline
  P_plotly       train on plotly renders only                (size N)   -- pure plotly
  B_mix_matched  train on N/2 matplotlib + N/2 plotly         (size N)   -- size-matched mix
  B_mix_full     train on matplotlib + plotly (all)           (size 2N)  -- literal "mpl+plotly", 2x data

GATE 3 (go/no-go): does adding plotly to Blue's training distribution raise
plotly-test BalAcc over the matplotlib-only baseline? The size-matched
condition (B_mix_matched / P_plotly vs A_mpl, all size N) is the clean test —
B_mix_full is confounded by 2x data and reported only for completeness.

Each condition is trained over several head-init seeds (cheap on cached
features) and the mean +/- std plotly-test BalAcc is reported, so the verdict
is not a single-seed fluke.

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/run_ablation.py \
      --feat-prefix data/idea3/feat --epochs 30 --head-seeds 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.v25cls_train_head import (  # noqa: E402
    compute_pos_weights, evaluate_head, load_cached,
)
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402


def filter_out_types(blob: dict, exclude: list[str]) -> dict:
    """Drop samples whose gt_types intersect `exclude` (robustness check: e.g.
    remove non_linear_scale whose plotly log-render was buggy pre-fix). Keeps all
    aligned arrays in sync."""
    if not exclude:
        return blob
    ex = set(exclude)
    keep = [i for i, gts in enumerate(blob["gt_types"]) if not (ex & set(gts))]
    idx = torch.tensor(keep)
    return {
        "features": blob["features"][idx],
        "labels": blob["labels"][idx],
        "actuals": blob["actuals"][idx],
        "sample_ids": [blob["sample_ids"][i] for i in keep],
        "gt_types": [blob["gt_types"][i] for i in keep],
        "hidden_dim": blob["hidden_dim"],
    }


def concat(blobs: list[dict]) -> dict:
    return {
        "features": torch.cat([b["features"] for b in blobs], dim=0),
        "labels": torch.cat([b["labels"] for b in blobs], dim=0),
        "actuals": torch.cat([b["actuals"] for b in blobs], dim=0),
        "hidden_dim": blobs[0]["hidden_dim"],
    }


def subset(blob: dict, idx: np.ndarray) -> dict:
    idx_t = torch.from_numpy(idx)
    return {
        "features": blob["features"][idx_t],
        "labels": blob["labels"][idx_t],
        "actuals": blob["actuals"][idx_t],
        "hidden_dim": blob["hidden_dim"],
    }


def train_one(train_blob, eval_blob, *, epochs, lr, mlp_dim, batch_size,
              p_dropout, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = MisleaderClassifierHead(hidden_dim=train_blob["hidden_dim"],
                                   mlp_dim=mlp_dim, p_dropout=p_dropout).to(device)
    pos_weight = compute_pos_weights(train_blob["labels"]).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(train_blob["features"], train_blob["labels"]),
                        batch_size=batch_size, shuffle=True, drop_last=False)
    best = {"balacc": -1.0}
    last = None
    for _ in range(epochs):
        head.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(head.forward_logits(x), y)
            loss.backward()
            opt.step()
        sched.step()
        m = evaluate_head(head, eval_blob["features"], eval_blob["labels"],
                          eval_blob["actuals"], device)
        if m["balacc"] > best["balacc"]:
            best = m
        last = m
    best["final_balacc"] = last["balacc"]  # less selection-optimistic readout
    return best


def run_condition(name, train_blob, plotly_test, mpl_test, args, device):
    seeds = list(range(42, 42 + args.head_seeds))
    pl, pl_final, mp = [], [], []
    detail = []
    for s in seeds:
        bp = train_one(train_blob, plotly_test, epochs=args.epochs, lr=args.lr,
                       mlp_dim=args.mlp_dim, batch_size=args.batch_size,
                       p_dropout=args.p_dropout, seed=s, device=device)
        bm = train_one(train_blob, mpl_test, epochs=args.epochs, lr=args.lr,
                       mlp_dim=args.mlp_dim, batch_size=args.batch_size,
                       p_dropout=args.p_dropout, seed=s, device=device)
        pl.append(bp["balacc"]); pl_final.append(bp["final_balacc"]); mp.append(bm["balacc"])
        detail.append({"seed": s,
                       "plotly_balacc": bp["balacc"], "plotly_final_balacc": bp["final_balacc"],
                       "plotly_J": bp["youden_j"],
                       "plotly_recall": bp["recall"], "plotly_fpr": bp["fpr"],
                       "plotly_mid_frac": bp["max_score_middle_frac"],
                       "mpl_balacc": bm["balacc"]})
    return {
        "condition": name,
        "n_train": int(train_blob["features"].shape[0]),
        "plotly_test_balacc_mean": float(np.mean(pl)),
        "plotly_test_balacc_std": float(np.std(pl)),
        "plotly_test_balacc_final_mean": float(np.mean(pl_final)),
        "mpl_test_balacc_mean": float(np.mean(mp)),
        "plotly_test_balacc_seeds": pl,
        "mid_frac_mean": float(np.mean([d["plotly_mid_frac"] for d in detail])),
        "detail": detail,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-prefix", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--plan-seed", type=int, default=1000)
    ap.add_argument("--exclude-types", nargs="*", default=[],
                    help="drop samples whose gt_types include these (robustness)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = Path(args.feat_prefix)
    mpl_train = filter_out_types(load_cached(Path(f"{p}_matplotlib_train.pt")), args.exclude_types)
    plotly_train = filter_out_types(load_cached(Path(f"{p}_plotly_train.pt")), args.exclude_types)
    plotly_test = filter_out_types(load_cached(Path(f"{p}_plotly_test.pt")), args.exclude_types)
    mpl_test = filter_out_types(load_cached(Path(f"{p}_matplotlib_test.pt")), args.exclude_types)
    if args.exclude_types:
        print(f"EXCLUDED types {args.exclude_types}: train {mpl_train['features'].shape[0]}, "
              f"test {plotly_test['features'].shape[0]} samples remain", flush=True)
    for nm, b in (("mpl_train", mpl_train), ("plotly_train", plotly_train),
                  ("plotly_test", plotly_test), ("mpl_test", mpl_test)):
        print(f"{nm:12s} n={b['features'].shape[0]:4d} "
              f"pos={int(b['actuals'].sum()):4d}", flush=True)

    # size-matched mix: N/2 mpl + N/2 plotly == N total (matches A_mpl size)
    n = mpl_train["features"].shape[0]
    rng = np.random.default_rng(args.plan_seed)
    half = n // 2
    mpl_idx = rng.choice(n, size=half, replace=False)
    pl_idx = rng.choice(plotly_train["features"].shape[0], size=n - half, replace=False)
    b_matched = concat([subset(mpl_train, mpl_idx), subset(plotly_train, pl_idx)])

    conditions = {
        "A_mpl": mpl_train,
        "P_plotly": plotly_train,
        "B_mix_matched": b_matched,
        "B_mix_full": concat([mpl_train, plotly_train]),
    }

    results = []
    for name, blob in conditions.items():
        r = run_condition(name, blob, plotly_test, mpl_test, args, device)
        results.append(r)
        print(f"\n[{name}] n_train={r['n_train']} "
              f"plotly_test_BalAcc={r['plotly_test_balacc_mean']:.4f}"
              f"±{r['plotly_test_balacc_std']:.4f}  "
              f"mpl_test_BalAcc={r['mpl_test_balacc_mean']:.4f}", flush=True)

    base = next(r for r in results if r["condition"] == "A_mpl")
    print("\n================ GATE 3 — renderer-shift go/no-go ================")
    print(f"{'condition':16s} {'n_train':>7s} {'plotly_BalAcc(best)':>20s} "
          f"{'Δ vs A':>8s} {'plotly_BalAcc(final)':>20s} {'mid_frac':>9s}")
    for r in results:
        d = r["plotly_test_balacc_mean"] - base["plotly_test_balacc_mean"]
        df = r["plotly_test_balacc_final_mean"] - base["plotly_test_balacc_final_mean"]
        print(f"{r['condition']:16s} {r['n_train']:7d} "
              f"{r['plotly_test_balacc_mean']:.4f}±{r['plotly_test_balacc_std']:.4f}     "
              f"{d:+.4f}   {r['plotly_test_balacc_final_mean']:.4f} ({df:+.4f})   "
              f"{r['mid_frac_mean']:.3f}")
    matched = next(r for r in results if r["condition"] == "B_mix_matched")
    plotly_only = next(r for r in results if r["condition"] == "P_plotly")
    d_matched = matched["plotly_test_balacc_mean"] - base["plotly_test_balacc_mean"]
    d_plonly = plotly_only["plotly_test_balacc_mean"] - base["plotly_test_balacc_mean"]
    print(f"\nsize-matched mix Δ = {d_matched:+.4f}   plotly-only Δ = {d_plonly:+.4f}")
    print("GATE 3 (size-matched renderer match helps): "
          f"{'GO' if d_matched > 0.02 or d_plonly > 0.02 else 'NO-GO / NULL'}")

    out = Path(args.out) if args.out else Path(f"{p}_ablation_result.json")
    out.write_text(json.dumps({"args": vars(args), "results": results}, indent=2, default=str))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
