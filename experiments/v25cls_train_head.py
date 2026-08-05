"""V25-B2 Step 1c — train classifier head on cached features.

Loads pre-extracted vision features (from ``v25cls_extract_features.py``)
and trains the multi-label sigmoid head with BCEWithLogitsLoss. Vision
encoder is NOT loaded here — features are already cached. So this script
is fast (minutes per epoch).

Reports per-epoch: train loss, val loss, val binary BalAcc (at threshold
0.5), val max-score distribution (the bimodality check).

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/v25cls_train_head.py \\
        --train-features data/v25cls_features_train.pt \\
        --val-features data/v25cls_features_val.pt \\
        --output-dir outputs/exp25cls/head_v1 \\
        --epochs 15 --batch-size 64 --lr 1e-3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead


def load_cached(path: Path) -> dict:
    blob = torch.load(path, weights_only=False)
    feats = blob["features"]
    actuals = np.array(blob["is_misleading"], dtype=np.int64)
    # Build per-type label tensor
    gt_types = blob["gt_types"]
    type_to_idx = {n: i for i, n in enumerate(MisleaderClassifierHead.TYPE_NAMES)}
    n = feats.shape[0]
    labels = torch.zeros((n, MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
    for i, gts in enumerate(gt_types):
        for g in gts:
            j = type_to_idx.get(g)
            if j is not None:
                labels[i, j] = 1.0
    return {
        "features": feats,
        "labels": labels,
        "actuals": torch.from_numpy(actuals),
        "sample_ids": blob["sample_ids"],
        "gt_types": gt_types,
        "hidden_dim": blob["hidden_dim"],
    }


def compute_pos_weights(labels: torch.Tensor) -> torch.Tensor:
    """Per-class positive weight for BCEWithLogitsLoss (handles imbalance)."""
    n = labels.shape[0]
    pos = labels.sum(dim=0)  # (N_TYPES,)
    neg = n - pos
    # weight = neg/pos, clamped so we don't blow up rare types
    w = torch.where(pos > 0, neg / pos.clamp(min=1.0), torch.tensor(1.0))
    return w.clamp(min=1.0, max=50.0)


def evaluate_head(
    head: MisleaderClassifierHead,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    val_actuals: torch.Tensor,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    head.eval()
    with torch.no_grad():
        logits = head.forward_logits(val_features.to(device))
        probs = torch.sigmoid(logits).cpu()
    # Per-type loss
    loss_fn = nn.BCEWithLogitsLoss()
    val_loss = float(loss_fn(logits.cpu(), val_labels))
    # Binary prediction = any per-type score >= threshold
    max_scores = probs.max(dim=1).values
    pred_bin = (max_scores >= threshold).to(torch.int64)
    actual_bin = val_actuals.to(torch.int64)
    tp = int(((pred_bin == 1) & (actual_bin == 1)).sum())
    fp = int(((pred_bin == 1) & (actual_bin == 0)).sum())
    tn = int(((pred_bin == 0) & (actual_bin == 0)).sum())
    fn = int(((pred_bin == 0) & (actual_bin == 1)).sum())
    n_pos = tp + fn
    n_neg = tn + fp
    rec = tp / n_pos if n_pos > 0 else 0.0
    fpr = fp / n_neg if n_neg > 0 else 0.0
    balacc = (rec + 1 - fpr) / 2
    j = rec - fpr
    # Distribution of max scores
    max_np = max_scores.numpy()
    middle_frac = float(((max_np >= 0.2) & (max_np < 0.7)).sum() / max(1, len(max_np)))
    low_frac = float((max_np < 0.2).sum() / max(1, len(max_np)))
    high_frac = float((max_np >= 0.7).sum() / max(1, len(max_np)))
    # All-scores distribution (28 * N values)
    all_np = probs.numpy().flatten()
    all_middle_frac = float(((all_np >= 0.2) & (all_np < 0.7)).sum() / max(1, len(all_np)))
    return {
        "val_loss": val_loss,
        "balacc": balacc,
        "youden_j": j,
        "recall": rec,
        "fpr": fpr,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "max_score_mean": float(max_scores.mean()),
        "max_score_std": float(max_scores.std()),
        "max_score_middle_frac": middle_frac,  # > 0.10 means non-bimodal
        "max_score_low_frac": low_frac,
        "max_score_high_frac": high_frac,
        "all_scores_middle_frac": all_middle_frac,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-features", required=True, type=Path)
    ap.add_argument("--val-features", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-pos-weight", action="store_true",
                    help="Disable per-class pos_weight (use uniform BCE)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading train features: {args.train_features}", flush=True)
    train = load_cached(args.train_features)
    print(f"  {train['features'].shape[0]} samples, hidden_dim={train['hidden_dim']}")
    print(f"  positives: {int(train['actuals'].sum())}/{train['actuals'].shape[0]}")

    print(f"\nLoading val features: {args.val_features}", flush=True)
    val = load_cached(args.val_features)
    print(f"  {val['features'].shape[0]} samples")
    print(f"  positives: {int(val['actuals'].sum())}/{val['actuals'].shape[0]}")
    assert train["hidden_dim"] == val["hidden_dim"], \
        f"hidden_dim mismatch: {train['hidden_dim']} vs {val['hidden_dim']}"

    device = torch.device(args.device)
    head = MisleaderClassifierHead(
        hidden_dim=train["hidden_dim"],
        mlp_dim=args.mlp_dim,
        p_dropout=args.p_dropout,
    ).to(device)
    print(f"\nHead: hidden_dim={train['hidden_dim']} mlp_dim={args.mlp_dim} "
          f"N_TYPES={head.N_TYPES}")
    print(f"  params: {sum(p.numel() for p in head.parameters()):,}")

    # Loss
    if args.no_pos_weight:
        pos_weight = None
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        pos_weight = compute_pos_weights(train["labels"]).to(device)
        print(f"\nPer-class pos_weight (first 8): {pos_weight[:8].tolist()}")
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Datasets
    train_ds = TensorDataset(train["features"], train["labels"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=False)

    history = []
    best_balacc = -1.0
    best_state = None

    print(f"\nTraining for {args.epochs} epochs, batch_size={args.batch_size}, lr={args.lr}")
    for epoch in range(1, args.epochs + 1):
        head.train()
        ep_loss = 0.0
        n_batches = 0
        t0 = time.time()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = head.forward_logits(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss)
            n_batches += 1
        scheduler.step()
        train_loss = ep_loss / max(1, n_batches)
        ep_time = time.time() - t0
        # Eval
        val_metrics = evaluate_head(
            head, val["features"], val["labels"], val["actuals"], device
        )
        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:2d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_balacc={val_metrics['balacc']:.4f} | "
            f"J={val_metrics['youden_j']:+.4f} | "
            f"max_mid={val_metrics['max_score_middle_frac']:.3f} | "
            f"lr={cur_lr:.2e} | "
            f"{ep_time:.1f}s",
            flush=True,
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": cur_lr,
            "epoch_time_s": ep_time,
            **val_metrics,
        })
        # Save best by BalAcc
        if val_metrics["balacc"] > best_balacc:
            best_balacc = val_metrics["balacc"]
            best_state = {
                "head_state_dict": head.state_dict(),
                "hidden_dim": train["hidden_dim"],
                "mlp_dim": args.mlp_dim,
                "p_dropout": args.p_dropout,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }

    # Save best + final
    if best_state is not None:
        torch.save(best_state, args.output_dir / "head_best.pt")
    torch.save({
        "head_state_dict": head.state_dict(),
        "hidden_dim": train["hidden_dim"],
        "mlp_dim": args.mlp_dim,
        "p_dropout": args.p_dropout,
        "epoch": args.epochs,
    }, args.output_dir / "head_final.pt")
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2, default=str))

    # Print summary + distribution check
    final = history[-1]
    best = max(history, key=lambda h: h["balacc"])
    print(f"\n=== TRAINING SUMMARY ===")
    print(f"Final epoch: train_loss={final['train_loss']:.4f} "
          f"val_balacc={final['balacc']:.4f} val_J={final['youden_j']:+.4f}")
    print(f"Best epoch: epoch={best['epoch']} val_balacc={best['balacc']:.4f} "
          f"val_J={best['youden_j']:+.4f}")
    print(f"Max-score middle frac at best epoch: {best['max_score_middle_frac']:.3f}")
    print(f"All-scores middle frac at best epoch: {best['all_scores_middle_frac']:.3f}")
    bimodal = best["max_score_middle_frac"] < 0.10
    print(f"Bimodal? {bimodal} ({'FAIL' if bimodal else 'PASS'})")
    print(f"\nSaved: {args.output_dir}/head_best.pt, head_final.pt, history.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
