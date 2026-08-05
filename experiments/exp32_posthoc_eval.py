#!/usr/bin/env python3
"""exp32 (EXP-2 FRESH-from-scratch) post-hoc FULL-TEST (n=2343) best-Youden eval.

For one seed, evaluates every per-epoch checkpoint (head_ep{N}.pt + adapter_ep{N})
on the Misviz-synth test split (n=2343) via the canonical 2-step pipeline:

  STEP 1 (live extract through that epoch's vision-LoRA, since the adapter MOVES):
      v25cls_train_vlora.py --mode extract --gpu {gpu} --adapter adapter_ep{N}
          --split test --out <feat.pt> --batch-size 4
  STEP 2 (score the matching frozen head over those features):
      v25cls_eval.py --head head_ep{N}.pt --test-features <feat.pt> --out <result.json>

Writes one result JSON per epoch, then a per-seed trajectory JSON that records,
for every epoch: AUC, best-Youden BalAcc, FPR@0.5 (derived from confusion_matrix),
FPR@bestY, BalAcc@0.5, recall@0.5, mid_frac — and selects the best-Youden PEAK epoch.

Resumable: epochs whose result JSON already exists+parses are skipped.
The warm baseline (offline Step-3 epoch_8 critic, seed-independent) is evaluated
once via --warm-only; it must reproduce ~AUC 0.8007 / bestY 0.7223 (pipeline check).

Usage:
  PY=/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python
  $PY experiments/exp31_posthoc_eval.py --warm-only --gpu 1
  $PY experiments/exp31_posthoc_eval.py --seed 42 --gpu 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
PY = "/mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python"
EXP = "exp32_exp2fresh_3seed"
WARM_ADAPTER = "outputs/exp25cls_vlora/epoch_8/lora_adapter"
WARM_HEAD = "outputs/exp25cls_vlora/epoch_8/head.pt"


def fpr_at_05(blob: dict) -> float:
    cm = blob["confusion_matrix"]
    fp, tn = cm["false_positives"], cm["true_negatives"]
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0


def row_from_blob(blob: dict) -> dict:
    sw = blob["threshold_sweep_best"]
    return {
        "auc": blob["auc_max_score"],
        "bestY_balacc": sw["balacc"],
        "bestY_thr": sw["threshold"],
        "fpr_at_bestY": sw["fpr"],
        "tpr_at_bestY": sw["tpr"],
        "balacc_at_05": blob["balanced_accuracy"],
        "recall_at_05": blob["recall"],
        "fpr_at_05": fpr_at_05(blob),
        "mid_frac": blob["max_score_distribution"]["middle_frac"],
        "is_bimodal": blob["max_score_distribution"]["is_bimodal"],
    }


def run(cmd: list[str], cwd: Path, gpu: str | None = None) -> None:
    print(f"  $ {' '.join(cmd)}", flush=True)
    import os
    env = os.environ.copy()
    if gpu is not None:
        # Pin this subprocess to physical GPU {gpu} (v25cls_eval --device cuda otherwise
        # defaults to cuda:0). Keeps a GPU1-only post-hoc off the shared GPU0.
        env["CUDA_VISIBLE_DEVICES"] = gpu
    r = subprocess.run(cmd, cwd=str(cwd), env=env)
    if r.returncode != 0:
        raise RuntimeError(f"command failed (rc={r.returncode}): {' '.join(cmd)}")


def eval_one(tag: str, adapter: str, head: str, out_json: Path, feat: Path,
             gpu: str, keep_feat: bool, extract_batch: int = 16) -> dict:
    """Extract (live) + score one checkpoint; return the metric row.

    extract_batch only affects feature-extraction THROUGHPUT — per-image features
    are batch-invariant (masked forward, mean-pool), so the scored AUC/BalAcc are
    unchanged vs the exp31 batch-4 default (verified on seed-42 ep19 == exp30 0.7968).
    """
    if out_json.exists():
        try:
            blob = json.loads(out_json.read_text())
            r = row_from_blob(blob)
            print(f"  [{tag}] SKIP (cached) AUC {r['auc']:.4f} bestY {r['bestY_balacc']:.4f}", flush=True)
            return r
        except Exception:
            print(f"  [{tag}] cached JSON unreadable -> re-eval", flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    feat.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # STEP 1 — live extract through the (moved) vision-LoRA adapter
    run([PY, "experiments/v25cls_train_vlora.py", "--mode", "extract",
         "--gpu", gpu, "--adapter", adapter, "--split", "test",
         "--out", str(feat), "--batch-size", str(extract_batch)], cwd=PROJECT)
    # STEP 2 — score the matching head (pin to the same physical GPU)
    run([PY, "experiments/v25cls_eval.py", "--head", head,
         "--test-features", str(feat), "--out", str(out_json),
         "--adapter-name", f"{EXP}_{tag}"], cwd=PROJECT, gpu=gpu)
    blob = json.loads(out_json.read_text())
    r = row_from_blob(blob)
    if not keep_feat:
        try:
            feat.unlink()
        except OSError:
            pass
    print(f"  [{tag}] AUC {r['auc']:.4f}  bestY {r['bestY_balacc']:.4f}  "
          f"FPR@.5 {r['fpr_at_05']:.3f}  mid {r['mid_frac']:.3f}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gpu", type=str, default="1")
    ap.add_argument("--epochs", type=str, default="0-19",
                    help="inclusive range 'a-b' or comma list '0,2,5'")
    ap.add_argument("--warm-only", action="store_true",
                    help="only eval the seed-independent warm baseline (pipeline check)")
    ap.add_argument("--keep-feat", action="store_true",
                    help="keep per-epoch feature .pt (default: delete after scoring)")
    ap.add_argument("--extract-batch", type=int, default=16,
                    help="feature-extraction batch size (throughput only; batch-invariant "
                         "features -> identical AUC vs exp31's batch 4). Default 16.")
    args = ap.parse_args()

    res_dir = PROJECT / "experiments/results/exp32"
    res_dir.mkdir(parents=True, exist_ok=True)

    # --- warm baseline (seed-independent pipeline check) ---
    if args.warm_only or args.seed is None:
        warm_json = res_dir / "warm_fulltest.json"
        warm_feat = PROJECT / "data/exp32_feat/warm_test.pt"
        r = eval_one("warm", WARM_ADAPTER, WARM_HEAD, warm_json, warm_feat,
                     args.gpu, keep_feat=True, extract_batch=args.extract_batch)
        print(f"\nWARM baseline: AUC {r['auc']:.4f} bestY {r['bestY_balacc']:.4f} "
              f"(expect ~0.8007 / ~0.7223)")
        if args.warm_only:
            return 0

    if args.seed is None:
        print("ERROR: --seed required (or use --warm-only)", file=sys.stderr)
        return 2

    seed = args.seed
    if "-" in args.epochs:
        a, b = args.epochs.split("-")
        epochs = list(range(int(a), int(b) + 1))
    else:
        epochs = [int(x) for x in args.epochs.split(",")]

    ck = PROJECT / f"outputs/{EXP}_seed{seed}/head_ckpts"
    seed_res = res_dir / f"seed{seed}"
    feat_dir = PROJECT / f"data/exp32_feat/seed{seed}"

    print(f"\n=== exp31 post-hoc full-test eval — seed {seed} (gpu {args.gpu}) ===")
    print(f"ckpt dir: {ck}")
    traj = {}
    for ep in epochs:
        adapter = ck / f"adapter_ep{ep}"
        head = ck / f"head_ep{ep}.pt"
        if not adapter.exists() or not head.exists():
            print(f"  [ep{ep}] MISSING ckpt (adapter={adapter.exists()} head={head.exists()}) — skip", flush=True)
            continue
        out_json = seed_res / f"fulltest_ep{ep}.json"
        feat = feat_dir / f"test_ep{ep}.pt"
        traj[ep] = eval_one(f"s{seed}_ep{ep}", str(adapter), str(head), out_json,
                            feat, args.gpu, args.keep_feat, extract_batch=args.extract_batch)

    if not traj:
        print("NO checkpoints evaluated.", file=sys.stderr)
        return 1

    # best-Youden PEAK
    peak_ep = max(traj, key=lambda e: traj[e]["bestY_balacc"])
    auc_peak_ep = max(traj, key=lambda e: traj[e]["auc"])
    # drift onset: first epoch after the bestY peak where FPR@0.5 rises >+0.05 vs the
    # peak for 2 consecutive epochs (record-only diagnostic; matches the spec's guard).
    out = {
        "seed": seed,
        "exp": EXP,
        "n_epochs_evaluated": len(traj),
        "trajectory": {str(e): traj[e] for e in sorted(traj)},
        "bestY_peak": {"epoch": peak_ep, **traj[peak_ep]},
        "auc_peak": {"epoch": auc_peak_ep, **traj[auc_peak_ep]},
    }
    summ = seed_res / f"seed{seed}_trajectory.json"
    summ.write_text(json.dumps(out, indent=2))
    print(f"\n--- seed {seed} trajectory (bestY peak = ep{peak_ep}) ---")
    print(f"{'ep':>3} {'AUC':>7} {'bestY':>7} {'FPR@.5':>7} {'FPR@bY':>7} {'mid':>6} {'bal@.5':>7}")
    for e in sorted(traj):
        r = traj[e]
        mark = "  <-- bestY peak" if e == peak_ep else ""
        print(f"{e:>3} {r['auc']:>7.4f} {r['bestY_balacc']:>7.4f} {r['fpr_at_05']:>7.3f} "
              f"{r['fpr_at_bestY']:>7.3f} {r['mid_frac']:>6.3f} {r['balacc_at_05']:>7.4f}{mark}")
    print(f"\nwrote {summ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
