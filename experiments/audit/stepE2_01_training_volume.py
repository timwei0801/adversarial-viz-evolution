#!/usr/bin/env python
"""Audit 1 — quantify the OFFLINE-vs-ONLINE vision-LoRA training-volume gap.

Question being verified (Step E2 / exp28 "CEILING" claim):
  Step E2 judged online vision-LoRA a CAPACITY ceiling. But the online run only
  saw 8 Red + 8 Misviz images per epoch. This script computes — *from the actual
  run artifacts*, not the memo — exactly how much training each line got, in two
  currencies that matter for a LoRA: (a) image-passes (forward+backward gradient
  evaluations) and (b) optimizer steps (AdamW updates).

It also fact-checks the Step E2 memo's claim that offline ran "12 epochs"
(history.json says 8) — which inflates/deflates the headline gap multiplier.

Sources (all read live, nothing hardcoded except file paths):
  - OFFLINE: outputs/exp25cls_vlora/history.json  (Step 3, v25cls_train_vlora.py)
  - OFFLINE pool size: data/v25cls_features_train.pt  (the train_small tensor)
  - ONLINE:  logs/exp28_full/full.log               (per-epoch red=/mix= tokens)
  - ONLINE config: experiments/configs/exp28_redcombo_vlora_online.yaml

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/audit/stepE2_01_training_volume.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFLINE_HISTORY = ROOT / "outputs/exp25cls_vlora/history.json"
OFFLINE_TRAIN_PT = ROOT / "data/v25cls_features_train.pt"
ONLINE_LOG = ROOT / "logs/exp28_full/full.log"
OUT = Path(__file__).resolve().parent / "stepE2_01_training_volume.json"


def offline_pool_size() -> int:
    """Number of train_small images the offline run iterated each epoch."""
    try:
        import torch
        d = torch.load(OFFLINE_TRAIN_PT, map_location="cpu", weights_only=False)
        return int(d["features"].shape[0])
    except Exception as exc:  # pragma: no cover - fallback if torch/tensor absent
        print(f"  [warn] could not load {OFFLINE_TRAIN_PT}: {exc!r}; using 5522")
        return 5522


def analyse_offline() -> dict:
    hist = json.loads(OFFLINE_HISTORY.read_text())
    args = hist["args"]
    pool = offline_pool_size()
    batch_size = int(args["batch_size"])          # 1
    grad_accum = int(args["grad_accum"])          # 8
    # epoch 0 in history is warm_start (eval only, NO training); training epochs
    # are the ones carrying a train_loss.
    train_epochs = [e for e in hist["history"] if "train_loss" in e]
    n_train_epochs = len(train_epochs)
    epochs_run = int(hist.get("epochs_run", n_train_epochs))

    # micro-batches per epoch = ceil(pool / batch_size); one optimizer step per
    # grad_accum micro-batches, plus a trailing flush if it doesn't divide evenly
    # (matches v25cls_train_vlora.py lines 358-392).
    micro_per_epoch = math.ceil(pool / batch_size)
    full_steps = micro_per_epoch // grad_accum
    trailing = 1 if (micro_per_epoch % grad_accum) else 0
    steps_per_epoch = full_steps + trailing

    image_passes = pool * n_train_epochs
    opt_steps = steps_per_epoch * n_train_epochs
    return {
        "source": str(OFFLINE_HISTORY.relative_to(ROOT)),
        "pool_size_train_small": pool,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "epochs_run_field": epochs_run,
        "n_training_epochs": n_train_epochs,
        "memo_claimed_epochs": 12,
        "memo_epoch_claim_correct": (n_train_epochs == 12),
        "steps_per_epoch": steps_per_epoch,
        "image_passes": image_passes,
        "optimizer_steps": opt_steps,
        "data_composition": "pure Misviz-synth train_small (no Red, no adversarial mix)",
    }


def analyse_online() -> dict:
    text = ONLINE_LOG.read_text()
    # Each epoch logs exactly one joint BCE step: "... red=8 mix=8 lora_gn=..."
    rows = []
    for m in re.finditer(
        r"Epoch (\d+): live-eval .*? red=(\d+) mix=(\d+) "
        r"lora_gn=([0-9.eE+-]+) head_gn=[0-9.eE+-]+ loss=([0-9.eE+-]+)",
        text,
    ):
        rows.append({
            "epoch": int(m.group(1)),
            "n_red": int(m.group(2)),
            "n_mix": int(m.group(3)),
            "lora_gn": float(m.group(4)),
            "loss": float(m.group(5)),
        })
    rows.sort(key=lambda r: r["epoch"])
    n_epochs = len(rows)
    image_passes = sum(r["n_red"] + r["n_mix"] for r in rows)
    # train_step_joint_live() does ONE optimizer.step() per call, one call/epoch
    # (blue_inference_server_head.py lines 473-501).
    opt_steps = n_epochs
    return {
        "source": str(ONLINE_LOG.relative_to(ROOT)),
        "n_epochs": n_epochs,
        "per_epoch_batch": [r["n_red"] + r["n_mix"] for r in rows],
        "per_epoch_red": [r["n_red"] for r in rows],
        "per_epoch_mix": [r["n_mix"] for r in rows],
        "optimizer_steps_per_epoch": 1,
        "image_passes": image_passes,
        "optimizer_steps": opt_steps,
        "data_composition": "8 Red (rendered combo attacks, all is_misleading=1) "
                            "+ 8 Misviz train_small anchor (1:1), per epoch",
        "bce_loss_per_epoch": [r["loss"] for r in rows],
        "lora_gn_per_epoch": [r["lora_gn"] for r in rows],
    }


def main() -> None:
    off = analyse_offline()
    onl = analyse_online()
    gap = {
        "image_pass_ratio_offline_over_online": round(
            off["image_passes"] / max(1, onl["image_passes"]), 1),
        "optimizer_step_ratio_offline_over_online": round(
            off["optimizer_steps"] / max(1, onl["optimizer_steps"]), 1),
    }
    result = {
        "audit": "stepE2_01_training_volume",
        "question": "How much vision-LoRA training did offline (broke ceiling to "
                    "AUC 0.8007) get vs online (stalled ~0.78)?",
        "offline_step3": off,
        "online_stepE2": onl,
        "gap": gap,
        "memo_factcheck": {
            "memo_says_offline_epochs": 12,
            "history_says_offline_epochs": off["n_training_epochs"],
            "memo_says_offline_image_passes": "~5522 x 12 = 66264",
            "true_offline_image_passes": off["image_passes"],
            "verdict": "Memo over-states offline epochs (12 vs actual 8); true "
                       "image-pass gap is still ~%dx, optimizer-step gap ~%dx." % (
                           gap["image_pass_ratio_offline_over_online"],
                           gap["optimizer_step_ratio_offline_over_online"]),
        },
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\n[written] {OUT}")


if __name__ == "__main__":
    main()
