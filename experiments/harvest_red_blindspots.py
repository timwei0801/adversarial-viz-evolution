"""Option B-offline-iterate — harvest Red blind-spot attacks from a dual-GRPO run.

Walks a vlora-critic dual-GRPO run's per-epoch grpo_result.json files, collects
every Red attack (rendered image + completion + classified misleader combo),
re-scores each rendered image with the SAME frozen vision-LoRA critic, and
reports / saves the "blind spots": attacks the critic missed (max-prob conf <
threshold) that carry a non-empty MisleaderType label (a trainable positive).

These are the candidate positives to fold into the Step-3 Misviz training set
for an offline co-evolution iteration. Output JSONL schema (one row per kept
attack):
    {image_path, gt_types:[...], conf, strategy_combo:[...], epoch, completion_id}

Usage:
    python experiments/harvest_red_blindspots.py \\
        --run-dir outputs/exp25grpo_vloracritic_pilot \\
        --head outputs/exp25cls_vlora/epoch_best/head.pt \\
        --adapter outputs/exp25cls_vlora/epoch_best/lora_adapter \\
        --conf-threshold 0.4 --gpu 0 \\
        --out data/red_blindspots_vloracritic.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--head", default="outputs/exp25cls_vlora/epoch_best/head.pt")
    ap.add_argument("--adapter", default="outputs/exp25cls_vlora/epoch_best/lora_adapter")
    ap.add_argument("--conf-threshold", type=float, default=0.4,
                    help="conf < this = critic missed it = blind spot")
    ap.add_argument("--gpu", type=str, default="0")
    ap.add_argument("--out", default="data/red_blindspots_vloracritic.jsonl")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch  # noqa: F401
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.training.blue_inference_server_head import HeadInferenceServer
    from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

    valid_types = set(MisleaderClassifierHead.TYPE_NAMES)

    # 1. Collect attacks from all per-epoch grpo_result.json.
    results = sorted(glob.glob(
        str(Path(args.run_dir) / "**/grpo_result.json"), recursive=True))
    attacks = []
    for rf in results:
        try:
            d = json.loads(Path(rf).read_text())
        except Exception:
            continue
        atts = d.get("per_completion_attacks") or []
        combos = d.get("per_completion_combos") or []
        ep = None
        # epoch from path …/grpo_vN_epochE/grpo_result.json
        for part in Path(rf).parts:
            if part.startswith("grpo_v") and "_epoch" in part:
                ep = part.split("_epoch")[-1]
        for i, a in enumerate(atts):
            if not isinstance(a, dict):
                continue
            img = a.get("rendered_image_path")
            if not img or not Path(img).exists():
                continue
            combo = combos[i] if i < len(combos) else []
            # keep only labels in the head vocabulary
            gt = sorted({t for t in (combo or []) if t in valid_types})
            attacks.append({
                "image_path": img,
                "gt_types": gt,
                "strategy_combo": a.get("strategy_combo") or [],
                "completion_id": a.get("completion_id"),
                "epoch": ep,
            })
    print(f"[harvest] {len(attacks)} rendered attacks across {len(results)} epochs", flush=True)
    if not attacks:
        print("[harvest] no attacks found — nothing to do.")
        return 1

    # 2. Re-score each image with the frozen vision-LoRA critic.
    print(f"[harvest] booting LoRA critic (head={args.head}, adapter={args.adapter})...", flush=True)
    srv = HeadInferenceServer(
        head_checkpoint_path=args.head,
        encoder_adapter_path=args.adapter,
        detection_threshold=args.conf_threshold,
        port=0, gpu_id=int(args.gpu),
    )
    srv.start()
    try:
        paths = [a["image_path"] for a in attacks]
        bs = 4
        confs = []
        for i in range(0, len(paths), bs):
            feats = srv.extract_features_from_images(paths[i:i + bs])
            probs = srv.head.forward(feats).detach().cpu()
            confs.extend(probs.max(dim=1).values.tolist())
    finally:
        srv.stop()
    for a, c in zip(attacks, confs):
        a["conf"] = float(c)

    # 3. Classify + report.
    import numpy as np
    cs = np.array([a["conf"] for a in attacks])
    n = len(attacks)
    blind = [a for a in attacks if a["conf"] < args.conf_threshold]
    blind_labeled = [a for a in blind if a["gt_types"]]
    print(f"\n[harvest] critic conf on {n} attacks: "
          f"mean={cs.mean():.3f} std={cs.std():.3f} "
          f"min={cs.min():.3f} max={cs.max():.3f}")
    print(f"[harvest] blind spots (conf<{args.conf_threshold}): {len(blind)}/{n} "
          f"({100*len(blind)/n:.0f}%)")
    print(f"[harvest] blind spots WITH a trainable label (non-empty gt in head vocab): "
          f"{len(blind_labeled)}")
    print(f"[harvest] blind-spot type distribution (trainable):")
    type_ct = Counter(t for a in blind_labeled for t in a["gt_types"])
    for t, c in type_ct.most_common():
        print(f"    {t:28s} {c}")
    unlabeled = [a for a in blind if not a["gt_types"]]
    if unlabeled:
        sc = Counter(t for a in unlabeled for t in a["strategy_combo"])
        print(f"[harvest] {len(unlabeled)} blind spots had NO head-vocab label "
              f"(excluded). Their strategy_combo distribution:")
        for t, c in sc.most_common(10):
            print(f"    {t:28s} {c}")

    # 4. Save the trainable blind-spot positives.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for a in blind_labeled:
            f.write(json.dumps({
                "image_path": a["image_path"],
                "gt_types": a["gt_types"],
                "is_misleading": True,
                "conf": a["conf"],
                "strategy_combo": a["strategy_combo"],
                "epoch": a["epoch"],
                "completion_id": a["completion_id"],
            }) + "\n")
    print(f"\n[harvest] wrote {len(blind_labeled)} trainable blind-spot positives -> {out}")
    print(f"[harvest] (vs Step-3 Misviz train_small = 5522 → "
          f"augmentation = {100*len(blind_labeled)/5522:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
