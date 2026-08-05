"""17-class blind-spot scout — Q3: can the frozen critic's eyes see it?

Zero-training, forward-only. Loads the SAME frozen Stage-1 critic dual-GRPO
Phase 2 used (outputs/phase2/stage1_critic.pt, 9-head ensemble on frozen 4-bit
Qwen2.5-VL-7B features) and scores every PNG in data/blindspot17/manifest.json.

Per image we keep the full ensemble-mean 28-class sigmoid vector (not just the
max), because Q3's question is per-class: does the TARGET class cell respond,
and does ANYTHING respond (p_mis = max over 28)?

Run:
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/blindspot17/score_critic.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase2.phase2_core import Phase2Critic  # noqa: E402
from src.agents.blue_agent.classifier_head import MisleaderClassifierHead  # noqa: E402

MANIFEST = ROOT / "data/blindspot17/manifest.json"
OUT = ROOT / "outputs/blindspot17/critic_scores.json"
BATCH = 4


def per_class_probs(critic: Phase2Critic, images: List[Image.Image]) -> np.ndarray:
    """Ensemble-mean sigmoid over all 28 classes, shape (n, 28)."""
    torch = critic.torch
    feats = critic._feature(images)
    per_head = []
    with torch.no_grad():
        for head in critic.heads:
            per_head.append(torch.sigmoid(head.forward_logits(feats)).cpu().numpy())
    return np.mean(np.stack(per_head, axis=0), axis=0)


def main() -> int:
    blob = json.loads(MANIFEST.read_text())
    recs = blob["records"]
    print(f"[manifest] {len(recs)} images", flush=True)

    critic = Phase2Critic(device="cuda")
    type_names = MisleaderClassifierHead.TYPE_NAMES

    out_rows = []
    t0 = time.time()
    for i in range(0, len(recs), BATCH):
        batch = recs[i:i + BATCH]
        imgs = [Image.open(ROOT / r["image"]).convert("RGB") for r in batch]
        probs = per_class_probs(critic, imgs)
        for r, p in zip(batch, probs):
            out_rows.append({
                "sid": r["sid"], "class": r["class"], "role": r["role"],
                "variant": r["variant"], "severity": r["severity"],
                "p_mis": round(float(p.max()), 4),
                "top3": sorted(
                    [{"type": type_names[j], "p": round(float(p[j]), 4)}
                     for j in range(len(type_names))],
                    key=lambda d: -d["p"])[:3],
                "target_p": round(float(p[type_names.index(r["class"])]), 4),
                "probs": [round(float(x), 4) for x in p],
            })
        if (i // BATCH) % 10 == 0:
            print(f"  {len(out_rows)}/{len(recs)} ({time.time()-t0:.0f}s)",
                  flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "critic": "outputs/phase2/stage1_critic.pt",
        "tau": critic.tau, "n_heads": len(critic.heads),
        "type_names": type_names, "rows": out_rows,
    }, indent=1))
    print(f"\nsaved {len(out_rows)} rows -> {OUT} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
