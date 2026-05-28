"""V25-B2 Step 1a — extract & cache Qwen2.5-VL-7B vision features.

Pre-computes mean-pooled last-hidden-state vectors for every Misviz-synth
sample in the chosen split, plus the GT misleader-type labels. Output is a
single torch ``.pt`` file with:
  - features:    (N, hidden_dim) float32
  - sample_ids:  list[str]
  - gt_types:    list[list[str]]  (mapped enum-value strings)
  - is_misleading: list[bool]

This decouples the slow VLM forward pass from the fast MLP training step.
Once extracted, head training is minutes per epoch on cached features.

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/v25cls_extract_features.py \\
        --split train_small --out data/v25cls_features_train.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

MANIFEST_PATH = PROJECT_ROOT / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
IMG_ROOT = PROJECT_ROOT / "data/external/Misviz/extracted"


def _map_misleaders(raw: list[str]) -> list[str]:
    out: list[str] = []
    for r in raw or []:
        mt = EXTERNAL_MISLEADER_MAP.get(r)
        if mt is not None:
            out.append(mt.value)
    # dedupe preserving order
    seen = set()
    deduped = []
    for v in out:
        if v not in seen:
            seen.add(v)
            deduped.append(v)
    return deduped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True,
                    choices=("train", "train_small", "val", "dev", "test"))
    ap.add_argument("--out", required=True, help="Output .pt path")
    ap.add_argument("--max-samples", type=int, default=None,
                    help="Cap on number of samples (default: all)")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text())
    split_recs = [r for r in manifest if r.get("split") == args.split]
    print(f"  {args.split}: {len(split_recs)} records")
    if args.max_samples:
        split_recs = split_recs[: args.max_samples]
        print(f"  capped to {len(split_recs)}")

    print("\nLoading unsloth Qwen2.5-VL-7B 4-bit...", flush=True)
    from unsloth import FastVisionModel
    from PIL import Image
    model, processor = FastVisionModel.from_pretrained(
        "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model.eval()
    print(f"  model loaded, device: {model.device}")

    user_msg = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this chart."},
        ]}
    ]
    chat_template = processor.apply_chat_template(user_msg, add_generation_prompt=True)

    features_list: list[torch.Tensor] = []
    sample_ids: list[str] = []
    gt_types_list: list[list[str]] = []
    is_mis_list: list[bool] = []
    skipped_missing = 0
    skipped_error = 0

    start = time.time()
    for i, rec in enumerate(split_recs):
        img_rel = rec.get("image_path", "")
        img_path = IMG_ROOT / img_rel
        if not img_path.exists():
            skipped_missing += 1
            continue
        sid = f"misviz_synth_{rec['table_id']}_v{rec.get('variant', 0)}"
        raw_ml = rec.get("misleader") or []
        gt_types = _map_misleaders(raw_ml)
        # We dedupe at *manifest* read time too: train_small can have duplicate sample_ids
        # with different misleaders applied. For our cache we want one row per (sid, gt_signature)
        # so we treat each manifest entry as a unique training example.
        try:
            image = Image.open(img_path).convert("RGB")
            inputs = processor(text=[chat_template], images=[image],
                               return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model(**inputs, output_hidden_states=True, return_dict=True)
            last = out.hidden_states[-1]  # (1, seq_len, hidden_dim)
            pooled = last.mean(dim=1).squeeze(0).float().cpu()  # (hidden_dim,)
            features_list.append(pooled)
            sample_ids.append(sid)
            gt_types_list.append(gt_types)
            is_mis_list.append(bool(raw_ml) and bool(gt_types))
        except Exception as e:
            skipped_error += 1
            if skipped_error <= 5:
                print(f"  skip {sid}: {e}", flush=True)
            continue

        if (i + 1) % args.log_every == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(split_recs) - i - 1) / max(rate, 1e-6)
            print(f"  {i+1}/{len(split_recs)}  rate={rate:.2f}/s  eta={eta/60:.1f}m  "
                  f"missing={skipped_missing}  err={skipped_error}", flush=True)

    if not features_list:
        print("ERROR: no features extracted.")
        return 1

    features = torch.stack(features_list)
    elapsed = time.time() - start
    print(f"\nFinished {len(features_list)} samples in {elapsed/60:.1f} min "
          f"(skipped {skipped_missing} missing, {skipped_error} errors)")
    print(f"features shape: {tuple(features.shape)}")
    print(f"n positive (is_misleading=True): {sum(is_mis_list)}/{len(is_mis_list)} "
          f"({100*sum(is_mis_list)/len(is_mis_list):.1f}%)")

    torch.save(
        {
            "features": features,
            "sample_ids": sample_ids,
            "gt_types": gt_types_list,
            "is_misleading": is_mis_list,
            "hidden_dim": int(features.shape[-1]),
            "split": args.split,
            "n_total_in_split": len(split_recs),
        },
        out_path,
    )
    print(f"Saved to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
