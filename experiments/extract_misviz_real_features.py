"""Forward-only feature extraction for Misviz-REAL (cross-renderer external set).

Mirrors the EXACT recipe of `experiments/v25cls_train_vlora.py --mode extract`
(same model, prompt, full-res image, bf16 autocast, masked-mean of
hidden_states[-1]) so the resulting features are directly comparable to the
cached SYNTH features (`data/v25cls_features_test_{exp29_ep2,vlora_ep8}.pt`)
and can be scored by the same head with `experiments/v25cls_eval.py`.

Difference from the synth extractor: samples + binary labels come from the
(now-fixed) `MisvizDataset` real loader instead of the synth manifest — so the
`is_misleading` label honours the misviz.py fix (empty misleader -> normal).
Only test-split images already on disk are used; coverage is reported.

NO training, NO weight update — pure forward pass.

Usage:
    PYTHONPATH=/tmp/nvml_shim_path CUDA_VISIBLE_DEVICES=1 python \\
      experiments/extract_misviz_real_features.py \\
        --adapter outputs/exp29_redcombo_vlora_warmstart/head_ckpts/adapter_ep2 \\
        --out data/v25cls_features_realtest_exp29_ep2.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.benchmarks.misviz import MisvizDataset  # noqa: E402

MODEL_NAME = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
REAL_ROOT = PROJECT_ROOT / "data/external/arxiv2025-misviz"
USER_MSG = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default="",
                    help="LoRA adapter dir ('' = frozen base).")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    # ---- samples + labels from the FIXED real loader ----
    ds = MisvizDataset(str(REAL_ROOT), split=args.split, use_synth=False).load()
    recs: List[dict] = []
    n_missing = 0
    for s in ds:
        if s.image_path is None or not Path(s.image_path).exists():
            n_missing += 1
            continue
        recs.append({
            "img_path": str(s.image_path),
            "sid": s.sample_id,
            "gt_types": [mt.value for mt in s.misleader_types],
            "is_misleading": bool(s.is_misleading),
        })
    if args.max_samples:
        recs = recs[: args.max_samples]
    n_pos = sum(r["is_misleading"] for r in recs)
    print(f"[data] real split={args.split}: {len(recs)} usable images "
          f"({n_missing} missing/undownloaded) | pos={n_pos} neg={len(recs)-n_pos}",
          flush=True)
    if not recs:
        print("ERROR: no images on disk — run download_misviz_real_images.py first.")
        return 1

    # ---- model + adapter (mirror v25cls_train_vlora.load_base) ----
    from unsloth import FastVisionModel
    from PIL import Image
    src = args.adapter if args.adapter else MODEL_NAME
    print(f"[model] loading {src} (4-bit)", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        src, load_in_4bit=True, use_gradient_checkpointing="unsloth",
    )
    if args.adapter:
        n_lora = sum(p.numel() for n, p in model.named_parameters()
                     if "lora" in n.lower())
        assert n_lora > 0, f"--adapter given but NO LoRA params attached: {args.adapter}"
        print(f"[model] adapter attached: {n_lora:,} LoRA params from {args.adapter}",
              flush=True)
    FastVisionModel.for_inference(model)
    model.eval()
    device = model.device
    chat = processor.apply_chat_template(USER_MSG, add_generation_prompt=True)

    def forward_features(images: List[Any]) -> torch.Tensor:
        inputs = processor(text=[chat] * len(images), images=images,
                           return_tensors="pt", padding=True).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(**inputs, output_hidden_states=True, return_dict=True)
            h = out.hidden_states[-1]                              # (B, seq, 3584)
            mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    feats_all: List[torch.Tensor] = []
    kept: List[dict] = []
    n_err = 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(recs), args.batch_size):
            batch = recs[i:i + args.batch_size]
            # open images; drop any that fail to decode (corrupt download)
            imgs, ok = [], []
            for r in batch:
                try:
                    imgs.append(Image.open(r["img_path"]).convert("RGB"))
                    ok.append(r)
                except Exception:
                    n_err += 1
            if not ok:
                continue
            try:
                feats = forward_features(imgs).cpu()
            except Exception as e:
                # fall back to per-image so one bad image doesn't drop the batch
                feats_list = []
                ok2 = []
                for r, im in zip(ok, imgs):
                    try:
                        feats_list.append(forward_features([im]).cpu())
                        ok2.append(r)
                    except Exception:
                        n_err += 1
                if not feats_list:
                    continue
                feats = torch.cat(feats_list, dim=0)
                ok = ok2
            feats_all.append(feats)
            kept.extend(ok)
            if (i // args.batch_size) % args.log_every == 0:
                el = time.time() - t0
                print(f"  extract {len(kept)}/{len(recs)} ({el:.0f}s) err={n_err}",
                      flush=True)

    features = torch.cat(feats_all, dim=0)
    n_pos_kept = sum(r["is_misleading"] for r in kept)
    print(f"\n[extract] kept {features.shape[0]} (err/skip {n_err}) | "
          f"pos={n_pos_kept} neg={features.shape[0]-n_pos_kept} "
          f"in {(time.time()-t0)/60:.1f} min", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "features": features,
        "sample_ids": [r["sid"] for r in kept],
        "gt_types": [r["gt_types"] for r in kept],
        "is_misleading": [r["is_misleading"] for r in kept],
        "hidden_dim": int(features.shape[-1]),
        "split": f"real_{args.split}",
        "n_total_in_split": len(recs),
        "adapter": args.adapter,
    }, out_path)
    print(f"[extract] saved {tuple(features.shape)} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
