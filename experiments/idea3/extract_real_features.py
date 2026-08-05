"""idea3 real-image transfer — Step 0: extract FROZEN-BASE features for the real
test sets, in a recipe verified-equivalent to the idea3 synthetic extractor
(masked-mean of hidden_states[-1]; cosine 1.00000 vs idea3 plain-mean at batch1).

Critical: the idea3 A/B heads were trained on FROZEN-base features. The 06-04
Misviz-real cache was extracted through a vision-LoRA ADAPTER -> different feature
distribution -> cross-distribution scoring -> garbage. This re-extracts with
--adapter '' (frozen base) so the heads can be scored honestly.

Extracts BOTH in one model load:
  - Misviz-real test (mixed-renderer real charts, 1425 pos / 597 neg) -> main BalAcc
  - HTP (500 real Plotly charts, ALL negative) -> FPR probe

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/extract_real_features.py \
      --out-dir data/idea3
"""
from __future__ import annotations
import argparse, glob, sys, time
from pathlib import Path
from typing import Any, List
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.evaluation.benchmarks.misviz import MisvizDataset  # noqa: E402

MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
REAL_ROOT = ROOT / "data/external/arxiv2025-misviz"
HTP_IMG_DIR = ROOT / "data/external/HTP/image"
USER_MSG = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]


def misviz_real_recs(split: str) -> List[dict]:
    ds = MisvizDataset(str(REAL_ROOT), split=split, use_synth=False).load()
    recs = []
    for s in ds:
        if s.image_path is None or not Path(s.image_path).exists():
            continue
        recs.append({"img": str(s.image_path), "sid": s.sample_id,
                     "gt": [mt.value for mt in s.misleader_types],
                     "mis": bool(s.is_misleading)})
    return recs


def htp_recs() -> List[dict]:
    paths = sorted(glob.glob(str(HTP_IMG_DIR / "*.png"))) + \
            sorted(glob.glob(str(HTP_IMG_DIR / "*.jpg")))
    return [{"img": p, "sid": f"htp_{Path(p).stem}", "gt": [], "mis": False}
            for p in paths]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/idea3")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    from unsloth import FastVisionModel
    from PIL import Image
    print(f"[model] loading FROZEN base {MODEL} (4-bit)", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        MODEL, load_in_4bit=True, use_gradient_checkpointing="unsloth")
    FastVisionModel.for_inference(model); model.eval()
    device = model.device
    chat = processor.apply_chat_template(USER_MSG, add_generation_prompt=True)
    # assert TRULY frozen (no LoRA) — guards against the 06-04 adapter trap
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora" in n.lower())
    assert n_lora == 0, f"expected frozen base but found {n_lora} LoRA params"
    print("[model] confirmed frozen base (0 LoRA params)", flush=True)

    def forward_features(images: List[Any]) -> torch.Tensor:
        inputs = processor(text=[chat] * len(images), images=images,
                           return_tensors="pt", padding=True).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(**inputs, output_hidden_states=True, return_dict=True)
            h = out.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    def extract(recs: List[dict], name: str, out: Path):
        if args.max_samples:
            recs = recs[: args.max_samples]
        n_pos = sum(r["mis"] for r in recs)
        print(f"\n[{name}] {len(recs)} images | pos={n_pos} neg={len(recs)-n_pos}", flush=True)
        feats, kept, n_err = [], [], 0
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(recs), args.batch_size):
                batch = recs[i:i + args.batch_size]
                imgs, ok = [], []
                for r in batch:
                    try:
                        imgs.append(Image.open(r["img"]).convert("RGB")); ok.append(r)
                    except Exception:
                        n_err += 1
                if not ok:
                    continue
                try:
                    f = forward_features(imgs).cpu()
                except Exception:
                    fl, ok2 = [], []
                    for r, im in zip(ok, imgs):
                        try:
                            fl.append(forward_features([im]).cpu()); ok2.append(r)
                        except Exception:
                            n_err += 1
                    if not fl:
                        continue
                    f = torch.cat(fl, 0); ok = ok2
                feats.append(f); kept.extend(ok)
                if (i // args.batch_size) % 50 == 0:
                    print(f"  {len(kept)}/{len(recs)} ({time.time()-t0:.0f}s) err={n_err}", flush=True)
        features = torch.cat(feats, 0)
        torch.save({"features": features, "sample_ids": [r["sid"] for r in kept],
                    "gt_types": [r["gt"] for r in kept],
                    "is_misleading": [r["mis"] for r in kept],
                    "hidden_dim": int(features.shape[-1]), "split": name,
                    "adapter": "", "recipe": "frozen_base_masked_mean_autocast"}, out)
        kp = sum(r["mis"] for r in kept)
        print(f"[{name}] saved {tuple(features.shape)} pos={kp} neg={features.shape[0]-kp} "
              f"err={n_err} -> {out}  ({(time.time()-t0)/60:.1f} min)", flush=True)

    extract(misviz_real_recs("test"), "misviz_real", out_dir / "real_misviz_frozen.pt")
    extract(htp_recs(), "htp", out_dir / "real_htp_frozen.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
