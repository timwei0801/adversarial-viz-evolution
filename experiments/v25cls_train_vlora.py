"""V25-B2 Step 3 — joint LoRA-finetune of the vision encoder + classifier head.

Option A 做法1 (vision-tower LoRA, low-risk/reversible). Moves v25cls OFF the
feature-cache path: the 4-bit Qwen2.5-VL-7B encoder is run LIVE every step with a
vision-tower LoRA attached, mean-pooled to a 3584-d feature, fed to the
warm-started MisleaderClassifierHead, and trained end-to-end with
BCEWithLogitsLoss so BOTH the vision LoRA and the head update on one graph.

Two modes:
  --mode train    : live joint training on Misviz-synth train_small.
  --mode extract  : run the (optionally LoRA'd) encoder over a split and dump
                    cached features in the v25cls_extract_features.py schema, so
                    the UNCHANGED experiments/v25cls_eval.py can score it.

Recipe is byte-compatible with v25cls_extract_features.py (same model, prompt,
full-res images, hidden_states[-1], mean over real tokens) so head_best.pt is a
valid warm-start: a fresh PEFT LoRA has lora_B=0 → epoch-0 features == frozen
cache → epoch-0 val BalAcc must reproduce head_best (~0.629).

Design: docs/analysis/2026-05-29-option-a-step3-design.md

Usage (train):
    CUDA_VISIBLE_DEVICES handled via --gpu.
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/v25cls_train_vlora.py \\
        --mode train --gpu 0 \\
        --head-init outputs/exp25cls/head_v1/head_best.pt \\
        --out-dir outputs/exp25cls_vlora --epochs 12 \\
        --batch-size 2 --grad-accum 4 --vision-lr 1e-5 --head-lr 1e-4

Usage (extract test features with a trained adapter, then canonical eval):
    ... --mode extract --gpu 0 --adapter outputs/exp25cls_vlora/epoch_best/lora_adapter \\
        --split test --out data/v25cls_features_test_vlora.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "extract"), required=True)
    ap.add_argument("--gpu", type=str, default="0", help="CUDA device index")
    ap.add_argument("--seed", type=int, default=42)
    # train
    ap.add_argument("--head-init", type=str,
                    default="outputs/exp25cls/head_v1/head_best.pt",
                    help="Warm-start head checkpoint (REQUIRED for train).")
    ap.add_argument("--out-dir", type=str, default="outputs/exp25cls_vlora")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--vision-lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-train", type=int, default=None, help="Cap train (micro-pilot).")
    ap.add_argument("--train-split", type=str, default="train_small",
                    choices=("train", "train_small"),
                    help="Training split. Default train_small (5522). EXP-3 absolute-"
                         "capacity probe uses 'train' (full 46,164, 8.4x more data).")
    ap.add_argument("--max-val", type=int, default=512, help="Val subset for per-epoch eval.")
    ap.add_argument("--mid-frac-abort", type=float, default=0.10,
                    help="Abort if val mid_frac drops below this (bimodal relapse).")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="Disable Unsloth gradient checkpointing (more VRAM, fallback if "
                         "output_hidden_states loses grad under checkpointing).")
    # extract
    ap.add_argument("--adapter", type=str, default="",
                    help="LoRA adapter dir for extract mode ('' = frozen base).")
    ap.add_argument("--split", type=str, default="test",
                    choices=("train", "train_small", "val", "dev", "test"))
    ap.add_argument("--out", type=str, default="", help="Output .pt for extract mode.")
    ap.add_argument("--max-samples", type=int, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # MUST set device before importing torch/unsloth.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    import unsloth  # noqa: F401  (import before transformers for patches)
    from unsloth import FastVisionModel
    from sklearn.metrics import roc_curve

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.agents.blue_agent.classifier_head import MisleaderClassifierHead
    from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

    MANIFEST = PROJECT_ROOT / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
    IMG_ROOT = PROJECT_ROOT / "data/external/Misviz/extracted"
    MODEL_NAME = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"

    def set_seed(s: int) -> None:
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    set_seed(args.seed)

    # ---- data ----
    def map_misleaders(raw: List[str]) -> List[str]:
        out, seen = [], set()
        for r in raw or []:
            mt = EXTERNAL_MISLEADER_MAP.get(r)
            if mt is not None and mt.value not in seen:
                seen.add(mt.value); out.append(mt.value)
        return out

    def build_records(split: str, max_n: Optional[int],
                      cap_seed: Optional[int] = None) -> List[Dict[str, Any]]:
        manifest = json.loads(MANIFEST.read_text())
        recs: List[Dict[str, Any]] = []
        missing = 0
        for rec in manifest:
            if rec.get("split") != split:
                continue
            img_path = IMG_ROOT / rec.get("image_path", "")
            if not img_path.exists():
                missing += 1
                continue
            raw_ml = rec.get("misleader") or []
            gt = map_misleaders(raw_ml)
            recs.append({
                "img_path": str(img_path),
                "sid": f"misviz_synth_{rec['table_id']}_v{rec.get('variant', 0)}",
                "gt_types": gt,
                "is_misleading": bool(raw_ml) and bool(gt),
            })
        print(f"[data] split={split}: {len(recs)} usable ({missing} missing imgs)", flush=True)
        if max_n and max_n < len(recs):
            if cap_seed is not None:
                # The manifest is class-ordered (positives first), so a first-N
                # slice would be all-positive and useless for FPR/selection.
                # Deterministic random subset keeps class balance.
                recs = random.Random(cap_seed).sample(recs, max_n)
                print(f"[data]   random-sampled to {len(recs)} (seed={cap_seed}, "
                      f"pos={sum(r['is_misleading'] for r in recs)})", flush=True)
            else:
                recs = recs[:max_n]  # first-N: index-aligned with cache (extract/parity)
                print(f"[data]   capped first-N to {len(recs)}", flush=True)
        return recs

    # ---- model loading ----
    use_ckpt = False if args.no_grad_ckpt else "unsloth"

    def load_base(adapter: str = "") -> tuple:
        src = adapter if adapter else MODEL_NAME
        print(f"[model] loading {src} (4-bit, grad_ckpt={use_ckpt})", flush=True)
        model, processor = FastVisionModel.from_pretrained(
            src, load_in_4bit=True, use_gradient_checkpointing=use_ckpt,
        )
        return model, processor

    # The chat template is identical for every sample (image placeholder + fixed
    # text), matching v25cls_extract_features.py exactly.
    USER_MSG = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]

    def forward_features(model, processor, images: List[Any], device) -> torch.Tensor:
        """image batch -> (B, 3584) float32 features (masked-mean of hidden_states[-1]).

        The encoder forward runs under bf16 autocast. With a vision LoRA attached,
        the adapter path is fp32 and would otherwise promote intermediate vision
        activations to fp32 and collide with the bf16 base merger weights
        (RuntimeError: mat1/mat2 dtype mismatch). Autocast is also how Unsloth's
        SFTTrainer runs the forward, so this matches the training convention and
        keeps the frozen (delta-0) features close to the cached extraction.
        """
        chat = processor.apply_chat_template(USER_MSG, add_generation_prompt=True)
        inputs = processor(text=[chat] * len(images), images=images,
                           return_tensors="pt", padding=True).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(**inputs, output_hidden_states=True, return_dict=True)
            h = out.hidden_states[-1]                       # (B, seq, 3584)
            mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)  # (B, seq, 1)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    def open_images(recs: List[Dict[str, Any]]) -> List[Any]:
        # Full resolution, no resize — matches the extraction recipe exactly.
        return [Image.open(r["img_path"]).convert("RGB") for r in recs]

    def metrics_from_scores(max_scores: "np.ndarray", actuals: "np.ndarray",
                            thr: float = 0.5) -> Dict[str, float]:
        pred = (max_scores >= thr).astype(np.int64)
        tp = int(((pred == 1) & (actuals == 1)).sum())
        fp = int(((pred == 1) & (actuals == 0)).sum())
        tn = int(((pred == 0) & (actuals == 0)).sum())
        fn = int(((pred == 0) & (actuals == 1)).sum())
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (tn + fp) if (tn + fp) else 0.0
        balacc = (rec + 1 - fpr) / 2
        mid = float(((max_scores >= 0.2) & (max_scores < 0.7)).mean())
        try:
            fa, ta, _ = roc_curve(actuals, max_scores)
            auc = float(np.trapz(ta, fa)) if fa[0] < fa[-1] else float(np.trapz(ta[::-1], fa[::-1]))
            j_arr = ta - fa
            bi = int(j_arr.argmax())
            best_balacc = float((ta[bi] + 1 - fa[bi]) / 2)
            best_j = float(ta[bi] - fa[bi])
        except Exception:
            auc = best_balacc = best_j = 0.0
        return {"balacc": balacc, "youden_j": rec - fpr, "recall": rec, "fpr": fpr,
                "mid_frac": mid, "auc": auc, "best_balacc": best_balacc,
                "best_j": best_j, "tp": tp, "fp": fp, "tn": tn, "fn": fn}

    @torch.no_grad()
    def eval_split(model, processor, head, recs, device, bs: int) -> Dict[str, float]:
        # Encoder is left in for_training() state, but under no_grad the
        # gradient-checkpointing recompute path is inert and — with
        # lora_dropout=0.0 (default) + Qwen attention_dropout=0.0 — the forward
        # is deterministic/dropout-free, so eval matches for_inference numerically.
        # (If --lora-dropout > 0 is ever used, switch the encoder to eval here.)
        head.eval()
        max_scores, actuals = [], []
        for i in range(0, len(recs), bs):
            batch = recs[i:i + bs]
            imgs = open_images(batch)
            feats = forward_features(model, processor, imgs, device)
            probs = head.forward(feats).cpu().numpy()   # (b, 28)
            max_scores.extend(probs.max(axis=1).tolist())
            actuals.extend([int(r["is_misleading"]) for r in batch])
        head.train()
        return metrics_from_scores(np.array(max_scores), np.array(actuals, dtype=np.int64))

    device = torch.device("cuda")

    # ============================ EXTRACT MODE ============================
    if args.mode == "extract":
        assert args.out, "--out required for extract mode"
        model, processor = load_base(args.adapter)
        if args.adapter:
            # Guard against a typo'd path silently producing FROZEN-base features
            # mislabelled as adapter output (silent-bug class).
            n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora" in n.lower())
            assert n_lora > 0, f"--adapter given but NO LoRA params attached: {args.adapter}"
            print(f"[extract] adapter attached: {n_lora:,} LoRA params from {args.adapter}", flush=True)
        FastVisionModel.for_inference(model)
        model.eval()
        recs = build_records(args.split, args.max_samples)
        feats_all: List[torch.Tensor] = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(recs), args.batch_size):
                batch = recs[i:i + args.batch_size]
                imgs = open_images(batch)
                feats = forward_features(model, processor, imgs, device)
                feats_all.append(feats.cpu())
                if (i // args.batch_size) % 50 == 0:
                    el = time.time() - t0
                    print(f"  extract {i+len(batch)}/{len(recs)} ({el:.0f}s)", flush=True)
        features = torch.cat(feats_all, dim=0)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "features": features,
            "sample_ids": [r["sid"] for r in recs],
            "gt_types": [r["gt_types"] for r in recs],
            "is_misleading": [r["is_misleading"] for r in recs],
            "hidden_dim": int(features.shape[-1]),
            "split": args.split,
            "n_total_in_split": len(recs),
            "adapter": args.adapter,
        }, out_path)
        print(f"[extract] saved {tuple(features.shape)} -> {out_path}", flush=True)
        return 0

    # ============================= TRAIN MODE =============================
    assert Path(args.head_init).exists(), f"head-init not found: {args.head_init}"
    model, processor = load_base("")
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=False,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", random_state=args.seed,
    )
    FastVisionModel.for_training(model, use_gradient_checkpointing=use_ckpt)
    lora_params = [p for _, p in model.named_parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    print(f"[lora] trainable LoRA params: {n_lora:,} across {len(lora_params)} tensors", flush=True)
    assert n_lora > 0, "No trainable LoRA params — get_peft_model wiring failed."

    # Head warm-start.
    blob = torch.load(args.head_init, weights_only=False, map_location="cpu")
    head = MisleaderClassifierHead(hidden_dim=blob["hidden_dim"], mlp_dim=blob["mlp_dim"],
                                   p_dropout=blob.get("p_dropout", 0.1))
    head.load_state_dict(blob["head_state_dict"])
    head = head.to(device).float()
    print(f"[head] warm-started from {args.head_init} "
          f"(hidden={blob['hidden_dim']} mlp={blob['mlp_dim']} ep={blob.get('epoch')})", flush=True)

    train_recs = build_records(args.train_split, args.max_train, cap_seed=args.seed)
    val_recs = build_records("val", args.max_val, cap_seed=args.seed)

    # pos_weight from train labels (== v25cls_train_head.compute_pos_weights).
    labels = MisleaderClassifierHead.build_targets([r["gt_types"] for r in train_recs], device="cpu")
    pos = labels.sum(dim=0); neg = labels.shape[0] - pos
    pos_weight = torch.where(pos > 0, neg / pos.clamp(min=1.0), torch.tensor(1.0)).clamp(1.0, 50.0).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optim = torch.optim.AdamW([
        {"params": lora_params, "lr": args.vision_lr},
        {"params": list(head.parameters()), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[train] {len(train_recs)} train / {len(val_recs)} val | bs={args.batch_size} "
          f"accum={args.grad_accum} vlr={args.vision_lr} hlr={args.head_lr} "
          f"epochs={args.epochs}", flush=True)

    def save_epoch(ep: int, vm: Dict[str, float]) -> str:
        ep_dir = out_dir / f"epoch_{ep}"; (ep_dir / "lora_adapter").mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ep_dir / "lora_adapter"))
        processor.save_pretrained(str(ep_dir / "lora_adapter"))
        torch.save({  # head_best.pt-compatible blob for v25cls_eval.py
            "head_state_dict": head.state_dict(), "hidden_dim": blob["hidden_dim"],
            "mlp_dim": blob["mlp_dim"], "p_dropout": blob.get("p_dropout", 0.1),
            "epoch": ep, "val_metrics": vm,
        }, ep_dir / "head.pt")
        return str(ep_dir)

    # Epoch 0 sanity eval (LoRA delta == 0 → must reproduce baseline ~0.629).
    vm0 = eval_split(model, processor, head, val_recs, device, args.batch_size)
    print(f"[epoch 0 / warm-start] val BalAcc={vm0['balacc']:.4f} AUC={vm0['auc']:.4f} "
          f"J={vm0['youden_j']:+.4f} mid_frac={vm0['mid_frac']:.3f} "
          f"recall={vm0['recall']:.3f} FPR={vm0['fpr']:.3f}", flush=True)

    history: List[Dict[str, Any]] = [{"epoch": 0, "warm_start": True, **vm0}]
    best_balacc, best_dir, best_ep = -1.0, None, -1
    ep_dir = None
    aborted = False

    for ep in range(1, args.epochs + 1):
        head.train()
        order = list(range(len(train_recs)))
        random.shuffle(order)
        ep_loss, n_steps, n_micro_done = 0.0, 0, 0
        lora_gn_sum = head_gn_sum = 0.0
        optim.zero_grad()
        t0 = time.time()
        micro = 0
        for bstart in range(0, len(order), args.batch_size):
            idxs = order[bstart:bstart + args.batch_size]
            batch = [train_recs[k] for k in idxs]
            try:
                imgs = open_images(batch)
                feats = forward_features(model, processor, imgs, device)
                targets = MisleaderClassifierHead.build_targets(
                    [r["gt_types"] for r in batch], device=device)
                logits = head.forward_logits(feats)
                loss = loss_fn(logits, targets) / args.grad_accum
                loss.backward()
                ep_loss += float(loss.detach()) * args.grad_accum
                micro += 1; n_micro_done += 1
            except torch.cuda.OutOfMemoryError as e:
                print(f"  [OOM] batch {bstart} (micro={micro}) — {e}", flush=True)
                # Salvage already-accumulated grads as a smaller step rather than
                # discarding the work; then reset the accumulation window.
                if micro > 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
                    torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                    optim.step(); n_steps += 1
                optim.zero_grad(); micro = 0
                torch.cuda.empty_cache()
                continue
            if micro >= args.grad_accum:
                lora_gn = float(torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip))
                head_gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip))
                optim.step(); optim.zero_grad()
                lora_gn_sum += lora_gn; head_gn_sum += head_gn
                n_steps += 1; micro = 0
        # flush trailing micro-batch
        if micro > 0:
            lora_gn = float(torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip))
            head_gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip))
            optim.step(); optim.zero_grad()
            lora_gn_sum += lora_gn; head_gn_sum += head_gn; n_steps += 1

        ep_time = time.time() - t0
        vm = eval_split(model, processor, head, val_recs, device, args.batch_size)
        rec = {"epoch": ep, "train_loss": ep_loss / max(1, n_micro_done),
               "lora_grad_norm": lora_gn_sum / max(1, n_steps),
               "head_grad_norm": head_gn_sum / max(1, n_steps),
               "epoch_time_s": ep_time, **vm}
        history.append(rec)
        print(f"[epoch {ep:2d}/{args.epochs}] loss={rec['train_loss']:.4f} "
              f"val_BalAcc={vm['balacc']:.4f} AUC={vm['auc']:.4f} bestJ_BalAcc={vm['best_balacc']:.4f} "
              f"J={vm['youden_j']:+.4f} mid_frac={vm['mid_frac']:.3f} "
              f"rec={vm['recall']:.3f} FPR={vm['fpr']:.3f} | "
              f"lora_gn={rec['lora_grad_norm']:.3f} head_gn={rec['head_grad_norm']:.3f} "
              f"{ep_time/60:.1f}m", flush=True)

        ep_dir = save_epoch(ep, vm)
        # Best by BalAcc among bimodality-healthy epochs.
        if vm["mid_frac"] >= 0.15 and vm["balacc"] > best_balacc:
            best_balacc, best_dir, best_ep = vm["balacc"], ep_dir, ep

        # Anti-bimodal abort.
        if vm["mid_frac"] < args.mid_frac_abort:
            print(f"  *** ABORT: mid_frac {vm['mid_frac']:.3f} < {args.mid_frac_abort} "
                  f"— bimodality relapsing. Stopping. ***", flush=True)
            aborted = True
            break

    # If no epoch was bimodality-healthy (mid_frac>=0.15), fall back to the last
    # saved epoch so the extract/eval step still has a concrete adapter.
    if best_dir is None and ep_dir is not None:
        best_dir = ep_dir
        print(f"[train] no mid_frac>=0.15 epoch — best_dir falls back to last "
              f"epoch dir {best_dir} (aborted={aborted})", flush=True)
    # Materialise epoch_best -> chosen dir (matches the documented eval command).
    if best_dir:
        link = out_dir / "epoch_best"
        try:
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(Path(best_dir).resolve(), target_is_directory=True)
            print(f"[train] epoch_best -> {best_dir}", flush=True)
        except OSError as e:
            print(f"[train] symlink epoch_best failed ({e}); use best_dir from history.json", flush=True)

    summary = {
        "best_epoch": best_ep, "best_val_balacc": best_balacc, "best_dir": best_dir,
        "aborted": aborted, "epochs_run": history[-1]["epoch"],
        "args": vars(args), "history": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[train] done. best_epoch={best_ep} best_val_BalAcc={best_balacc:.4f} "
          f"best_dir={best_dir} aborted={aborted}", flush=True)
    print(f"[train] history -> {out_dir / 'history.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
