"""Build a FRESH zero-init vision-tower LoRA adapter on the base v25cls encoder.

exp28 / Step E2 pre-flight. The online vision-LoRA path (HeadInferenceServer +
trainer._train_head_step_online_joint) REQUIRES a vision LoRA to be attached at
server construction (encoder_adapter_path -> _use_autocast=True). For the CLEAN
CONTROL vs Step E we do NOT want to warm-start from the offline Step-3 critic
(AUC 0.801) — we want the eyes to start at the FROZEN baseline and learn online.

A freshly PEFT-applied LoRA has lora_B = 0, so the encoder delta is exactly 0 and
the epoch-0 features are byte-equivalent to the frozen cache (the same invariant
v25cls_train_vlora.py relies on: "fresh PEFT LoRA -> lora_B=0 -> epoch-0 == frozen
-> epoch-0 BalAcc reproduces head_best ~0.629").

The get_peft_model call mirrors experiments/v25cls_train_vlora.py:284-292 EXACTLY
(r=8, alpha=16, dropout=0, finetune_vision=True / language=False / attn+mlp=True,
bias=none, random_state=42) so the recipe is identical to the validated Step-3 one.

Usage:
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python experiments/make_fresh_vision_lora.py \\
        --gpu 1 --out-dir outputs/exp28_fresh_vision_lora/lora_adapter
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="1", help="CUDA device index")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument(
        "--out-dir", type=str,
        default="outputs/exp28_fresh_vision_lora/lora_adapter",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # MUST set device before importing torch/unsloth.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import random
    import numpy as np
    import torch
    import unsloth  # noqa: F401  (import before transformers for patches)
    from unsloth import FastVisionModel

    MODEL_NAME = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(f"[fresh-lora] loading base {MODEL_NAME} (4-bit, gpu={args.gpu})", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        MODEL_NAME, load_in_4bit=True, use_gradient_checkpointing=False,
    )

    # EXACT mirror of v25cls_train_vlora.py:284-292 (Step-3 validated recipe).
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=False,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", random_state=args.seed,
    )

    lora_named = [(n, p) for n, p in model.named_parameters() if "lora" in n.lower()]
    n_lora = sum(p.numel() for _, p in lora_named)
    print(f"[fresh-lora] LoRA params: {n_lora:,} across {len(lora_named)} tensors", flush=True)
    assert n_lora > 0, "No LoRA params — get_peft_model wiring failed."

    # Invariant: lora_B must be all-zero (PEFT default init) so encoder delta == 0.
    b_abs_sum = 0.0
    n_b = 0
    for n, p in lora_named:
        if "lora_B" in n or "lora_b" in n:
            b_abs_sum += float(p.detach().abs().sum().item())
            n_b += 1
    print(f"[fresh-lora] lora_B tensors={n_b}  sum|lora_B|={b_abs_sum:.6g} "
          f"(must be 0 -> zero encoder delta -> epoch-0 == frozen baseline)", flush=True)
    assert n_b > 0, "No lora_B params found — cannot verify zero-init."
    assert b_abs_sum == 0.0, (
        f"lora_B is NOT zero (sum|B|={b_abs_sum}); fresh adapter would NOT "
        f"reproduce the frozen baseline at epoch 0."
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    cfg = out_dir / "adapter_config.json"
    weights = list(out_dir.glob("adapter_model*"))
    print(f"[fresh-lora] saved adapter -> {out_dir}", flush=True)
    print(f"[fresh-lora]   adapter_config.json exists: {cfg.exists()}", flush=True)
    print(f"[fresh-lora]   weights: {[w.name for w in weights]}", flush=True)
    print("[fresh-lora] DONE — zero-init vision-LoRA ready for exp28.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
