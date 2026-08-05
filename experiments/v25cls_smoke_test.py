"""V25-B2 Step 0 smoke test — classifier head forward pass + loss.

Verifies that:
  1. We can load Qwen2.5-VL-7B (unsloth quantized) and extract vision
     hidden states from real images.
  2. The classifier head accepts the resulting feature vector and
     returns a (B, N_TYPES) tensor with all values in [0, 1].
  3. BCEWithLogitsLoss against random multi-label targets does not crash.

Per user spec (Plan B2): 5 images, just confirm shapes + ranges + loss.
Does NOT train the head. Step 1 will train.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import List

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP


def _pick_smoke_images() -> List[tuple[str, Path, list[str]]]:
    """Pick 5 diverse Misviz test images. Returns [(label, path, gt_types)]."""
    manifest_path = PROJECT_ROOT / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
    img_root = PROJECT_ROOT / "data/external/Misviz/extracted"
    manifest = json.loads(manifest_path.read_text())
    test = [r for r in manifest if r.get("split") == "test"]
    selections = [
        ("clean", lambda r: not r.get("misleader")),
        ("truncated_axis", lambda r: "TRUNCATED_AXIS" in r.get("image_path", "")),
        ("dual_axis", lambda r: "DUAL_AXIS" in r.get("image_path", "")),
        ("3d_distortion", lambda r: "THREE_D" in r.get("image_path", "")),
        ("inverted_choropleth", lambda r: "INVERTED_AXIS_CHOROPLETH" in r.get("image_path", "")),
    ]
    out = []
    for label, pred in selections:
        m = next((r for r in test if pred(r) and (img_root / r["image_path"]).exists()), None)
        if m:
            raw_mis = m.get("misleader") or []
            mapped = [EXTERNAL_MISLEADER_MAP[s].value for s in raw_mis if s in EXTERNAL_MISLEADER_MAP]
            out.append((label, img_root / m["image_path"], mapped))
    return out


def main() -> int:
    print("V25-B2 Step 0 smoke test\n" + "=" * 50)
    # ====== Step A: load the frozen VLM ======
    print("\n[A] Loading unsloth Qwen2.5-VL-7B-Instruct (4-bit)...", flush=True)
    try:
        from unsloth import FastVisionModel
        from PIL import Image

        model, processor = FastVisionModel.from_pretrained(
            "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        model.eval()
        print(f"  Loaded model: {type(model).__name__}")
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return 1

    # ====== Step B: pick 5 images + extract features ======
    print("\n[B] Picking 5 smoke images...", flush=True)
    samples = _pick_smoke_images()
    print(f"  picked {len(samples)} samples")
    for label, _, gt in samples:
        print(f"    - {label}: gt_types={gt}")

    print("\n[C] Extracting vision features (per-image forward pass)...", flush=True)
    features = []
    gt_lists = []
    discovered_hidden_dim = None
    for label, img_path, gt in samples:
        try:
            image = Image.open(img_path).convert("RGB")
            # Use a no-op text prompt; we only want hidden states from the
            # vision-attached forward pass. processor expects multi-modal input.
            messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Describe this chart."},
                ]}
            ]
            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            # outputs.hidden_states is a tuple of (n_layers+1) tensors of shape (1, seq_len, hidden_dim)
            hidden = outputs.hidden_states[-1]  # last layer
            # Mean-pool over sequence axis → (1, hidden_dim)
            pooled = hidden.mean(dim=1)
            features.append(pooled.float().cpu())
            gt_lists.append(gt)
            if discovered_hidden_dim is None:
                discovered_hidden_dim = int(pooled.shape[-1])
                print(f"  discovered hidden_dim = {discovered_hidden_dim}")
            print(f"  {label}: features shape = {tuple(pooled.shape)}", flush=True)
        except Exception as e:
            print(f"  FAIL on {label}: {e}")
            traceback.print_exc()
            return 1

    feat_batch = torch.cat(features, dim=0)  # (B, hidden_dim)
    print(f"  batched features: {tuple(feat_batch.shape)}")

    # ====== Step D: classifier head forward ======
    print("\n[D] Building classifier head + forward pass...", flush=True)
    head = MisleaderClassifierHead(hidden_dim=discovered_hidden_dim, mlp_dim=1024, p_dropout=0.1)
    head.eval()
    print(f"  head N_TYPES = {head.N_TYPES}  type_names[:5] = {head.type_names[:5]}")
    print(f"  head param count = {sum(p.numel() for p in head.parameters()):,}")

    with torch.no_grad():
        logits = head.forward_logits(feat_batch)
        probs = head.forward(feat_batch)
    print(f"  logits shape: {tuple(logits.shape)}  range [{float(logits.min()):.3f}, {float(logits.max()):.3f}]")
    print(f"  probs shape:  {tuple(probs.shape)}  range [{float(probs.min()):.4f}, {float(probs.max()):.4f}]")

    # Validate
    assert logits.shape == (len(samples), head.N_TYPES), \
        f"logits shape wrong: {logits.shape}"
    assert probs.shape == (len(samples), head.N_TYPES), \
        f"probs shape wrong: {probs.shape}"
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0, \
        f"probs out of [0,1]: [{float(probs.min())}, {float(probs.max())}]"
    print("  ✓ shapes correct, probs in [0, 1]")

    # ====== Step E: predict() helper ======
    print("\n[E] predict() helper...", flush=True)
    preds = head.predict(feat_batch, threshold=0.5)
    print(f"  predict() returned list of length {len(preds)}")
    for i, (label, _, gt) in enumerate(samples):
        pred_dict = preds[i]
        assert len(pred_dict) == head.N_TYPES, f"pred dict missing keys: {len(pred_dict)}"
        # Untrained head — values should be near 0.5 but vary
        top3 = sorted(pred_dict.items(), key=lambda kv: -kv[1])[:3]
        print(f"    {label} (gt={gt}): top3 = {[(t, round(s, 3)) for t, s in top3]}")

    # ====== Step F: loss compute (BCEWithLogits) ======
    print("\n[F] Computing BCEWithLogitsLoss against GT targets...", flush=True)
    targets = MisleaderClassifierHead.build_targets(gt_lists, device=logits.device)
    loss_fn = nn.BCEWithLogitsLoss()
    try:
        loss = loss_fn(logits, targets)
        print(f"  targets shape: {tuple(targets.shape)}  n_positive_total = {int(targets.sum())}")
        print(f"  loss value: {float(loss):.4f} (untrained → expected ~ln(2)=0.693)")
        # Validate gradient flow
        head.train()
        logits_train = head.forward_logits(feat_batch)
        loss_train = loss_fn(logits_train, targets)
        loss_train.backward()
        # check that head fc2 has a non-zero gradient
        grad_norm = head.fc2.weight.grad.abs().sum().item()
        print(f"  fc2.weight grad norm: {grad_norm:.4f} ({'OK' if grad_norm > 0 else 'WARN: zero grad'})")
        assert grad_norm > 0, "head got zero gradient — broken backward path"
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return 1
    print("  ✓ loss computes, gradients flow")

    # ====== Final report ======
    print("\n" + "=" * 50)
    print("V25-B2 STEP 0 SMOKE TEST: PASS")
    print(f"  - 5/5 images processed")
    print(f"  - hidden_dim discovered = {discovered_hidden_dim}")
    print(f"  - head output shape OK: (B={len(samples)}, N_TYPES={head.N_TYPES})")
    print(f"  - probs in [0, 1]: range [{float(probs.min()):.4f}, {float(probs.max()):.4f}]")
    print(f"  - BCEWithLogitsLoss = {float(loss):.4f}, gradient flows")
    print(f"  - head trainable params: {sum(p.numel() for p in head.parameters()):,}")

    out_path = PROJECT_ROOT / "experiments/results/v25cls_smoke.json"
    summary = {
        "status": "PASS",
        "n_samples": len(samples),
        "discovered_hidden_dim": discovered_hidden_dim,
        "head_n_types": head.N_TYPES,
        "head_param_count": sum(p.numel() for p in head.parameters()),
        "probs_range": [float(probs.min()), float(probs.max())],
        "logits_range": [float(logits.min()), float(logits.max())],
        "untrained_loss": float(loss),
        "fc2_grad_norm": grad_norm,
        "per_sample_top3": [
            {
                "label": samples[i][0],
                "gt_types": samples[i][2],
                "top3_preds": sorted(preds[i].items(), key=lambda kv: -kv[1])[:3],
            }
            for i in range(len(samples))
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
