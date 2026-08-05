"""Option A Step 0 smoke — head-based Red r_learnability reward end-to-end.

Validates the integration math for the Step 1 GRPO retrofit:
  1. Load the trained v25cls classifier head (``head_best.pt``).
  2. Pick 5 real Misviz test images that simulate Red rollouts spanning
     the GT spectrum (clean + 4 misleading types).
  3. Extract vision features via the frozen Qwen2.5-VL-7B encoder using
     the same recipe as ``v25cls_extract_features.py``.
  4. Run head forward → ``s ∈ [0,1]^{28}`` → ``confidence = max(s)``.
  5. Plug ``confidence`` into the Red ``r_learnability`` formula from
     ``lora_subprocess_worker_grpo_red.py:986-994`` (default
     ``detection_threshold = 0.4``) and print the resulting reward.
  6. Print per-GT-type score (the Step 2 candidate shaping signal).

Acceptance criteria (Step 0 gate, see docs/analysis/2026-05-28-option-a-step0-design.md §4):
  - All 5 ``confidence`` values in [0.0, 1.0]
  - Not bimodal — at least one confidence in (0.2, 0.7)
  - No exact 0.0 / 1.0 degeneracies
  - The clean sample's max-score is lower than the misleading samples' median

Usage:
    PYTHONPATH=/tmp/nvml_shim_path \
      /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/v25cls_grpo_reward_smoke.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP


MANIFEST_PATH = PROJECT_ROOT / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
IMG_ROOT = PROJECT_ROOT / "data/external/Misviz/extracted"
HEAD_CKPT = PROJECT_ROOT / "outputs/exp25cls/head_v1/head_best.pt"
OUT_JSON = PROJECT_ROOT / "experiments/results/v25cls_grpo_reward_smoke.json"


def _pick_samples() -> List[Tuple[str, Path, List[str]]]:
    """Pick 5 representative Misviz test samples: 1 clean + 4 misleading."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    test = [r for r in manifest if r.get("split") == "test"]

    selections = [
        ("clean", lambda r: not r.get("misleader")),
        ("truncated_axis", lambda r: "TRUNCATED_AXIS" in r.get("image_path", "")),
        ("dual_axis_manipulation", lambda r: "DUAL_AXIS" in r.get("image_path", "")),
        ("3d_distortion", lambda r: "THREE_D" in r.get("image_path", "")),
        ("inverted_axis", lambda r: "INVERTED_AXIS" in r.get("image_path", "")),
    ]
    out: List[Tuple[str, Path, List[str]]] = []
    for label, pred in selections:
        match = next(
            (
                r for r in test
                if pred(r) and (IMG_ROOT / r["image_path"]).exists()
            ),
            None,
        )
        if match:
            raw = match.get("misleader") or []
            mapped = [
                EXTERNAL_MISLEADER_MAP[s].value
                for s in raw
                if s in EXTERNAL_MISLEADER_MAP
            ]
            out.append((label, IMG_ROOT / match["image_path"], mapped))
    return out


def _r_learnability(blue_conf: float, detection_threshold: float = 0.4) -> float:
    """Replicate the ``step`` learnability shape from
    ``lora_subprocess_worker_grpo_red.py:986-994``.

    if blue_conf < detection_threshold: 1.0
    else:                               max(0, 1 - (conf - thr) / (1 - thr))
    """
    if blue_conf < detection_threshold:
        return 1.0
    span = max(1e-6, 1.0 - detection_threshold)
    return max(0.0, 1.0 - (blue_conf - detection_threshold) / span)


def main() -> int:
    print("Option A Step 0 smoke — head-based Red reward")
    print("=" * 60)

    # --- 1. Load trained head ---
    print(f"\n[1] Loading trained head: {HEAD_CKPT}", flush=True)
    if not HEAD_CKPT.exists():
        print(f"  FAIL: checkpoint missing at {HEAD_CKPT}")
        return 1
    blob = torch.load(HEAD_CKPT, weights_only=False, map_location="cpu")
    head = MisleaderClassifierHead(
        hidden_dim=blob["hidden_dim"],
        mlp_dim=blob["mlp_dim"],
        p_dropout=blob.get("p_dropout", 0.1),
    )
    head.load_state_dict(blob["head_state_dict"])
    head.eval()
    print(f"  hidden_dim={head.hidden_dim} mlp_dim={head.mlp_dim} "
          f"N_TYPES={head.N_TYPES}")
    print(f"  trained-head state_dict keys = {len(blob['head_state_dict'])} tensors")

    # --- 2. Pick 5 samples (simulate Red rollouts that landed at known GT) ---
    print("\n[2] Picking 5 Misviz test samples (as if produced by Red)...",
          flush=True)
    samples = _pick_samples()
    if len(samples) < 5:
        print(f"  WARN: only picked {len(samples)} samples; will continue.")
    for label, path, gt in samples:
        print(f"    - {label}: gt={gt} path={path.name}")

    # --- 3. Load frozen Qwen2.5-VL-7B vision encoder ---
    print("\n[3] Loading frozen Qwen2.5-VL-7B-Instruct (4-bit)...", flush=True)
    try:
        from unsloth import FastVisionModel
        from PIL import Image
        model, processor = FastVisionModel.from_pretrained(
            "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
        model.eval()
        print(f"  encoder loaded on device={model.device}")
    except Exception as exc:  # pragma: no cover — runtime infra
        print(f"  FAIL loading encoder: {exc!r}")
        traceback.print_exc()
        return 1

    # Push head onto same device as encoder for the final matmul.
    head_device = model.device
    head.to(head_device)

    # --- 4. Per-sample: features → head → confidence → r_learnability ---
    user_msg = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this chart."},
        ]}
    ]
    chat_template = processor.apply_chat_template(
        user_msg, add_generation_prompt=True
    )

    print("\n[4] Per-attack inference (extract → head → confidence → reward)...",
          flush=True)
    rows = []
    for label, path, gt in samples:
        try:
            image = Image.open(path).convert("RGB")
            inputs = processor(
                text=[chat_template], images=[image],
                return_tensors="pt", padding=True,
            ).to(model.device)
            with torch.no_grad():
                out = model(**inputs, output_hidden_states=True, return_dict=True)
                pooled = out.hidden_states[-1].mean(dim=1).float()  # (1, hidden_dim)
                probs = head.forward(pooled).squeeze(0).cpu()  # (N_TYPES,)

            max_idx = int(probs.argmax().item())
            confidence = float(probs[max_idx].item())
            r_learn = _r_learnability(confidence, detection_threshold=0.4)

            gt_scores = {
                t: float(probs[head.type_to_index[t]].item())
                for t in gt
                if t in head.type_to_index
            }

            top3 = [
                (head.type_names[i], float(probs[i].item()))
                for i in probs.argsort(descending=True)[:3].tolist()
            ]

            row = {
                "label": label,
                "path": str(path),
                "gt_types": gt,
                "confidence_maxscore": confidence,
                "top3": top3,
                "gt_per_type_scores": gt_scores,
                "r_learnability_at_thr_0.4": r_learn,
                "is_clean_gt": len(gt) == 0,
            }
            rows.append(row)
            print(
                f"  {label:30s}  conf={confidence:.4f}  "
                f"r_learn={r_learn:.4f}  top1={top3[0][0]}({top3[0][1]:.3f})"
            )
            if gt_scores:
                gt_str = ", ".join(f"{t}={s:.3f}" for t, s in gt_scores.items())
                print(f"    GT scores: {gt_str}")
        except Exception as exc:
            print(f"  FAIL on {label}: {exc!r}")
            traceback.print_exc()
            return 1

    # --- 5. Acceptance criteria gate ---
    print("\n[5] Acceptance criteria check")
    conf_values = [r["confidence_maxscore"] for r in rows]
    n_in_range = sum(1 for c in conf_values if 0.0 <= c <= 1.0)
    n_middle = sum(1 for c in conf_values if 0.2 < c < 0.7)
    n_degenerate = sum(1 for c in conf_values if c == 0.0 or c == 1.0)
    clean_conf = next(
        (r["confidence_maxscore"] for r in rows if r["is_clean_gt"]),
        None,
    )
    misleading_confs = [
        r["confidence_maxscore"] for r in rows if not r["is_clean_gt"]
    ]
    median_mis = (
        sorted(misleading_confs)[len(misleading_confs) // 2]
        if misleading_confs else None
    )

    print(f"  conf values: {[round(c, 4) for c in conf_values]}")
    print(f"  in [0,1]: {n_in_range}/{len(conf_values)}")
    print(f"  middle (0.2, 0.7): {n_middle}/{len(conf_values)}")
    print(f"  degenerate (0.0/1.0): {n_degenerate}/{len(conf_values)}")
    print(f"  clean conf: {clean_conf}  |  misleading median: {median_mis}")

    checks = {
        "all_in_range": n_in_range == len(conf_values),
        "non_bimodal_has_middle": n_middle >= 1,
        "no_degenerate_extremes": n_degenerate == 0,
        "clean_lower_than_misleading_median": (
            clean_conf is None or median_mis is None or clean_conf < median_mis
        ),
    }
    all_pass = all(checks.values())
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    # --- 6. Write summary JSON ---
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "PASS" if all_pass else "FAIL",
        "n_samples": len(rows),
        "head_ckpt": str(HEAD_CKPT),
        "head": {
            "hidden_dim": head.hidden_dim,
            "mlp_dim": head.mlp_dim,
            "n_types": head.N_TYPES,
        },
        "detection_threshold": 0.4,
        "rows": rows,
        "acceptance_checks": checks,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote: {OUT_JSON}")

    print("\n" + "=" * 60)
    print(f"Option A Step 0 smoke: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
