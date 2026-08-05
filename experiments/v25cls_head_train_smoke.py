"""Option A Step 2 smoke — in-process HeadInferenceServer BCE training round.

Validates the new ``HeadInferenceServer.train_step / save_head /
eval_on_cached_features / extract_features_from_images`` API surface
end-to-end **without** running a full dual-GRPO epoch:

  1. Spin up ``HeadInferenceServer`` (loads encoder + head_best.pt on GPU 0).
  2. Pick 4 real Misviz test images simulating "Red attacks" + their GT
     misleader-type labels.
  3. Extract features via the server's encoder (.extract_features_from_images).
  4. Sample 4 Misviz train-pool feature rows from the cached .pt file.
  5. Run ONE BCEWithLogitsLoss + AdamW step on the head via .train_step.
  6. Quick-eval the updated head on the cached Misviz TEST features.
  7. Save the updated head via .save_head.
  8. Reload the saved file into a fresh head object and re-eval — confirm
     the saved tensor round-trips byte-identical evaluation.

Acceptance gates:
  - extract / train_step / save_head / eval_on_cached_features all succeed
  - loss is finite + grad_norm > 0
  - per-epoch quick BalAcc is in [0.40, 0.85] (sanity bracket — one step
    on tiny n=8 batch shouldn't dynamite the SFT'd head's BalAcc)
  - round-trip save → load → re-eval BalAcc deltas < 1e-4
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.classifier_head import MisleaderClassifierHead
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP
from src.training.blue_inference_server_head import HeadInferenceServer


HEAD_CKPT = PROJECT_ROOT / "outputs/exp25cls/head_v1/head_best.pt"
MISVIZ_MANIFEST = PROJECT_ROOT / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
MISVIZ_IMG_ROOT = PROJECT_ROOT / "data/external/Misviz/extracted"
TRAIN_CACHE = PROJECT_ROOT / "data/v25cls_features_train.pt"
TEST_CACHE = PROJECT_ROOT / "data/v25cls_features_test.pt"
SMOKE_HEAD_OUT = PROJECT_ROOT / "outputs/exp25grpo_step2_smoke/head_step2_smoke.pt"
OUT_JSON = PROJECT_ROOT / "experiments/results/v25cls_head_train_smoke.json"


def _pick_red_attacks(n: int = 4) -> list:
    """Pick n Misviz test images to stand in for Red attacks."""
    manifest = json.loads(MISVIZ_MANIFEST.read_text())
    test = [r for r in manifest if r.get("split") == "test" and r.get("misleader")]
    chosen = []
    for r in test:
        path = MISVIZ_IMG_ROOT / r["image_path"]
        if not path.exists():
            continue
        raw = r.get("misleader") or []
        mapped = [
            EXTERNAL_MISLEADER_MAP[s].value
            for s in raw
            if s in EXTERNAL_MISLEADER_MAP
        ]
        if not mapped:
            continue
        chosen.append({"image_path": str(path), "gt_types": mapped})
        if len(chosen) >= n:
            break
    return chosen


def _sample_misviz_train(n: int) -> tuple:
    """Sample n (features, labels) rows from the cached train pool."""
    import random
    blob = torch.load(TRAIN_CACHE, weights_only=False)
    pool_n = blob["features"].shape[0]
    idxs = random.sample(range(pool_n), min(n, pool_n))
    type_to_idx = {n_: i for i, n_ in enumerate(MisleaderClassifierHead.TYPE_NAMES)}
    feats = blob["features"][idxs]
    labels = torch.zeros((len(idxs), MisleaderClassifierHead.N_TYPES), dtype=torch.float32)
    for j, i in enumerate(idxs):
        for g in blob["gt_types"][i]:
            k = type_to_idx.get(g)
            if k is not None:
                labels[j, k] = 1.0
    return feats, labels


def main() -> int:
    print("Option A Step 2 — head-train in-process smoke")
    print("=" * 60)
    if not HEAD_CKPT.exists():
        print(f"FAIL: head_best.pt missing at {HEAD_CKPT}")
        return 1
    if not TRAIN_CACHE.exists() or not TEST_CACHE.exists():
        print(f"FAIL: feature caches missing")
        return 1
    SMOKE_HEAD_OUT.parent.mkdir(parents=True, exist_ok=True)

    red_records = _pick_red_attacks(n=4)
    print(f"\nPicked {len(red_records)} 'Red attack' samples:")
    for r in red_records:
        print(f"  gt={r['gt_types']}  path={Path(r['image_path']).name}")

    print(f"\nSpawning HeadInferenceServer (head={HEAD_CKPT.name})...")
    t0 = time.time()
    server = HeadInferenceServer(
        head_checkpoint_path=str(HEAD_CKPT),
        detection_threshold=0.4,
        port=0,
        gpu_id=0,
    )
    server.start()
    print(f"  server up on {server.url}  ({time.time()-t0:.1f}s)")

    rows = {}
    try:
        # 1) Extract Red features.
        t0 = time.time()
        red_feats = server.extract_features_from_images(
            [r["image_path"] for r in red_records]
        )
        rows["extract"] = {
            "elapsed_sec": round(time.time() - t0, 3),
            "shape": list(red_feats.shape),
            "dtype": str(red_feats.dtype),
            "device": str(red_feats.device),
        }
        print(f"\n[extract] red_feats {tuple(red_feats.shape)} on {red_feats.device}"
              f" ({rows['extract']['elapsed_sec']:.2f}s)")

        red_targets = MisleaderClassifierHead.build_targets(
            [r["gt_types"] for r in red_records],
            device=red_feats.device,
        )

        # 2) Sample Misviz mix.
        mix_feats, mix_labels = _sample_misviz_train(n=4)
        mix_feats = mix_feats.to(red_feats.device)
        mix_labels = mix_labels.to(red_feats.device)
        features = torch.cat([red_feats, mix_feats], dim=0)
        targets = torch.cat([red_targets, mix_labels], dim=0)
        print(f"[mix] features {tuple(features.shape)} targets {tuple(targets.shape)} "
              f"n_red={red_feats.shape[0]} n_mix={mix_feats.shape[0]}")

        # 3) Baseline eval (head_best.pt fresh).
        test_blob = torch.load(TEST_CACHE, weights_only=False)
        import numpy as np
        test_feats = test_blob["features"]
        test_actuals = torch.from_numpy(
            np.array(test_blob["is_misleading"], dtype=np.int64)
        )
        baseline_eval = server.eval_on_cached_features(
            features=test_feats, actuals=test_actuals, threshold=0.5
        )
        rows["baseline_eval"] = baseline_eval
        print(f"\n[baseline]  BalAcc={baseline_eval['balacc']:.4f} "
              f"J={baseline_eval['youden_j']:+.4f} "
              f"recall={baseline_eval['recall']:.3f} FPR={baseline_eval['fpr']:.3f}")

        # 4) ONE BCE step.
        t0 = time.time()
        step_metrics = server.train_step(
            features=features, targets=targets, lr=1e-4, weight_decay=1e-4
        )
        step_metrics["elapsed_sec"] = round(time.time() - t0, 3)
        rows["train_step"] = step_metrics
        print(f"\n[train_step] loss={step_metrics['loss']:.4f} "
              f"grad_norm={step_metrics['grad_norm']:.4f} "
              f"n={step_metrics['n_samples']} "
              f"({step_metrics['elapsed_sec']:.2f}s)")

        # 5) Post-step eval.
        post_eval = server.eval_on_cached_features(
            features=test_feats, actuals=test_actuals, threshold=0.5
        )
        rows["post_step_eval"] = post_eval
        delta = post_eval["balacc"] - baseline_eval["balacc"]
        print(f"[post-step] BalAcc={post_eval['balacc']:.4f} "
              f"(Δ={delta:+.4f}) "
              f"J={post_eval['youden_j']:+.4f}")

        # 6) Save + round-trip reload.
        server.save_head(str(SMOKE_HEAD_OUT))

        blob = torch.load(SMOKE_HEAD_OUT, weights_only=False)
        fresh = MisleaderClassifierHead(
            hidden_dim=blob["hidden_dim"],
            mlp_dim=blob["mlp_dim"],
            p_dropout=blob.get("p_dropout", 0.1),
        )
        fresh.load_state_dict(blob["head_state_dict"])
        fresh.to(server.device)
        fresh.eval()
        with torch.no_grad():
            fresh_probs = fresh.forward(test_feats.to(server.device)).cpu()
        fresh_max = fresh_probs.max(dim=1).values
        pred = (fresh_max >= 0.5).to(torch.int64)
        actual = test_actuals.to(torch.int64)
        tp = int(((pred == 1) & (actual == 1)).sum())
        fp = int(((pred == 1) & (actual == 0)).sum())
        tn = int(((pred == 0) & (actual == 0)).sum())
        fn = int(((pred == 0) & (actual == 1)).sum())
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0
        balacc_fresh = (recall + 1 - fpr) / 2
        rt_delta = abs(balacc_fresh - post_eval["balacc"])
        rows["roundtrip"] = {
            "fresh_balacc": balacc_fresh,
            "delta_to_in_process_post_eval": rt_delta,
        }
        print(f"\n[roundtrip] fresh-head BalAcc={balacc_fresh:.4f} "
              f"|Δ to in-process post-eval|={rt_delta:.6f}")

        # Acceptance gates.
        checks = {
            "extract_returns_tensor": red_feats.dim() == 2 and red_feats.shape[0] == 4,
            "train_step_loss_finite": (
                step_metrics["loss"] == step_metrics["loss"]   # not NaN
                and step_metrics["loss"] < 100.0
                and step_metrics["loss"] > 0.0
            ),
            "grad_norm_positive": step_metrics["grad_norm"] > 0.0,
            "post_eval_balacc_in_bracket": 0.40 <= post_eval["balacc"] <= 0.85,
            "roundtrip_delta_below_1e-4": rt_delta < 1e-4,
        }
        all_pass = all(checks.values())
        print("\n" + "=" * 60)
        for k, v in checks.items():
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
        print(f"\nOverall: {'PASS' if all_pass else 'FAIL'}")

    finally:
        server.stop()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "status": "PASS" if all_pass else "FAIL",
        "checks": checks,
        "rows": rows,
    }, indent=2, default=str))
    print(f"\nWrote: {OUT_JSON}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
