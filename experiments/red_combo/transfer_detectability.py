"""Task 2 — held-out per-manipulator detectability of combo attacks.

Question: did combo-GRPO Red learn to prefer HARDER-TO-DETECT attacks, and are
those attacks universally harder or just the base head's blind spots?

The within-training detection signal is too noisy (8 rollouts/epoch on different
tables) to answer this. Instead we run a CONTROLLED eval: on held-out TEST-split
Misviz tables, apply each of the 12 usable manipulators singly (max severity) via
the fixed RedComboPipeline, render, and score each attack with TWO independent
FROZEN detectors:
  - base head  (outputs/exp25cls/head_v1/head_best.pt)            <- Red trained vs this
  - vlora crit (outputs/exp25cls_vlora/epoch_best, head+vision-LoRA) <- Red NEVER saw this

Per manipulator we report each detector's detection rate (max-prob >= 0.4) and
mean score on the TRUE label. Cross-referencing with Red's LEARNED type
preference (aspect_ratio/framing/misleading_annotation favored; inverted_axis
dropped) tells us whether the learned policy is evasion-rational, and whether the
evasion is head-specific (only base head misses) or universal (both miss).

Run (GPU, ~15 min):
  PYTHONPATH=/tmp/nvml_shim_path /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/red_combo/transfer_detectability.py [--per-type 30]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
)
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.data_pool import MisvizDataPool, _clean_frame  # noqa: E402
from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

import pandas as pd  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
DETECT_THR = 0.4

DETECTORS = [
    ("base_head", "outputs/exp25cls/head_v1/head_best.pt", None),
    ("vlora_critic", "outputs/exp25cls_vlora/epoch_best/head.pt",
     "outputs/exp25cls_vlora/epoch_best/lora_adapter"),
]


def render_attacks(pool, per_type, out_dir):
    """Render single-manipulator attacks on held-out test tables. Returns list of
    {png, true_label, chart_type, table_id}."""
    pipe = RedComboPipeline(use_oracle=False)
    test_meta = [m for m in pool.index if m.split == "test"]
    by_ct = defaultdict(list)
    for m in test_meta:
        by_ct[m.chart_type].append(m)
    recs = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for ct in ("bar", "line", "scatter", "pie"):
        metas = by_ct.get(ct, [])[:per_type]
        usable = usable_manipulators_for(ct)
        for mi, meta in enumerate(metas):
            try:
                df = _clean_frame(pd.read_csv(meta.abs_path))
            except Exception:
                continue
            if len(df) > 2000:
                df = df.head(2000)
            base = build_baseline_chart(df, ct)
            for t in usable:
                mt = MisleaderType(t)
                sev = MISLEADER_TAXONOMY[mt].max_severity if mt in MISLEADER_TAXONOMY else 0.8
                res = pipe.generate(base, df, [(mt, sev)])
                if not res.applied or t not in res.labels:
                    continue  # gate dropped it for this table
                try:
                    rr = render_chart(data=res.modified_data, config=res.modified_config, dpi=96)
                except Exception:
                    continue
                if not (rr.success and rr.data):
                    continue
                png = out_dir / f"{ct}_{t}_{mi}.png"
                with open(png, "wb") as fh:
                    fh.write(rr.data)
                recs.append({"png": str(png), "true_label": t, "chart_type": ct,
                             "table_id": meta.table_id})
    return recs


def score_with_detector(recs, name, head_ckpt, enc_adapter):
    """Score all rendered attacks with one frozen detector. Returns per-rec
    {max_conf, detected, true_label_score}."""
    from src.training.blue_inference_server_head import HeadInferenceServer
    import torch

    server = HeadInferenceServer(
        head_checkpoint_path=str(ROOT / head_ckpt),
        encoder_adapter_path=str(ROOT / enc_adapter) if enc_adapter else None,
        detection_threshold=DETECT_THR,
        gpu_id=int(os.environ.get("VLLM_GPU_ID", "1")),
    )
    server.start()
    out = []
    try:
        type_names = server._head.type_names
        paths = [r["png"] for r in recs]
        B = 32
        all_probs = []
        for i in range(0, len(paths), B):
            feats = server.extract_features_from_images(paths[i:i + B])
            with torch.no_grad():
                p = server._head.forward(feats).cpu()
            all_probs.append(p)
        probs = torch.cat(all_probs, dim=0).numpy()
        idx = {n: j for j, n in enumerate(type_names)}
        for r, pr in zip(recs, probs):
            mx = float(pr.max())
            tl = float(pr[idx[r["true_label"]]]) if r["true_label"] in idx else None
            out.append({"max_conf": mx, "detected": mx >= DETECT_THR, "true_label_score": tl})
    finally:
        try:
            server.stop()
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=30, help="held-out test tables per chart type")
    args = ap.parse_args()

    pool = MisvizDataPool(clean_only=True)
    pool.load_index()
    n_test = sum(1 for m in pool.index if m.split == "test")
    print(f"pool: {len(pool)} tables, {n_test} test-split")

    out_dir = ROOT / "outputs" / "transfer_detectability" / "attacks"
    print(f"== rendering held-out attacks ({args.per_type}/chart-type) ==", flush=True)
    recs = render_attacks(pool, args.per_type, out_dir)
    print(f"rendered {len(recs)} attacks across "
          f"{len(set(r['true_label'] for r in recs))} manipulators", flush=True)

    for name, ckpt, adapter in DETECTORS:
        print(f"== scoring with {name} ==", flush=True)
        scores = score_with_detector(recs, name, ckpt, adapter)
        for r, s in zip(recs, scores):
            r[f"{name}_detected"] = s["detected"]
            r[f"{name}_max"] = s["max_conf"]
            r[f"{name}_true"] = s["true_label_score"]

    # aggregate per manipulator
    import statistics as st
    by_manip = defaultdict(list)
    for r in recs:
        by_manip[r["true_label"]].append(r)
    rows = []
    for t, rs in sorted(by_manip.items(), key=lambda kv: -len(kv[1])):
        row = {"manipulator": t, "n": len(rs)}
        for name, _, _ in DETECTORS:
            det = [r[f"{name}_detected"] for r in rs]
            tru = [r[f"{name}_true"] for r in rs if r[f"{name}_true"] is not None]
            row[f"{name}_detect_rate"] = round(sum(det) / max(1, len(det)), 3)
            row[f"{name}_mean_true"] = round(st.mean(tru), 3) if tru else None
        rows.append(row)

    # Red's learned preference (from the 3-seed pilot type usage)
    red_pref = {
        "aspect_ratio_distortion": 125, "framing_bias": 88, "misleading_annotation": 43,
        "inverted_axis": 48, "chart_type_mismatch": 29, "cherry_picking": 16,
        "outlier_hiding": 6, "baseline_manipulation": 4, "truncated_axis": 1,
        "aggregation_deception": 1,
    }
    for row in rows:
        row["red_pref_count"] = red_pref.get(row["manipulator"], 0)

    print("\n== per-manipulator held-out detectability (sorted by base_head detect rate) ==")
    rows_sorted = sorted(rows, key=lambda r: r["base_head_detect_rate"])
    hdr = f"{'manipulator':24} {'n':>4} {'base_det':>8} {'base_true':>9} {'vlora_det':>9} {'vlora_true':>10} {'red_pref':>8}"
    print(hdr)
    for r in rows_sorted:
        print(f"{r['manipulator']:24} {r['n']:>4} {r['base_head_detect_rate']:>8} "
              f"{str(r['base_head_mean_true']):>9} {r['vlora_critic_detect_rate']:>9} "
              f"{str(r['vlora_critic_mean_true']):>10} {r['red_pref_count']:>8}")

    # correlation: does Red prefer the lower-detection manipulators?
    import math
    pref = [r["red_pref_count"] for r in rows]
    bdet = [r["base_head_detect_rate"] for r in rows]
    vdet = [r["vlora_critic_detect_rate"] for r in rows]

    def pearson(a, b):
        n = len(a); ma = sum(a) / n; mb = sum(b) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        va = math.sqrt(sum((x - ma) ** 2 for x in a)); vb = math.sqrt(sum((y - mb) ** 2 for y in b))
        return cov / (va * vb) if va and vb else float("nan")

    print(f"\ncorr(red_pref, base_head_detect_rate)   = {pearson(pref, bdet):+.3f}  (negative = Red prefers base-head blind spots)")
    print(f"corr(red_pref, vlora_critic_detect_rate) = {pearson(pref, vdet):+.3f}  (negative = also evades the INDEPENDENT critic)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    outp = RESULTS / "red_combo_task2_transfer_detectability.json"
    json.dump({"n_attacks": len(recs), "per_manipulator": rows,
               "corr_pref_base": pearson(pref, bdet), "corr_pref_vlora": pearson(pref, vdet)},
              open(outp, "w"), indent=2)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
