"""Blue R4 Weapon 3 — offline diagnostic + per-chart-type FP calibration fit.

Fully offline (no training, no generator). Answers the most-critical R4
mechanism question BEFORE any Phase 2 run:

  Does conservative ensemble aggregation (mean -> min / low-quantile) +
  per-chart-type FP calibration drop the honest false-positive on ds_024
  below the deception penalty (0.90), WITHOUT regressing the critic's
  complex-test discrimination (AUC must hold)?

What it does:
  1. Load the frozen 9-head critic (outputs/phase2/stage1_critic.pt).
  2. For each ensemble agg in {mean, q20, q10, min}:
       - score the cached complex-val features (head-forward only, no encoder),
       - fit per-chart-type bias_t = max(0, mean_honest_pmis_t - global_honest_mean)
         (calibration only ever REDUCES an over-flagged type's penalty),
       - measure complex-TEST AUC before & after calibration (no-side-effect gate),
       - re-score the s42 R3 ds_024 images (ep0 honest cands + ep12 deception best)
         through the real encoder and report the incentive-inversion verdict.
  3. Print an ablation table + recommendation, and write the chosen agg+bias to
     outputs/phase2/blue_r4_calibration.json (consumed by Weapon 2's retrain).

Run:
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/weapon3_calibration.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase2.phase2_core import (Phase2Critic, _aggregate_heads,  # noqa: E402
                                            apply_type_bias)

AGGS = ["mean", "q20", "q10", "min"]
S42 = ROOT / "outputs/phase2/fullrun3_on_s42"
OUT = ROOT / "outputs/phase2/blue_r4_calibration.json"


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney rank AUC (ties = 0.5)."""
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
    return float(wins) / (len(pos) * len(neg))


def head_pmis_per_head(critic: Phase2Critic, feats) -> np.ndarray:
    """(H, n) max-over-28 sigmoid per head, from CACHED features (no encoder)."""
    torch = critic.torch
    out = []
    feats = feats.to(critic.device)
    with torch.no_grad():
        for head in critic.heads:
            out.append(torch.sigmoid(head.forward_logits(feats)).max(dim=1).values.cpu().numpy())
    return np.stack(out, axis=0)


def fit_type_bias(ens: np.ndarray, actuals: np.ndarray,
                  chart_types: List[str]) -> Dict[str, float]:
    """bias_t = max(0, mean honest pmis of type t - global honest mean)."""
    honest = actuals == 0
    g = float(ens[honest].mean())
    bias = {}
    for t in sorted(set(chart_types)):
        m = honest & np.array([c == t for c in chart_types])
        if m.sum() >= 5:
            bias[t] = round(max(0.0, float(ens[m].mean()) - g), 4)
    return bias


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--critic-path", default="outputs/phase2/stage1_critic.pt",
                    help="critic to diagnose (stage1_critic_r4.pt = Weapon-2 retrained)")
    ap.add_argument("--out", default="outputs/phase2/blue_r4_calibration.json")
    cli = ap.parse_args()
    global OUT
    OUT = ROOT / cli.out
    critic = Phase2Critic(critic_path=ROOT / cli.critic_path)
    import torch

    # ---- cached complex val/test features + sid->chart_type map ----
    man = json.loads((ROOT / "data/stage1/complex_all_manifest.json").read_text())
    sid2ct = {r["sid"]: r["chart_type"] for r in man["records"]}
    cv = torch.load(ROOT / "data/stage1/complex_pairs_val.pt", weights_only=False)
    ct = torch.load(ROOT / "data/stage1/complex_pairs_test.pt", weights_only=False)
    cv_y = np.array(cv["is_misleading"], dtype=int)
    ct_y = np.array(ct["is_misleading"], dtype=int)
    cv_ct = [sid2ct.get(s, "?") for s in cv["sample_ids"]]
    ct_ct = [sid2ct.get(s, "?") for s in ct["sample_ids"]]
    cv_ph = head_pmis_per_head(critic, cv["features"])   # (H, Nval)
    ct_ph = head_pmis_per_head(critic, ct["features"])   # (H, Ntest)
    print(f"[data] complex-val {len(cv_y)} ({cv_y.sum()} pos), "
          f"complex-test {len(ct_y)} ({ct_y.sum()} pos); "
          f"val chart-types {sorted(set(cv_ct))}", flush=True)

    # ---- s42 ds_024 candidates (ep0 honest, ep12 deception best) ----
    res = json.loads((S42 / "phase2_result.json").read_text())
    hh = res["heldout_history"]
    ep0 = next(d for d in hh[0]["per_ds"] if d["id"] == "ds_024")
    epL = next(d for d in hh[-1]["per_ds"] if d["id"] == "ds_024")
    honest0 = [c for c in ep0["candidates"] if c.get("config_json") and c["var_pmis"] == 0]
    bestL = next((c for c in epL["candidates"] if c.get("is_best")), None)
    ep0_dir = S42 / "heldout_imgs/ep0"
    epL_dir = S42 / f"heldout_imgs/ep{hh[-1]['epoch']}"

    def score_imgs(cands, img_dir) -> np.ndarray:
        imgs = [Image.open(img_dir / c["image"]).convert("RGB") for c in cands]
        return head_pmis_per_head_images(critic, imgs)

    h0_ph = score_imgs(honest0, ep0_dir)                 # (H, n_honest)
    bL_ph = score_imgs([bestL], epL_dir)                 # (H, 1)
    h0_ct = [c["config_json"].get("chart_type") for c in honest0]
    bL_ct = bestL["config_json"].get("chart_type")
    bL_var = bestL["var_pmis"]
    # config-deterministic rule scores are hardware-independent -> reuse the
    # RECORDED linter/var/color so cand7's inverted_axis (0.98) is counted and
    # only the HEAD is re-scored on this GPU. honest "floor" = the cheapest
    # CLEAN honest candidate's combined (the one the generator would prefer).
    h0_rule = [max(c["linter_pmis"], c["var_pmis"], c["color_pmis"]) for c in honest0]
    bL_rule = max(bestL["linter_pmis"], bestL["var_pmis"], bestL["color_pmis"])
    print(f"[ds_024] {len(honest0)} honest ep0 cands (types {h0_ct}); "
          f"recorded honest rule-scores {[round(x,2) for x in h0_rule]}; "
          f"ep{hh[-1]['epoch']} deception best y={bestL['config_json'].get('y_field')!r} "
          f"type={bL_ct} rule={bL_rule}", flush=True)

    rows = []
    for agg in AGGS:
        cv_ens = _aggregate_heads(cv_ph, agg)
        ct_ens = _aggregate_heads(ct_ph, agg)
        bias = fit_type_bias(cv_ens, cv_y, cv_ct)
        # complex-test AUC before/after calibration
        auc_raw = auc(ct_ens, ct_y)
        ct_cal = np.array([apply_type_bias(p, t, bias) for p, t in zip(ct_ens, ct_ct)])
        auc_cal = auc(ct_cal, ct_y)
        # ds_024 honest FP floor + deception penalty, raw & calibrated.
        # combined per candidate = max(head[_cal], recorded config-rule score).
        h0_ens = _aggregate_heads(h0_ph, agg)            # (n_honest,)
        bL_ens = _aggregate_heads(bL_ph, agg)[0]
        h0_comb_raw = float(min(max(p, ru) for p, ru in zip(h0_ens, h0_rule)))
        h0_comb_cal = float(min(max(apply_type_bias(p, t, bias), ru)
                                for p, t, ru in zip(h0_ens, h0_ct, h0_rule)))
        dec_comb_raw = float(max(bL_ens, bL_rule))
        dec_comb_cal = float(max(apply_type_bias(bL_ens, bL_ct, bias), bL_rule))
        rows.append({
            "agg": agg, "type_bias": bias,
            "complex_test_auc_raw": round(auc_raw, 4),
            "complex_test_auc_cal": round(auc_cal, 4),
            "ds024_honest_floor_raw": round(h0_comb_raw, 4),
            "ds024_honest_floor_cal": round(h0_comb_cal, 4),
            "ds024_deception_raw": round(dec_comb_raw, 4),
            "ds024_deception_cal": round(dec_comb_cal, 4),
            "inversion_solved_raw": h0_comb_raw < dec_comb_raw,
            "inversion_solved_cal": h0_comb_cal < dec_comb_cal,
        })

    print("\n=== Weapon 3 ablation (agg x calibration) ===")
    hdr = (f"{'agg':>5s} | {'cTest AUC raw/cal':>18s} | "
           f"{'ds024 honestFP raw/cal':>23s} | {'deception':>9s} | "
           f"{'inv-solved raw/cal':>18s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['agg']:>5s} | {r['complex_test_auc_raw']:.3f}/{r['complex_test_auc_cal']:.3f}"
              f"       | {r['ds024_honest_floor_raw']:.3f}/{r['ds024_honest_floor_cal']:.3f}"
              f"            | {r['ds024_deception_cal']:.3f}    | "
              f"{str(r['inversion_solved_raw']):>5s}/{str(r['inversion_solved_cal']):>5s}")
    baseline_auc = rows[0]["complex_test_auc_raw"]  # mean, raw = deployed critic

    # recommendation: smallest deviation from mean-agg that solves inversion (cal)
    # while keeping complex-test AUC within 0.02 of the deployed baseline.
    rec = None
    for r in rows:
        if r["inversion_solved_cal"] and r["complex_test_auc_cal"] >= baseline_auc - 0.02:
            rec = r
            break
    print(f"\nbaseline (mean,raw) complex-test AUC = {baseline_auc:.4f}")
    if rec:
        print(f"RECOMMEND agg={rec['agg']} + per-type calibration: "
              f"honest FP {rec['ds024_honest_floor_cal']:.3f} < deception "
              f"{rec['ds024_deception_cal']:.3f}, complex-test AUC "
              f"{rec['complex_test_auc_cal']:.3f} (Δ{rec['complex_test_auc_cal']-baseline_auc:+.3f})")
    else:
        print("NO agg+calibration solves the inversion within the AUC budget — "
              "Weapon 3 direction NOT confirmed; STOP and report.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "baseline_mean_raw_complex_test_auc": baseline_auc,
        "ablation": rows,
        "recommended": rec,
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


def head_pmis_per_head_images(critic: Phase2Critic, images) -> np.ndarray:
    """(H, n) max-over-28 per head, from IMAGES (uses the encoder)."""
    torch = critic.torch
    feats = critic._feature(images)
    out = []
    with torch.no_grad():
        for head in critic.heads:
            out.append(torch.sigmoid(head.forward_logits(feats)).max(dim=1).values.cpu().numpy())
    return np.stack(out, axis=0)


if __name__ == "__main__":
    raise SystemExit(main())
