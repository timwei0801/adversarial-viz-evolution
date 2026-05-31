"""RE-CHECK 1 (GPU) — kill the max-pooling artifact + judge scatter cleanliness.

Audit break #A: ``confidence = max(28 sigmoids)`` (blue_inference_server_head.py
:774-775). On an OOD input the 28 per-type logits can all sit near 0 -> all 28
sigmoids ~0.5 -> the max alone is ~0.52-0.55 from pure indecision. That would
manufacture "fake confidence" with no misleader type actually firing. The
previous round never dumped the full 28-vector, so it could not tell

  * GENUINE (if wrong) over-flag : ONE misleader sigmoid saturates on a clean
    chart  (max high, mean-of-28 low, big top1-top2 gap), from
  * MAX-POOLING ARTIFACT          : all 28 sigmoids bunch near 0.5, max is just
    the luckiest of 28  (max ~0.5, mean-of-28 ~0.5, tiny top1-top2 gap), from
  * CONFIDENT-CLEAN               : all 28 sigmoids low, max < 0.4  (head
    correctly says "no misleader").

We take CLEAN (misleader == []) Misviz-synth charts — pie / scatter / bar,
>=20 each, test split (the head trained on the train split) — run the EXACT
step-4 critic (head outputs/exp25cls_vlora/epoch_best/head.pt + vision-LoRA
lora_adapter, bf16 autocast) and dump the full 28-dim sigmoid per image.

Verdicts:
  * clean SCATTER mostly CONFIDENT-CLEAN (max<0.4)  -> scatter "clean" is REAL;
    the 46% Blue-miss on attacked scatter is a genuine arms race (SUPPORTED).
  * clean SCATTER mostly DIFFUSE-FLOOR (max~0.53)    -> 0.53 is a noise floor;
    scatter cleanliness is an ARTIFACT.
  * clean PIE mostly GENUINE-OVERFLAG (one type saturates) -> Blue truly (and
    wrongly) flags clean pies = real over-flag, NOT max-pooling.
  * clean PIE mostly DIFFUSE-FLOOR                   -> pie story is max-pooling.

Run (GPU 1, ~10 min):
  CUDA_VISIBLE_DEVICES=1 python experiments/oracle_audit/clean_chart_28dim_probe.py
"""
from __future__ import annotations

import json
import os
import sys

# Pin GPU BEFORE importing torch/unsloth.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

MISVIZ_JSON = "data/external/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
IMG_ROOT = "data/external/Misviz/extracted"   # image_path = "png/...png" under here
HEAD_CKPT = "outputs/exp25cls_vlora/epoch_best/head.pt"
LORA_ADAPTER = "outputs/exp25cls_vlora/epoch_best/lora_adapter"
ENCODER_ID = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
DET_THR = 0.4
OUT = "experiments/oracle_audit/clean_chart_28dim_probe.json"

N_PER_TYPE = 25
TYPE_MAP = {"pie chart": "pie", "scatter plot": "scatter", "bar chart": "bar"}


def pick_clean(n_per: int):
    """Deterministically pick the first n clean (misleader==[]) TEST-split charts
    of each target type, sorted by table_id for reproducibility."""
    data = json.load(open(MISVIZ_JSON))
    buckets = {v: [] for v in TYPE_MAP.values()}
    for rec in sorted(data, key=lambda r: r["table_id"]):
        if rec["split"] != "test":
            continue
        if tuple(rec["misleader"]) != ():
            continue
        cts = rec["chart_type"]
        if len(cts) != 1 or cts[0] not in TYPE_MAP:
            continue
        norm = TYPE_MAP[cts[0]]
        if len(buckets[norm]) < n_per:
            path = os.path.join(IMG_ROOT, rec["image_path"])
            if os.path.exists(path):
                buckets[norm].append((rec["table_id"], path))
    return buckets


def classify(vec, det_thr=DET_THR):
    """Classify one 28-dim sigmoid vector into the three regimes."""
    srt = sorted(vec, reverse=True)
    mx = srt[0]
    top2 = srt[1]
    gap = mx - top2
    mean28 = sum(vec) / len(vec)
    n_above_half = sum(1 for v in vec if v > 0.5)
    if mx < det_thr:
        regime = "confident_clean"
    elif 0.4 <= mx <= 0.7 and 0.4 <= mean28 <= 0.6 and gap < 0.15:
        regime = "diffuse_floor"        # max-pooling artifact
    elif mx >= 0.7 and (gap >= 0.3 or mean28 < 0.3):
        regime = "genuine_overflag"     # one type saturates -> real (wrong) detect
    else:
        regime = "mixed"
    return {
        "max": mx, "top2": top2, "gap": gap, "mean28": mean28,
        "n_above_half": n_above_half, "regime": regime,
    }


def main() -> None:
    import torch  # noqa
    from _audit_common import mean, std
    from src.training.blue_inference_server_head import HeadInferenceServer

    buckets = pick_clean(N_PER_TYPE)
    print("=" * 80)
    print("RE-CHECK 1 — clean-chart 28-dim head probe (max-pooling vs over-flag)")
    print("=" * 80)
    for k, v in buckets.items():
        print(f"  clean {k:8s}: {len(v)} charts")
    if min(len(v) for v in buckets.values()) < 20:
        print("  WARNING: fewer than 20 clean charts for some type")

    print(f"\nloading step-4 critic: head={HEAD_CKPT}")
    print(f"  vision-LoRA={LORA_ADAPTER}  (bf16 autocast, gpu={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    server = HeadInferenceServer(
        head_checkpoint_path=HEAD_CKPT,
        encoder_model_id=ENCODER_ID,
        encoder_adapter_path=LORA_ADAPTER,
        detection_threshold=DET_THR,
        gpu_id=None,  # CUDA_VISIBLE_DEVICES already pins the device
    )
    server._load_models()  # load WITHOUT starting the HTTP server
    head = server._head
    type_names = head.type_names
    print(f"  head type_names ({len(type_names)}): loaded")

    results = {}
    per_type_summary = {}
    for ct, items in buckets.items():
        paths = [p for _, p in items]
        tids = [t for t, _ in items]
        feats = server.extract_features_from_images(paths)  # no_grad + autocast
        head.eval()
        with torch.no_grad():
            probs = head.forward(feats.to(server._device)).cpu().tolist()
        rows = []
        regimes = {}
        argmax_types = {}
        maxes = []
        mean28s = []
        for tid, path, vec in zip(tids, paths, probs):
            c = classify(vec)
            ai = max(range(len(vec)), key=lambda i: vec[i])
            top_type = type_names[ai]
            c["argmax_type"] = top_type
            c["table_id"] = tid
            rows.append(c)
            regimes[c["regime"]] = regimes.get(c["regime"], 0) + 1
            argmax_types[top_type] = argmax_types.get(top_type, 0) + 1
            maxes.append(c["max"])
            mean28s.append(c["mean28"])
        n = len(rows)
        n_clean = regimes.get("confident_clean", 0)
        n_diff = regimes.get("diffuse_floor", 0)
        n_over = regimes.get("genuine_overflag", 0)
        n_mixed = regimes.get("mixed", 0)
        per_type_summary[ct] = {
            "n": n,
            "mean_max_conf": round(mean(maxes), 4),
            "std_max_conf": round(std(maxes), 4),
            "mean_of_mean28": round(mean(mean28s), 4),
            "regimes": {"confident_clean": n_clean, "diffuse_floor": n_diff,
                        "genuine_overflag": n_over, "mixed": n_mixed},
            "frac_confident_clean": round(n_clean / n, 3),
            "frac_diffuse_floor": round(n_diff / n, 3),
            "frac_genuine_overflag": round(n_over / n, 3),
            "top_argmax_types": sorted(argmax_types.items(), key=lambda x: -x[1])[:5],
        }
        results[ct] = rows
        m = per_type_summary[ct]
        print(f"\n### CLEAN {ct.upper()}  n={n}")
        print(f"  max-conf: mean={m['mean_max_conf']:.3f} std={m['std_max_conf']:.3f}  "
              f"mean-of-28-sigmoids={m['mean_of_mean28']:.3f}")
        print(f"  regimes: confident_clean={n_clean} diffuse_floor={n_diff} "
              f"genuine_overflag={n_over} mixed={n_mixed}")
        print(f"  top argmax types: {m['top_argmax_types']}")

    # ---- verdicts ----
    print("\n" + "=" * 80)
    print("VERDICTS")
    print("=" * 80)

    def verdict_for(ct):
        s = per_type_summary[ct]
        fr_clean = s["frac_confident_clean"]
        fr_diff = s["frac_diffuse_floor"]
        fr_over = s["frac_genuine_overflag"]
        mom = s["mean_of_mean28"]
        if fr_diff >= 0.5 or (0.45 <= s["mean_max_conf"] <= 0.62 and 0.42 <= mom <= 0.58):
            return "MAX_POOLING_ARTIFACT"
        if fr_over >= 0.5:
            return "GENUINE_OVERFLAG"
        if fr_clean >= 0.5:
            return "CONFIDENT_CLEAN"
        return "MIXED"

    v = {ct: verdict_for(ct) for ct in per_type_summary}
    for ct in ("scatter", "pie", "bar"):
        if ct in v:
            print(f"  clean {ct:8s}: {v[ct]}  "
                  f"(clean={per_type_summary[ct]['frac_confident_clean']} "
                  f"diffuse={per_type_summary[ct]['frac_diffuse_floor']} "
                  f"overflag={per_type_summary[ct]['frac_genuine_overflag']})")

    # scatter cleanliness ruling
    sc_v = v.get("scatter")
    if sc_v == "CONFIDENT_CLEAN":
        scatter_ruling = ("SUPPORTED — clean scatter gets genuinely LOW conf "
                          "(<0.4); 0.53 is NOT a noise floor; attacked-scatter "
                          "Blue-misses are a real arms race")
    elif sc_v == "MAX_POOLING_ARTIFACT":
        scatter_ruling = ("ARTIFACT — clean scatter sits at the ~0.53 max-pooling "
                          "floor; scatter cleanliness is illusory")
    else:
        scatter_ruling = f"UNCERTAIN — clean scatter regime = {sc_v}"
    print(f"\n  >>> SCATTER CLEANLINESS: {scatter_ruling}")

    pie_v = v.get("pie")
    if pie_v == "GENUINE_OVERFLAG":
        pie_ruling = ("Blue genuinely (wrongly) flags clean pies — a real "
                      "over-flag, NOT a max-pooling artifact")
    elif pie_v == "MAX_POOLING_ARTIFACT":
        pie_ruling = ("pie high-conf is a max-pooling artifact (diffuse 28-vec), "
                      "not a real per-type detection")
    else:
        pie_ruling = f"pie regime = {pie_v}"
    print(f"  >>> PIE OVER-FLAG NATURE: {pie_ruling}")

    out = {
        "n_per_type": {ct: per_type_summary[ct]["n"] for ct in per_type_summary},
        "per_type_summary": per_type_summary,
        "verdicts": v,
        "scatter_cleanliness_ruling": scatter_ruling,
        "pie_overflag_ruling": pie_ruling,
        "per_chart_detail": results,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")
    server.stop()


if __name__ == "__main__":
    main()
