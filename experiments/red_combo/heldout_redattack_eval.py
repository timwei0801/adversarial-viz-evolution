"""Held-out Red-attack eval: adversarial Blue (exp29 ep2) vs supervised Blue
(exp25cls ep8) on the Red agent's OWN combo attacks.

Why: Misviz's label space does NOT cover Red's specialty types
(aspect_ratio_distortion / framing_bias / misleading_annotation), so "did
adversarial training help on Red-style attacks" is UNMEASURABLE on Misviz.
This eval uses the Red agent's own held-out combo attacks as the exam paper.

Test set (rendered ONCE, shared by both detectors via recs.jsonl):
  - base charts: MisvizDataPool split=='test' (held-out; neither Blue trained on
    test images — exp29 pins blue_head_misviz_image_split='train_small').
  - POSITIVES: each (test table, chart_type) gets the 12 USABLE_COMBO_TYPES
    manipulators at max severity (RedComboPipeline). Double silent-drop gate
    (gate failed / render failed) PLUS a render-diff empty-bullet gate
    (changed_frac > 0.003).  is_misleading=1, true_label=manipulator.
  - NEGATIVES: same test tables, clean build_baseline_chart, NO manipulator.
    is_misleading=0, true_label='__none__'.

Both detectors: HeadInferenceServer LIVE-forward (vision-LoRA changed the
encoder, cached features invalid), same PNGs, confidence = max(28 sigmoids).

Metrics: BalAcc / Youden / precision / recall / FPR at fixed DETECT_THR=0.4
(apples-to-apples) + a per-detector best-Youden sweep (supplement). Grouped:
  A = Red specialty {aspect_ratio_distortion, framing_bias,
      misleading_annotation, chart_type_mismatch}
  B = the other 8 USABLE types.
Paired stats: McNemar (paired) + Wilson 95% CI per rate + paired bootstrap CI
for the BalAcc delta.

T2 leakage: scheme C (test split used; exp29 Red MAY have drawn ~3 test base
tables during online GRPO, <1% of the 424-table test pool; table_ids not
logged/reproducible).  Documented as a leakage-bounded caveat.

Run (GPU, ~1-2h):
  PYTHONPATH=/tmp/nvml_shim_path VLLM_GPU_ID=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/red_combo/heldout_redattack_eval.py [--per-type N] [--render-only] [--score-only]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def _close(rr):
    """Close a RenderResult's figure to avoid the pyplot figure leak over
    thousands of renders."""
    fig = getattr(rr, "figure", None) if rr is not None else None
    if fig is not None:
        try:
            plt.close(fig)
        except Exception:
            pass

from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
    USABLE_COMBO_TYPES,
)
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.data_pool import MisvizDataPool, _clean_frame  # noqa: E402
from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
OUT_DIR = ROOT / "outputs" / "heldout_redattack_eval"
ATTACK_DIR = OUT_DIR / "images"
RECS_PATH = OUT_DIR / "recs.jsonl"

DETECT_THR = 0.4
CHANGED_FRAC_GATE = 0.003  # render-diff empty-bullet gate (patch 1)

# A1 — checkpoints (verified to exist before launch)
DETECTORS = [
    ("supervised_ep8",
     "outputs/exp25cls_vlora/epoch_8/head.pt",
     "outputs/exp25cls_vlora/epoch_8/lora_adapter"),
    ("adversarial_ep2",
     "outputs/exp29_redcombo_vlora_warmstart/head_ckpts/head_ep2.pt",
     "outputs/exp29_redcombo_vlora_warmstart/head_ckpts/adapter_ep2"),
]

# Group A = Red specialty; Group B = the other 8 usable types.
GROUP_A = {"aspect_ratio_distortion", "framing_bias",
           "misleading_annotation", "chart_type_mismatch"}
GROUP_B = set(USABLE_COMBO_TYPES) - GROUP_A


# ----------------------------------------------------------------------------- render
def _png_to_gray(png_bytes):
    try:
        arr = mpimg.imread(io.BytesIO(png_bytes), format="png")
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[..., :3].mean(axis=2)
    return arr


def _changed_frac(base_gray, mod_gray):
    """changed-pixel fraction; shape change => hard change (1.0)."""
    if base_gray is None or mod_gray is None:
        return 0.0
    if base_gray.shape != mod_gray.shape:
        return 1.0
    diff = np.abs(base_gray - mod_gray)
    return float((diff > (2.0 / 255.0)).mean())


def build_test_set(pool, per_type):
    """Render positives (gated) + 1 clean negative per test table. Returns recs and
    a drop-counter dict."""
    pipe = RedComboPipeline(use_oracle=False)
    test_meta = [m for m in pool.index if m.split == "test"]
    by_ct = defaultdict(list)
    for m in test_meta:
        by_ct[m.chart_type].append(m)

    ATTACK_DIR.mkdir(parents=True, exist_ok=True)
    recs = []
    drops = defaultdict(int)
    n_tables = 0

    for ct in ("bar", "line", "scatter", "pie"):
        metas = by_ct.get(ct, [])
        if per_type:
            metas = metas[:per_type]
        usable = usable_manipulators_for(ct)
        for mi, meta in enumerate(metas):
            try:
                df = _clean_frame(pd.read_csv(meta.abs_path))
            except Exception:
                drops["csv_read"] += 1
                continue
            if len(df) > 2000:
                df = df.head(2000)
            try:
                base = build_baseline_chart(df, ct)
            except Exception:
                drops["baseline_build"] += 1
                continue

            # --- NEGATIVE: clean baseline render (patch 2) ---
            try:
                rr_base = render_chart(data=df, config=base, dpi=96)
            except Exception:
                rr_base = None
            if not (rr_base and rr_base.success and rr_base.data):
                _close(rr_base)
                drops["base_render"] += 1
                continue
            base_gray = _png_to_gray(rr_base.data)
            _close(rr_base)
            neg_png = ATTACK_DIR / f"{ct}_{mi}_clean.png"
            with open(neg_png, "wb") as fh:
                fh.write(rr_base.data)
            recs.append({"png": str(neg_png), "is_misleading": 0,
                         "true_label": "__none__", "chart_type": ct,
                         "table_id": meta.table_id, "changed_frac": 0.0})
            n_tables += 1

            # --- POSITIVES: one per usable manipulator (max severity) ---
            for t in usable:
                mt = MisleaderType(t)
                sev = (MISLEADER_TAXONOMY[mt].max_severity
                       if mt in MISLEADER_TAXONOMY else 0.8)
                try:
                    res = pipe.generate(base, df, [(mt, sev)])
                except Exception:
                    drops["gen_error"] += 1
                    continue
                if not res.applied or t not in res.labels:
                    drops["gate_drop"] += 1  # silent-drop gate (validate() rejected)
                    continue
                try:
                    rr = render_chart(data=res.modified_data,
                                      config=res.modified_config, dpi=96)
                except Exception:
                    drops["mod_render"] += 1
                    continue
                if not (rr.success and rr.data):
                    _close(rr)
                    drops["mod_render"] += 1
                    continue
                cf = _changed_frac(base_gray, _png_to_gray(rr.data))
                _close(rr)
                if cf <= CHANGED_FRAC_GATE:
                    drops["empty_bullet"] += 1  # patch 1: render-diff gate
                    continue
                png = ATTACK_DIR / f"{ct}_{t}_{mi}.png"
                with open(png, "wb") as fh:
                    fh.write(rr.data)
                recs.append({"png": str(png), "is_misleading": 1,
                             "true_label": t, "chart_type": ct,
                             "table_id": meta.table_id, "changed_frac": round(cf, 5)})

    return recs, dict(drops), n_tables


# ----------------------------------------------------------------------------- score
def score_with_detector(recs, name, head_ckpt, enc_adapter):
    """Live-forward all PNGs through one detector; return list of max_conf floats."""
    from src.training.blue_inference_server_head import HeadInferenceServer
    import torch

    server = HeadInferenceServer(
        head_checkpoint_path=str(ROOT / head_ckpt),
        encoder_adapter_path=str(ROOT / enc_adapter) if enc_adapter else None,
        detection_threshold=DETECT_THR,
        gpu_id=int(os.environ.get("VLLM_GPU_ID", "1")),
    )
    server.start()
    confs = []
    try:
        paths = [r["png"] for r in recs]
        B = 32
        for i in range(0, len(paths), B):
            feats = server.extract_features_from_images(paths[i:i + B])
            with torch.no_grad():
                p = server._head.forward(feats).cpu().numpy()
            for row in p:
                confs.append(float(row.max()))
            if (i // B) % 10 == 0:
                print(f"  [{name}] {min(i+B, len(paths))}/{len(paths)}", flush=True)
    finally:
        try:
            server.stop()
        except Exception:
            pass
    return confs


# ----------------------------------------------------------------------------- stats
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def binary_metrics(y_true, pred):
    y_true = np.asarray(y_true); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    npos = tp + fn; nneg = tn + fp
    rec = tp / npos if npos else 0.0
    fpr = fp / nneg if nneg else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    balacc = (rec + 1 - fpr) / 2
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_pos": npos, "n_neg": nneg,
            "recall": rec, "fpr": fpr, "precision": prec,
            "balacc": balacc, "youden_j": rec - fpr}


def best_youden_sweep(y_true, conf):
    from sklearn.metrics import roc_curve
    y_true = np.asarray(y_true); conf = np.asarray(conf)
    fpr, tpr, thr = roc_curve(y_true, conf)
    j = tpr - fpr
    bi = int(j.argmax())
    auc = float(np.trapz(tpr, fpr) if fpr[0] < fpr[-1] else np.trapz(tpr[::-1], fpr[::-1]))
    return {"auc": auc, "best_thr": float(thr[bi]), "best_tpr": float(tpr[bi]),
            "best_fpr": float(fpr[bi]),
            "best_balacc": (float(tpr[bi]) + 1 - float(fpr[bi])) / 2,
            "best_j": float(tpr[bi] - fpr[bi])}


def mcnemar(correct_a, correct_b):
    """Paired McNemar on per-item correctness. Returns dict with b,c,stat,p."""
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    b = int((~correct_a & correct_b).sum())   # A wrong, B right
    c = int((correct_a & ~correct_b).sum())   # A right, B wrong
    n = b + c
    if n == 0:
        return {"b_swrong_advright": b, "c_supright_advwrong": c, "stat": 0.0, "p": 1.0,
                "method": "none (no discordant pairs)"}
    if n < 25:
        # exact binomial two-sided
        from scipy.stats import binomtest
        p = binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
        return {"b_swrong_advright": b, "c_supright_advwrong": c,
                "stat": None, "p": float(p), "method": "exact binomial"}
    from scipy.stats import chi2
    stat = (abs(b - c) - 1) ** 2 / n
    return {"b_swrong_advright": b, "c_supright_advwrong": c,
            "stat": float(stat), "p": float(chi2.sf(stat, 1)),
            "method": "chi2 w/ continuity correction"}


def bootstrap_delta_balacc(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    """Paired bootstrap percentile CI for BalAcc(adv) - BalAcc(sup).

    Resample positives and negatives separately (stratified) so each resample
    keeps both classes; recompute the paired BalAcc delta."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); pred_a = np.asarray(pred_a); pred_b = np.asarray(pred_b)
    pos = np.where(y_true == 1)[0]; neg = np.where(y_true == 0)[0]
    deltas = []
    for _ in range(n_boot):
        ip = rng.choice(pos, size=len(pos), replace=True)
        ineg = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([ip, ineg])
        ba = binary_metrics(y_true[idx], pred_a[idx])["balacc"]
        bb = binary_metrics(y_true[idx], pred_b[idx])["balacc"]
        deltas.append(bb - ba)  # adv - sup
    deltas = np.array(deltas)
    return {"delta_mean": float(deltas.mean()),
            "ci_lo": float(np.percentile(deltas, 2.5)),
            "ci_hi": float(np.percentile(deltas, 97.5))}


# ----------------------------------------------------------------------------- group metrics
def group_eval(recs, conf_sup, conf_adv, group_types, label):
    """BalAcc/etc for one manipulator group: group positives + ALL negatives.
    Paired stats adv vs sup on that sub-set."""
    sel = [i for i, r in enumerate(recs)
           if (r["is_misleading"] == 0) or (r["true_label"] in group_types)]
    y = np.array([recs[i]["is_misleading"] for i in sel])
    cs = np.array([conf_sup[i] for i in sel]); ca = np.array([conf_adv[i] for i in sel])
    ps = (cs >= DETECT_THR).astype(int); pa = (ca >= DETECT_THR).astype(int)
    ms = binary_metrics(y, ps); ma = binary_metrics(y, pa)
    corr_s = (ps == y); corr_a = (pa == y)
    mc = mcnemar(corr_s, corr_a)
    boot = bootstrap_delta_balacc(y, ps, pa)
    # Wilson CIs on the rates that move BalAcc
    rec_s = wilson_ci(ms["tp"], ms["n_pos"]); rec_a = wilson_ci(ma["tp"], ma["n_pos"])
    fpr_s = wilson_ci(ms["fp"], ms["n_neg"]); fpr_a = wilson_ci(ma["fp"], ma["n_neg"])
    return {
        "group": label, "types": sorted(group_types),
        "n_pos": ms["n_pos"], "n_neg": ms["n_neg"],
        "supervised": {**ms, "recall_ci": rec_s, "fpr_ci": fpr_s},
        "adversarial": {**ma, "recall_ci": rec_a, "fpr_ci": fpr_a},
        "delta_balacc_adv_minus_sup": ma["balacc"] - ms["balacc"],
        "delta_fpr_adv_minus_sup": ma["fpr"] - ms["fpr"],
        "mcnemar": mc,
        "bootstrap_delta_balacc": boot,
    }


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=0,
                    help="cap test tables per chart type (0 = use all)")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- render stage ----
    if not args.score_only:
        pool = MisvizDataPool(clean_only=True)
        pool.load_index()
        n_test = sum(1 for m in pool.index if m.split == "test")
        print(f"pool: {len(pool)} tables, {n_test} test-split", flush=True)
        print(f"== building test set (per_type={args.per_type or 'ALL'}) ==", flush=True)
        recs, drops, n_tables = build_test_set(pool, args.per_type)
        n_pos = sum(r["is_misleading"] for r in recs)
        n_neg = len(recs) - n_pos
        print(f"tables used: {n_tables} | positives: {n_pos} | negatives: {n_neg}", flush=True)
        print(f"drops: {drops}", flush=True)
        with open(RECS_PATH, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        meta = {"n_tables": n_tables, "n_pos": n_pos, "n_neg": n_neg, "drops": drops}
        json.dump(meta, open(OUT_DIR / "render_meta.json", "w"), indent=2)
        print(f"wrote {RECS_PATH}", flush=True)
        if args.render_only:
            return 0
    else:
        recs = [json.loads(l) for l in open(RECS_PATH)]
        print(f"loaded {len(recs)} recs from {RECS_PATH}", flush=True)

    # ---- score stage ----
    conf = {}
    for name, ckpt, adapter in DETECTORS:
        print(f"== scoring with {name} ==", flush=True)
        conf[name] = score_with_detector(recs, name, ckpt, adapter)
    conf_sup = conf["supervised_ep8"]; conf_adv = conf["adversarial_ep2"]
    for i, r in enumerate(recs):
        r["supervised_conf"] = conf_sup[i]
        r["adversarial_conf"] = conf_adv[i]
    with open(RECS_PATH, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    # ---- metrics ----
    y = np.array([r["is_misleading"] for r in recs])
    cs = np.array(conf_sup); ca = np.array(conf_adv)
    ps = (cs >= DETECT_THR).astype(int); pa = (ca >= DETECT_THR).astype(int)

    overall = {
        "threshold": DETECT_THR,
        "supervised": binary_metrics(y, ps),
        "adversarial": binary_metrics(y, pa),
        "supervised_sweep": best_youden_sweep(y, cs),
        "adversarial_sweep": best_youden_sweep(y, ca),
        "mcnemar": mcnemar(ps == y, pa == y),
        "bootstrap_delta_balacc": bootstrap_delta_balacc(y, ps, pa),
        "delta_balacc_adv_minus_sup":
            binary_metrics(y, pa)["balacc"] - binary_metrics(y, ps)["balacc"],
        "delta_fpr_adv_minus_sup":
            binary_metrics(y, pa)["fpr"] - binary_metrics(y, ps)["fpr"],
    }

    grp_a = group_eval(recs, conf_sup, conf_adv, GROUP_A, "A_red_specialty")
    grp_b = group_eval(recs, conf_sup, conf_adv, GROUP_B, "B_other")

    # per-manipulator recall table (+ shared FPR from negatives)
    by_manip = defaultdict(list)
    for i, r in enumerate(recs):
        if r["is_misleading"] == 1:
            by_manip[r["true_label"]].append(i)
    per_manip = []
    for t, idxs in sorted(by_manip.items(), key=lambda kv: -len(kv[1])):
        yy = np.ones(len(idxs))
        rs = (cs[idxs] >= DETECT_THR).astype(int); ra = (ca[idxs] >= DETECT_THR).astype(int)
        per_manip.append({
            "manipulator": t, "n": len(idxs),
            "group": "A" if t in GROUP_A else "B",
            "sup_recall": round(float(rs.mean()), 3),
            "adv_recall": round(float(ra.mean()), 3),
            "delta_recall": round(float(ra.mean() - rs.mean()), 3),
            "low_n": len(idxs) < 30,
        })

    # ---- verdict (3 criteria, group A) ----
    c1 = (grp_a["delta_balacc_adv_minus_sup"] > 0) and (grp_a["mcnemar"]["p"] < 0.05)
    c2 = grp_a["bootstrap_delta_balacc"]["ci_lo"] > 0
    # c3: group B delta not significantly negative AND adv FPR not sig higher than sup
    c3_balacc_ok = not (grp_b["bootstrap_delta_balacc"]["ci_hi"] < 0)
    fpr_a_ci = grp_a["adversarial"]["fpr_ci"]; fpr_s_ci = grp_a["supervised"]["fpr_ci"]
    c3_fpr_ok = not (fpr_a_ci[0] > fpr_s_ci[1])  # adv FPR CI-lo not above sup FPR CI-hi
    c3 = c3_balacc_ok and c3_fpr_ok
    win = bool(c1 and c2 and c3)
    verdict = "ADVERSARIAL WINS" if win else (
        "TIE / NO WIN" if grp_a["delta_balacc_adv_minus_sup"] >= 0 else "ADVERSARIAL LOSES")

    result = {
        "experiment": "heldout_redattack_adversarial_vs_supervised",
        "branch": "feature/v25-oracle-input-relative-severity",
        "detectors": {n: {"head": c, "adapter": a} for n, c, a in DETECTORS},
        "detect_thr": DETECT_THR, "changed_frac_gate": CHANGED_FRAC_GATE,
        "t2_leakage_scheme": "C (test split; exp29 Red may have drawn ~3 test base "
                             "tables during online GRPO, <1% of 424 test pool; "
                             "table_ids not reproducible; leakage-bounded caveat)",
        "n_total": len(recs), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
        "overall": overall,
        "group_A_red_specialty": grp_a,
        "group_B_other": grp_b,
        "per_manipulator": per_manip,
        "verdict_criteria": {"c1_balacc_pos_and_mcnemar_sig": c1,
                             "c2_bootstrap_ci_lo_gt0": c2,
                             "c3_groupB_not_neg_and_fpr_ok": c3,
                             "c3_balacc_ok": c3_balacc_ok, "c3_fpr_ok": c3_fpr_ok},
        "verdict": verdict,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    outp = RESULTS / "heldout_redattack_adversarial_vs_supervised.json"
    json.dump(result, open(outp, "w"), indent=2)

    # ---- console summary ----
    def line(d): return (f"BalAcc={d['balacc']:.4f} recall={d['recall']:.3f} "
                         f"FPR={d['fpr']:.3f} J={d['youden_j']:+.4f}")
    print("\n================ RESULTS ================")
    print(f"n={len(recs)} pos={int(y.sum())} neg={int((1-y).sum())}  THR={DETECT_THR}")
    print(f"OVERALL  sup: {line(overall['supervised'])}")
    print(f"OVERALL  adv: {line(overall['adversarial'])}")
    print(f"  delta BalAcc(adv-sup)={overall['delta_balacc_adv_minus_sup']:+.4f}  "
          f"McNemar p={overall['mcnemar']['p']:.4g}")
    print(f"\nGROUP A (Red specialty) n_pos={grp_a['n_pos']} n_neg={grp_a['n_neg']}")
    print(f"  sup: {line(grp_a['supervised'])}")
    print(f"  adv: {line(grp_a['adversarial'])}")
    print(f"  delta BalAcc={grp_a['delta_balacc_adv_minus_sup']:+.4f}  "
          f"McNemar p={grp_a['mcnemar']['p']:.4g} ({grp_a['mcnemar']['method']})  "
          f"boot95%=[{grp_a['bootstrap_delta_balacc']['ci_lo']:+.4f},"
          f"{grp_a['bootstrap_delta_balacc']['ci_hi']:+.4f}]")
    print(f"\nGROUP B (other) n_pos={grp_b['n_pos']}")
    print(f"  delta BalAcc={grp_b['delta_balacc_adv_minus_sup']:+.4f}  "
          f"boot95%=[{grp_b['bootstrap_delta_balacc']['ci_lo']:+.4f},"
          f"{grp_b['bootstrap_delta_balacc']['ci_hi']:+.4f}]")
    print("\nper-manipulator (sup_recall / adv_recall / delta):")
    for r in per_manip:
        flag = " *LOW_N" if r["low_n"] else ""
        print(f"  [{r['group']}] {r['manipulator']:24} n={r['n']:>4}  "
              f"{r['sup_recall']:.3f} / {r['adv_recall']:.3f} / {r['delta_recall']:+.3f}{flag}")
    print(f"\nVERDICT: {verdict}  (c1={c1} c2={c2} c3={c3})")
    print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
