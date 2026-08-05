"""Thesis demo (item 4) — D3.js renderer generalization for the Blue critic.

Positioning (be precise): this measures *how well the Blue critic generalizes to an
UNSEEN web renderer (D3)* — the renderer-shift line (matplotlib[train] -> plotly[idea3]
-> D3[here]). It is NOT "solving real-world street/poster charts" (D3 output is still a
clean chart, not a poster).

Design: the SAME honest/misleading chart SPEC is rendered three ways —
  matplotlib (the Blue critic's training renderer),
  plotly     (idea3's renderer-shift test),
  D3.js      (this test, via headless Chrome),
the ONLY variable being the renderer. We then score every image with the DEPLOYED Blue
critic (Phase2Critic, stage1_critic_r5.pt) and report honest-vs-misleading AUC per
renderer. The misleading manipulation is identical across renderers (it lives in the
shared spec: truncated y-min / log scale / reversed axis / aspect ratio, or in the
attacked DATA for cherry-pick / baseline-shift / outlier-hiding), so any AUC drop is
PURELY the renderer's effect. Pure forward use of existing weights; no training.

Parts:
  build : synthesize honest/attacked pairs, render matplotlib + plotly, export D3 specs
  (then run render_d3.mjs to produce the D3 PNGs)
  score : Phase2Critic scores matplotlib+plotly+d3 images -> per-renderer AUC/BalAcc

Usage:
  python experiments/thesis_demos/demo_d3_renderer.py --part build --target-pairs 45
  node   experiments/thesis_demos/d3render/render_d3.mjs
  CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_d3_renderer.py --part score
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.red_agent.combo_pipeline import RedComboPipeline  # noqa: E402
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

OUT = ROOT / "data/thesis_demos/d3"
IMG_MPL = OUT / "matplotlib"
IMG_PLOTLY = OUT / "plotly"
IMG_D3 = OUT / "d3"
SPECS = OUT / "specs.json"
RESULT = OUT / "d3_renderer_result.json"
CRITIC_PATH = ROOT / "outputs/phase2/stage1_critic_r5.pt"

# manipulators whose effect is fully carried by the shared spec (config axis fields)
# or by the attacked DATA -> reproducible identically in matplotlib / plotly / D3.
FAITHFUL_MANIPS = ["truncated_axis", "non_linear_scale", "inverted_axis",
                   "aspect_ratio_distortion", "cherry_picking",
                   "baseline_manipulation", "outlier_hiding"]
EFFECTIVE_FRAC = 0.002  # min plotly pixel change to count an attack as visible
SEV = 0.85


# --------------------------------------------------------------------------- #
# base tables (deterministic, varied) -> honest (config, df)
# --------------------------------------------------------------------------- #
def base_charts(rng) -> List[Tuple[str, pd.DataFrame, Any]]:
    """Return [(name, df, honest_config), ...] across families + single/multi series."""
    out: List[Tuple[str, pd.DataFrame, Any]] = []
    months = list(range(1, 13))
    cats5 = ["North", "South", "East", "West", "Central"]
    cats4 = ["Alpha", "Beta", "Gamma", "Delta"]

    def add(name, df, ctype, color=None):
        cfg = build_baseline_chart(df, ctype)
        # build_baseline_chart sometimes leaves x_field=None (plots vs index); pin it
        # to the intended domain column so all 3 renderers share the same x.
        if cfg.x_field is None:
            cfg.x_field = next((c for c in df.columns
                                if c not in (cfg.y_field, color)), df.columns[0])
        if color:
            cfg.color_field = color
        out.append((name, df, cfg))

    for i in range(4):  # single-series bars
        vals = np.round(rng.uniform(20, 200, len(cats5)), 1)
        add(f"bar1_{i}", pd.DataFrame({"region": cats5, "sales": vals}), "bar")
    for i in range(4):  # single-series lines (trend)
        base = rng.uniform(10, 40)
        vals = np.round(np.cumsum(rng.uniform(-3, 9, 12)) + base, 1)
        add(f"line1_{i}", pd.DataFrame({"month": months, "revenue": vals}), "line")
    for i in range(3):  # single-series scatter
        x = np.round(rng.uniform(0, 100, 60), 1)
        y = np.round(0.7 * x + rng.normal(0, 12, 60), 1)
        add(f"sca1_{i}", pd.DataFrame({"ad_spend": x, "conversions": y}), "scatter")
    for i in range(4):  # multi-series lines (long format)
        rows = []
        for s in cats4[:3]:
            base = rng.uniform(10, 50)
            series = np.cumsum(rng.uniform(-2, 8, 12)) + base
            for m, v in zip(months, series):
                rows.append({"month": m, "series": s, "value": round(float(v), 1)})
        add(f"linem_{i}", pd.DataFrame(rows), "line", color="series")
    for i in range(3):  # multi-series bars (long format)
        rows = []
        for s in cats4[:3]:
            for c in cats5:
                rows.append({"region": c, "series": s,
                             "value": round(float(rng.uniform(20, 160)), 1)})
        add(f"barm_{i}", pd.DataFrame(rows), "bar", color="series")
    for i in range(3):  # grouped scatter
        rows = []
        for g in cats4[:3]:
            cx, cy = rng.uniform(20, 80), rng.uniform(20, 80)
            for _ in range(25):
                rows.append({"x": round(float(cx + rng.normal(0, 8)), 1),
                             "y": round(float(cy + rng.normal(0, 8)), 1), "grp": g})
        add(f"scam_{i}", pd.DataFrame(rows), "scatter", color="grp")
    return out


def to_spec(cfg, df: pd.DataFrame, is_mis: bool, gt: List[str], sid: str,
            family: str) -> Dict[str, Any]:
    yax, xax = cfg.y_axis, cfg.x_axis
    cols = list(dict.fromkeys(c for c in [cfg.x_field, cfg.y_field, cfg.color_field] if c))
    sub = df[cols].copy()
    return {
        "sid": sid, "is_misleading": is_mis, "gt_types": gt, "family": family,
        "chart_type": cfg.chart_type, "x_field": cfg.x_field, "y_field": cfg.y_field,
        "color_field": cfg.color_field,
        "rows": json.loads(sub.to_json(orient="records")),
        "y_min": (float(yax.min_value) if yax and yax.min_value is not None else None),
        "y_scale": (yax.scale_type.value if yax and yax.scale_type else "linear"),
        "y_reversed": bool(yax.reversed) if yax else False,
        "x_reversed": bool(xax.reversed) if xax else False,
        "width": int(cfg.width or 720), "height": int(cfg.height or 460),
    }


def _png(df, cfg, backend) -> Optional[bytes]:
    try:
        r = render_chart(df, cfg, output_format="png", backend=backend)
        if r and r.success and r.data and r.backend.value == backend:
            return r.data
    except Exception:
        return None
    return None


def _changed_frac(a: bytes, b: bytes) -> float:
    import matplotlib.image as mpimg
    A = mpimg.imread(io.BytesIO(a), format="png")
    B = mpimg.imread(io.BytesIO(b), format="png")
    if A.shape != B.shape:
        return 1.0
    return float((np.abs(A[..., :3].mean(2) - B[..., :3].mean(2)) > 2 / 255).mean())


def build_phase(target_pairs: int, seed: int) -> int:
    for d in (IMG_MPL, IMG_PLOTLY, IMG_D3):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pipe = RedComboPipeline(use_oracle=False)
    bases = base_charts(rng)
    specs: List[Dict[str, Any]] = []
    drops: Dict[str, int] = {}
    n_pairs = 0

    def bump(k):
        drops[k] = drops.get(k, 0) + 1

    for name, df, honest_cfg in bases:
        if n_pairs >= target_pairs:
            break
        family = honest_cfg.chart_type
        clean_plotly = _png(df, honest_cfg, "plotly")
        clean_mpl = _png(df, honest_cfg, "matplotlib")
        if clean_plotly is None or clean_mpl is None:
            bump("clean_render_fail"); continue
        # try a few manipulators for this base; keep visible+applicable ones
        manips = list(rng.permutation(FAITHFUL_MANIPS))
        made = 0
        for manip in manips:
            if n_pairs >= target_pairs or made >= 2:
                break
            try:
                res = pipe.generate(honest_cfg, df, [(manip, SEV)])
            except Exception:
                bump("red_error"); continue
            if not res.labels:
                bump("not_applicable"); continue
            atk_plotly = _png(res.modified_data, res.modified_config, "plotly")
            atk_mpl = _png(res.modified_data, res.modified_config, "matplotlib")
            if atk_plotly is None or atk_mpl is None:
                bump("attack_render_fail"); continue
            if _changed_frac(clean_plotly, atk_plotly) < EFFECTIVE_FRAC:
                bump("attack_invisible"); continue
            sid = f"{name}_{manip}"
            # write honest (once per base, tagged with first kept manip's pairing) + attack
            sid_neg = f"{sid}_neg"; sid_pos = f"{sid}_pos"
            (IMG_MPL / f"{sid_neg}.png").write_bytes(clean_mpl)
            (IMG_PLOTLY / f"{sid_neg}.png").write_bytes(clean_plotly)
            (IMG_MPL / f"{sid_pos}.png").write_bytes(atk_mpl)
            (IMG_PLOTLY / f"{sid_pos}.png").write_bytes(atk_plotly)
            specs.append(to_spec(honest_cfg, df, False, [], sid_neg, family))
            specs.append(to_spec(res.modified_config, res.modified_data, True,
                                 list(res.labels), sid_pos, family))
            n_pairs += 1; made += 1
    SPECS.write_text(json.dumps({"specs": specs,
        "img_dirs": {"matplotlib": str(IMG_MPL), "plotly": str(IMG_PLOTLY), "d3": str(IMG_D3)},
        "n_pairs": n_pairs, "drops": drops, "sev": SEV}, indent=2))
    fam = {}
    for s in specs:
        if s["is_misleading"]:
            fam[s["family"]] = fam.get(s["family"], 0) + 1
    print(f"[build] {n_pairs} pairs ({len(specs)} imgs) | family(mis)={fam} | drops={drops}")
    print(f"[build] wrote matplotlib+plotly PNGs + {SPECS}")
    print(f"[build] NEXT: node experiments/thesis_demos/d3render/render_d3.mjs")
    return 0


# --------------------------------------------------------------------------- #
def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(scores, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = {}
    start = 0
    for i, c in enumerate(cnt):
        avg[i] = (start + 1 + start + c) / 2.0
        start += c
    ranks = np.array([avg[i] for i in inv])
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _balacc_best(scores: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    best = (-1.0, 0.5, 0.0, 0.0)
    for t in np.unique(scores):
        pred = scores >= t
        tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
        rec = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        ba = (rec + (1 - fpr)) / 2
        if ba > best[0]:
            best = (ba, float(t), rec, fpr)
    return best


def score_phase() -> int:
    from PIL import Image
    from experiments.phase2.phase2_core import Phase2Critic

    blob = json.loads(SPECS.read_text())
    specs = blob["specs"]
    critic = Phase2Critic(critic_path=CRITIC_PATH, device="cuda")
    tau = float(critic.tau)
    renderers = {"matplotlib": IMG_MPL, "plotly": IMG_PLOTLY, "d3": IMG_D3}
    per = {}
    rows = {s["sid"]: {"is_misleading": s["is_misleading"], "family": s["family"],
                       "gt_types": s["gt_types"]} for s in specs}
    for rname, rdir in renderers.items():
        ys, ps, missing = [], [], 0
        for s in specs:
            p = rdir / f"{s['sid']}.png"
            if not p.exists():
                missing += 1
                continue
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                missing += 1
                continue
            pmis = critic.score_one(img)
            rows[s["sid"]][f"pmis_{rname}"] = float(pmis)
            ys.append(int(s["is_misleading"])); ps.append(float(pmis))
        ys = np.array(ys); ps = np.array(ps)
        if len(ys) and ys.min() != ys.max():
            auc = _auc(ps, ys)
            ba, t, rec, fpr = _balacc_best(ps, ys)
            ba_tau = None
            pred = ps >= tau
            tp = int((pred & (ys == 1)).sum()); fn = int((~pred & (ys == 1)).sum())
            tn = int((~pred & (ys == 0)).sum()); fp = int((pred & (ys == 0)).sum())
            rec_tau = tp / (tp + fn) if tp + fn else 0.0
            fpr_tau = fp / (fp + tn) if fp + tn else 0.0
            ba_tau = (rec_tau + (1 - fpr_tau)) / 2
        else:
            auc = ba = t = rec = fpr = ba_tau = rec_tau = fpr_tau = float("nan")
        per[rname] = {"n": int(len(ys)), "n_missing": missing, "auc": auc,
                      "balacc_bestYouden": ba, "thr_bestYouden": t,
                      "recall_bestYouden": rec, "fpr_bestYouden": fpr,
                      "balacc_at_tau": ba_tau, "recall_at_tau": rec_tau,
                      "fpr_at_tau": fpr_tau,
                      "pos_mean": float(ps[ys == 1].mean()) if (ys == 1).any() else None,
                      "neg_mean": float(ps[ys == 0].mean()) if (ys == 0).any() else None}
        print(f"[{rname:10s}] n={per[rname]['n']:3d} AUC={auc:.3f} "
              f"BalAcc(bestY)={ba:.3f} (rec {rec:.2f}/fpr {fpr:.2f}) "
              f"BalAcc@tau={ba_tau:.3f}  missing={missing}")

    summary = {"critic": str(CRITIC_PATH.relative_to(ROOT)), "tau": tau,
               "n_pairs": blob["n_pairs"], "renderers": per,
               "drop_train_to_d3": ((per["matplotlib"]["auc"] - per["d3"]["auc"])
                                    if not np.isnan(per["d3"]["auc"]) else None),
               "drop_plotly_to_d3": ((per["plotly"]["auc"] - per["d3"]["auc"])
                                     if not np.isnan(per["d3"]["auc"]) else None)}
    RESULT.write_text(json.dumps({"summary": summary, "per_sample": rows}, indent=2))
    print(f"\nmatplotlib(train) AUC {per['matplotlib']['auc']:.3f} | "
          f"plotly AUC {per['plotly']['auc']:.3f} | D3 AUC {per['d3']['auc']:.3f}")
    print(f"renderer-shift drop train->D3 = {summary['drop_train_to_d3']}")
    print(f"wrote {RESULT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["build", "score"], required=True)
    ap.add_argument("--target-pairs", type=int, default=45)
    ap.add_argument("--seed", type=int, default=20260616)
    args = ap.parse_args()
    if args.part == "build":
        return build_phase(args.target_pairs, args.seed)
    return score_phase()


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
