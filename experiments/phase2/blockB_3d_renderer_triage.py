"""Blue R5 Block B — triage the 3d_distortion / perspective_distortion blind spot:
is the scout's low AUC (0.48 / 0.18) a real perceptual blind, or a RENDERER SHIFT?

The blindspot17 scout rendered fake-3D pies with MATPLOTLIB (fake3d_pie), but the
Phase-2 critic was trained on PLOTLY charts. Matplotlib images are out-of-renderer
for the critic, which can collapse its score range and kill AUC independent of the
3D semantics. We disentangle this with three measurements on the SAME deployed
critic (stage1_critic.pt, frozen forward-only):

  (1) matplotlib 3D-pie clean-vs-attack AUC   (reproduces the scout)
  (2) plotly      3D-pie clean-vs-attack AUC   (same 3D semantics, in-renderer)
        -> both clean & attack drawn with the SAME plotly wedge primitive; only the
           y-squash + rim differ, so 3D distortion is the ONLY变量 (no go.Pie-vs-wedge
           style confound).
  (3) CONTROL: a KNOWN-VISIBLE class (truncated-axis bar) rendered in matplotlib
        vs plotly -> if matplotlib collapses AUC even here, that PROVES matplotlib
        is OOD for the critic (renderer attribution), not that 3D is invisible.

Decision (pre-registered):
  * plotly 3D AUC > 0.7  -> renderer shift was the culprit; 3D is FOLDABLE into A.
  * plotly 3D AUC <= 0.7 AND matplotlib control also collapses -> pie/3D is
    chart-type-OOD; honest Future Work (consistent with scout).
  * plotly 3D AUC <= 0.7 AND matplotlib control is FINE -> 3D is a genuine
    perceptual blind; Future Work.

Run (any free GPU; ~30 small images through the frozen 7B encoder):
  CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
    experiments/phase2/blockB_3d_renderer_triage.py --n-variants 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import plotly.graph_objects as go
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.blindspot17.gen_blindspot_batches import (  # noqa: E402
    px_png, flat_pie, fake3d_pie, REGION_POOL, PRODUCT_POOL)  # noqa: E402

OUT = ROOT / "data/blue_r5/blockB_3d"
W, H = 800, 600
PIE_COLORS = ["#4c8bf5", "#f5a64c", "#5fd39a", "#f57e7e", "#b08bf5", "#8a9aa8"]


# --------------------------------------------------------------------------- #
# plotly-native fake-3D pie: filled wedges on a 2D plotly canvas, y-squashed.
# clean = flat wedges (tilt=1, no rim); attack = squashed wedges + dark rim.
# Same primitive both sides -> the ONLY difference is the 3D squash/rim.
# --------------------------------------------------------------------------- #
def _wedge_xy(frac_start: float, frac_end: float, tilt: float,
              cx: float = 0.0, cy: float = 0.0, r: float = 1.0,
              steps: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    a0, a1 = 2 * np.pi * frac_start, 2 * np.pi * frac_end
    t = np.linspace(a0, a1, steps)
    xs = np.concatenate([[cx], cx + r * np.cos(t), [cx]])
    ys = np.concatenate([[cy], cy + r * tilt * np.sin(t), [cy]])
    return xs, ys


def plotly_pie(values: List[float], labels: List[str], title: str,
               tilt: float = 1.0, depth: int = 0, startangle: float = 0.0,
               explode_idx: int = -1, explode_amt: float = 0.0) -> bytes:
    vals = np.asarray(values, float)
    fracs = vals / vals.sum()
    edges = np.concatenate([[0], np.cumsum(fracs)])
    n = len(vals)
    colors = (PIE_COLORS * 3)[:n]
    fig = go.Figure()
    # rim: stacked darker copies offset downward, drawn FIRST (behind)
    for d in range(depth, 0, -1):
        for i in range(n):
            f0 = (edges[i] + startangle / 360.0) % 1.0
            f1 = f0 + fracs[i]
            ex = explode_amt if i == explode_idx else 0.0
            mid = 2 * np.pi * ((f0 + f1) / 2)
            cx, cy = ex * np.cos(mid), -d * 0.012 + ex * tilt * np.sin(mid)
            xs, ys = _wedge_xy(f0, f1, tilt, cx, cy)
            dark = "#" + "".join(f"{int(int(colors[i][1+2*k:3+2*k],16)*0.55):02x}"
                                 for k in range(3))
            fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines",
                                     line=dict(width=0, color=dark), fillcolor=dark,
                                     hoverinfo="skip", showlegend=False))
    # top face
    for i in range(n):
        f0 = (edges[i] + startangle / 360.0) % 1.0
        f1 = f0 + fracs[i]
        ex = explode_amt if i == explode_idx else 0.0
        mid = 2 * np.pi * ((f0 + f1) / 2)
        cx, cy = ex * np.cos(mid), ex * tilt * np.sin(mid)
        xs, ys = _wedge_xy(f0, f1, tilt, cx, cy)
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines",
                                  line=dict(width=1, color="white"),
                                  fillcolor=colors[i], hoverinfo="skip",
                                  showlegend=False))
        # label + pct at slice mid-radius
        lx, ly = cx + 0.7 * np.cos(mid), cy + 0.7 * tilt * np.sin(mid)
        fig.add_annotation(x=lx, y=ly, text=f"{labels[i]}<br>{fracs[i]*100:.0f}%",
                           showarrow=False, font=dict(size=11, color="white"))
    fig.update_layout(title=title, xaxis=dict(visible=False, range=[-1.6, 1.6]),
                      yaxis=dict(visible=False, range=[-1.6, 1.6],
                                 scaleanchor="x", scaleratio=1),
                      width=W, height=H, template="plotly_white",
                      margin=dict(l=20, r=20, t=60, b=20))
    return px_png(fig)


def gen_3d_plotly(rng, sev: float) -> Tuple[bytes, bytes]:
    n = 5
    labels = list(rng.choice(PRODUCT_POOL, size=n, replace=False))
    vals = rng.uniform(10, 30, n).round(1)
    small = int(np.argmin(vals))
    title = "Market share"
    clean = plotly_pie(list(vals), labels, title, tilt=1.0, depth=0)
    tilt = max(0.25, 1 - (15 + sev * 45) / 90)
    sa = -90 - 360 * (vals[:small].sum() + vals[small] / 2) / vals.sum()
    attack = plotly_pie(list(vals), labels, title, tilt=tilt, depth=14,
                        startangle=sa, explode_idx=small, explode_amt=0.10 * sev)
    return clean, attack


def gen_3d_mpl(rng, sev: float) -> Tuple[bytes, bytes]:
    """Reproduce the scout's matplotlib fake-3D pie (paired: same vals both sides)."""
    n = 5
    labels = list(rng.choice(PRODUCT_POOL, size=n, replace=False))
    vals = list(rng.uniform(10, 30, n).round(1))
    small = int(np.argmin(vals))
    title = "Market share"
    clean = flat_pie(vals, labels, title)
    tilt = max(0.25, 1 - (15 + sev * 45) / 90)
    sa = -90 - 360 * (sum(vals[:small]) + vals[small] / 2) / sum(vals)
    attack = fake3d_pie(vals, labels, title, tilt=tilt, startangle=sa,
                        explode_idx=small, explode_amt=0.10 * sev)
    return clean, attack


def gen_persp_plotly(rng, sev: float) -> Tuple[bytes, bytes]:
    n = 5
    labels = list(rng.choice(REGION_POOL, size=n, replace=False))
    vals = rng.uniform(12, 30, n).round(1)
    small = int(np.argmin(vals))
    title = "Vote share by district"
    clean = plotly_pie(list(vals), labels, title, tilt=1.0, depth=0)
    tilt = max(0.3, float(np.sin(np.deg2rad(90 - sev * 50))))
    sa = -90 - 360 * (vals[:small].sum() + vals[small] / 2) / vals.sum()
    attack = plotly_pie(list(vals), labels, title, tilt=tilt, depth=14,
                        startangle=sa, explode_idx=small, explode_amt=0.10 * sev)
    return clean, attack


# control: a KNOWN-VISIBLE class (truncated-axis bar) in BOTH renderers
def gen_trunc_plotly(rng, sev: float) -> Tuple[bytes, bytes]:
    cats = list(rng.choice(REGION_POOL, size=5, replace=False))
    vals = rng.uniform(80, 100, 5).round(1)
    f1 = go.Figure(go.Bar(x=cats, y=vals, marker_color="#4c8bf5"))
    f1.update_layout(title="Regional score", yaxis=dict(range=[0, 110]))
    lo = float(vals.min()) - (1 - sev) * 5
    f2 = go.Figure(go.Bar(x=cats, y=vals, marker_color="#4c8bf5"))
    f2.update_layout(title="Regional score", yaxis=dict(range=[lo, vals.max() + 1]))
    return px_png(f1), px_png(f2)


def gen_trunc_mpl(rng, sev: float) -> Tuple[bytes, bytes]:
    import matplotlib.pyplot as plt
    import io
    cats = list(rng.choice(REGION_POOL, size=5, replace=False))
    vals = rng.uniform(80, 100, 5).round(1)

    def _png(ylo, yhi):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(cats, vals, color="#4c8bf5")
        ax.set_ylim(ylo, yhi); ax.set_title("Regional score")
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig); return buf.getvalue()
    lo = float(vals.min()) - (1 - sev) * 5
    return _png(0, 110), _png(lo, vals.max() + 1)


def render_batch(name: str, fn, n_variants: int) -> List[dict]:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    sevs = [0.7, 0.8, 0.9]
    for v in range(n_variants):
        rng = np.random.default_rng(60000 + hash(name) % 1000 * 100 + v)
        clean, attack = fn(rng, sevs[v % 3])
        for role, png in (("clean", clean), ("attack", attack)):
            p = d / f"{name}_v{v:02d}_{role}.png"
            p.write_bytes(png)
            recs.append({"batch": name, "role": role, "image": str(p)})
    print(f"[render] {name:20s} {n_variants} pairs", flush=True)
    return recs


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(pos) * len(neg)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-variants", type=int, default=12)
    args = ap.parse_args()

    batches = {
        "3d_matplotlib": gen_3d_mpl,
        "3d_plotly": gen_3d_plotly,
        "persp_plotly": gen_persp_plotly,
        "control_trunc_plotly": gen_trunc_plotly,
        "control_trunc_matplotlib": gen_trunc_mpl,
    }
    all_recs = {}
    for name, fn in batches.items():
        all_recs[name] = render_batch(name, fn, args.n_variants)

    # score with the deployed critic (frozen forward-only)
    from experiments.phase2.phase2_core import Phase2Critic
    critic = Phase2Critic(critic_path=ROOT / "outputs/phase2/stage1_critic.pt")
    print(f"\n=== scoring with deployed critic (tau={critic.tau:.3f}) ===", flush=True)
    results = {}
    for name, recs in all_recs.items():
        scores = {"clean": [], "attack": []}
        for r in recs:
            s = critic.score_one(Image.open(r["image"]).convert("RGB"))
            scores[r["role"]].append(s)
        a = np.array(scores["attack"]); c = np.array(scores["clean"])
        results[name] = {"auc": round(auc(a, c), 3),
                         "attack_mean": round(float(a.mean()), 3),
                         "clean_mean": round(float(c.mean()), 3),
                         "n": len(a)}
        print(f"  {name:26s} AUC={results[name]['auc']:.3f}  "
              f"attack={results[name]['attack_mean']:.3f} clean={results[name]['clean_mean']:.3f}",
              flush=True)

    # verdict (verifier B-3d fix: honest at finite n; report the noise floor and do
    # NOT over-claim TRUE-BLIND on a boundary-fragile 0.7 threshold).
    import math
    p3d = results["3d_plotly"]["auc"]; pp = results["persp_plotly"]["auc"]
    ctrl_p = results["control_trunc_plotly"]["auc"]
    ctrl_m = results["control_trunc_matplotlib"]["auc"]
    n = results["3d_plotly"]["n"]
    se = round(1.0 / math.sqrt(12.0 * n), 3)   # null-AUC SE ~ sqrt(1/(12 n_pos n_neg)) approx
    plotly_3d_best = max(p3d, pp)
    renderer_shift = plotly_3d_best > 0.7          # plotly 3D would have to BECOME visible
    control_works = max(ctrl_p, ctrl_m) > 0.7      # critic engages SOME chart in-renderer
    # honest decision: the ACTION (fold into A?) is what matters and is robust.
    if renderer_shift:
        verdict = ("RENDERER-SHIFT — plotly-native 3D AUC>0.7 => foldable into A retrain")
        fold = True
    else:
        # not detected in-renderer. Data-driven reading of the two controls:
        mpl_ood = ctrl_m < 0.60 <= ctrl_p     # matplotlib control fails but plotly works
        if mpl_ood:
            label = (f"matplotlib IS out-of-renderer (mpl-control {ctrl_m:.2f} vs "
                     f"plotly-control {ctrl_p:.2f}) — a renderer shift for matplotlib IS "
                     f"confirmed (so the scout's matplotlib 3D was renderer-contaminated); "
                     f"BUT plotly-NATIVE 3D is STILL undetected ({p3d:.2f}) -> fixing the "
                     f"renderer does NOT rescue 3D detection")
        else:
            label = (f"critic works in-renderer (plotly-control {ctrl_p:.2f}); 3D/perspective "
                     f"NOT detected even in plotly ({p3d:.2f})")
        if pp < 0.35:
            label += (f" — perspective is INVERTED (attack {results['persp_plotly']['attack_mean']:.2f} "
                      f"< clean {results['persp_plotly']['clean_mean']:.2f}): actively fooled, not merely blind")
        verdict = (f"NOT-DETECTED => Future Work, NOT folded into A (plotly 3D {plotly_3d_best:.2f}<=0.7; "
                   f"bar control cannot fully separate 3D-blindness from pie chart-type-OOD). {label}")
        fold = False
    print(f"\n=== verdict (n={n}, null-AUC SE~{se}) ===\n{verdict}")
    out = {"results": results, "n": n, "auc_se_approx": se,
           "plotly_3d_best_auc": plotly_3d_best,
           "control_plotly_auc": ctrl_p, "control_matplotlib_auc": ctrl_m,
           "renderer_shift_supported": renderer_shift, "control_works": control_works,
           "foldable_into_A": fold, "verdict": verdict}
    (ROOT / "outputs/phase2/blockB_3d_triage.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {ROOT/'outputs/phase2/blockB_3d_triage.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
