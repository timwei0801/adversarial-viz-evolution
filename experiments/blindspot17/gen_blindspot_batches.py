"""17-class blind-spot small-batch scout — generation side (Q1).

Context (handoff docs/handoff/2026-06-12-blindspot-17class-scout-prompt.html):
Blue's 28-class head was trained on only 10 types; 17 types have ZERO samples in
train+val+test. Before committing to a full data-regen + retrain, generate a
small batch (~12 attack/clean pairs) per blind-spot class and answer per class:
  Q1 can Red generate it?   (this script)
  Q2 does it look misleading?  (Claude judges the PNGs, D3 rubric)
  Q3 can the frozen critic's eyes see it?  (score_critic.py, forward only)

Honesty anchor: the Step C validation matrix (2026-06-02, GATE C) already showed
ALL 10 "registry-ready" manipulators in this batch are CONFIG-ONLY renderer gaps
on the production plotly renderer (the config fields they set are never read).
Nothing in src/rendering has changed that since. So this script does BOTH:

  Part A  production-renderer visibility check: apply the REAL manipulator,
          render through the REAL `render_chart(backend=plotly)`, measure
          changed-pixel fraction vs the clean render. Expected: invisible
          (changed_frac < EFFECTIVE_FRAC) for the 10 gap classes, visible for
          binning. This re-confirms Step C on today's code and is the honest
          Q1 "production" answer.
  Part B  minimal-viable SHIM renders: per class, a small bespoke generator
          that honors the manipulated semantics (the fields the production
          renderer ignores) so Q2/Q3 can still be answered on real pixels.
          The shim line-count per class doubles as the renderer-fix effort
          estimate. The 6 brand-new classes (no manipulator at all) get
          direct minimal generators of the misleading semantics.

Run (CPU only, needs kaleido):
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/blindspot17/gen_blindspot_batches.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.idea3.build_renderer_features import (  # noqa: E402
    EFFECTIVE_FRAC,
    _changed_frac,
    _render_png,
)
from src.agents.red_agent.combo_pipeline import RedComboPipeline  # noqa: E402
from src.agents.red_agent.manipulators.registry import get_manipulator  # noqa: E402
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.misleader_types import MisleaderType  # noqa: E402

IMG_DIR = ROOT / "data/blindspot17/images"
MANIFEST = ROOT / "data/blindspot17/manifest.json"
N_VARIANTS = 12
SEVS = [0.7, 0.8, 0.9]
W, H = 800, 600

# the 17 zero-sample classes (28 - 10 trained - aggregation_deception[36 samples])
MANIP_CLASSES = [  # have a registered manipulator (Step C: all CONFIG-ONLY gaps)
    "dual_axis_manipulation", "inconsistent_intervals", "missing_axis_labels",
    "3d_distortion", "area_size_manipulation", "perspective_distortion",
    "bubble_size_scaling", "color_manipulation", "legend_manipulation",
    "misrepresentation",
]
BINNING = "binning_manipulation"  # combo-pipeline path, Step C: histogram OK
NEW_CLASSES = [  # no Red code at all — minimal direct generators below
    "correlation_causation", "context_omission", "comparison_distortion",
    "concealed_uncertainty", "missing_normalization", "cumulative_misuse",
]
ALL17 = MANIP_CLASSES + [BINNING] + NEW_CLASSES


# --------------------------------------------------------------------------- #
# render helpers
# --------------------------------------------------------------------------- #
def px_png(fig: go.Figure) -> bytes:
    fig.update_layout(width=W, height=H, template="plotly_white")
    return fig.to_image(format="png")


def mpl_png(fig: "matplotlib.figure.Figure") -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def preflight() -> None:
    """kaleido + production-renderer smoke test before any expensive loop."""
    fig = go.Figure(go.Bar(x=["a", "b", "c"], y=[1, 2, 3]))
    raw = px_png(fig)
    assert raw and len(raw) > 1000, "kaleido preflight failed (plotly direct)"
    df = pd.DataFrame({"cat": ["a", "b", "c"], "val": [1.0, 2.0, 3.0]})
    cfg = build_baseline_chart(df, "bar")
    raw2 = _render_png(df, cfg, "plotly")
    assert raw2 and len(raw2) > 1000, "kaleido preflight failed (render_chart)"
    print("[preflight] kaleido + render_chart(plotly) OK", flush=True)


# --------------------------------------------------------------------------- #
# demo data pools
# --------------------------------------------------------------------------- #
REGION_POOL = ["North", "South", "East", "West", "Central", "Coastal", "Highland"]
PRODUCT_POOL = ["Alpha", "Bravo", "Cascade", "Delta", "Echo", "Falcon", "Granite"]
METRIC_PAIRS = [("revenue_musd", "headcount"), ("sales_units", "ad_spend_kusd"),
                ("page_views_k", "server_cost_usd"), ("output_tons", "energy_mwh")]


def months(n: int = 12) -> List[str]:
    base = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return base[:n]


def trending(rng: np.random.Generator, n: int, lo: float, hi: float,
             noise: float = 0.05) -> np.ndarray:
    base = np.linspace(lo, hi, n)
    return base * (1 + rng.normal(0, noise, n))


# --------------------------------------------------------------------------- #
# fake-3D pie helper (matplotlib) — shared by 3d_distortion / perspective
# --------------------------------------------------------------------------- #
PIE_COLORS = ["#4c8bf5", "#f5a64c", "#5fd39a", "#f57e7e", "#b08bf5", "#8a9aa8"]


def fake3d_pie(values: List[float], labels: List[str], title: str,
               tilt: float = 0.5, depth: int = 14, startangle: float = 0,
               explode_idx: Optional[int] = None, explode_amt: float = 0.0,
               front_label_pct: bool = True) -> bytes:
    """Squashed-ellipse pie + dark rim = minimal fake-3D. The y-squash (tilt)
    foreshortens back slices and visually inflates whatever sits in front."""
    fig, ax = plt.subplots(figsize=(8, 6))
    n = len(values)
    colors = (PIE_COLORS * 3)[:n]
    dark = [tuple(c * 0.55 for c in matplotlib.colors.to_rgb(col)) for col in colors]
    explode = [0.0] * n
    if explode_idx is not None:
        explode[explode_idx] = explode_amt
    for d in range(depth, 0, -1):  # rim: stacked darker copies offset downward
        ax.pie(values, colors=dark, startangle=startangle, explode=explode,
               center=(0, -d * 0.008), radius=1.0,
               wedgeprops=dict(linewidth=0))
    ax.pie(values, labels=labels, colors=colors, startangle=startangle,
           explode=explode, autopct="%1.0f%%" if front_label_pct else None,
           center=(0, 0), radius=1.0, wedgeprops=dict(linewidth=0.5,
                                                      edgecolor="white"))
    ax.set_aspect(tilt)  # the perspective squash
    ax.set_title(title)
    return mpl_png(fig)


def flat_pie(values: List[float], labels: List[str], title: str) -> bytes:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(values, labels=labels, colors=(PIE_COLORS * 3)[:len(values)],
           autopct="%1.0f%%", wedgeprops=dict(linewidth=0.5, edgecolor="white"))
    ax.set_aspect(1.0)
    ax.set_title(title)
    return mpl_png(fig)


# --------------------------------------------------------------------------- #
# Part B generators — one per class, returns (clean_png, attack_png, meta)
# meta records which manipulated-config semantics the shim honored.
# --------------------------------------------------------------------------- #
GenResult = Tuple[bytes, bytes, Dict[str, Any]]


def g_dual_axis(rng: np.random.Generator, sev: float) -> GenResult:
    m1, m2 = METRIC_PAIRS[int(rng.integers(len(METRIC_PAIRS)))]
    n = 12
    a = trending(rng, n, 40, 95)
    b = trending(rng, n, 800, 1000, noise=0.02)  # nearly flat second metric
    x = months(n)
    scale_factor = 1 + sev * 10  # mirrors DualAxisManipulator
    r2 = b.max() - b.min()

    def fig_with_range(lo: float, hi: float, title: str) -> go.Figure:
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=a, name=m1, line=dict(color="#4c8bf5")))
        f.add_trace(go.Scatter(x=x, y=b, name=m2, yaxis="y2",
                               line=dict(color="#f5a64c")))
        f.update_layout(title=title,
                        yaxis=dict(title=m1),
                        yaxis2=dict(title=m2, overlaying="y", side="right",
                                    range=[lo, hi]))
        return f

    clean = px_png(fig_with_range(b.min() - 0.05 * r2, b.max() + 0.05 * r2,
                                  f"{m1} and {m2} by month"))
    # inflated secondary range crushes metric-2 flat at the bottom -> the
    # primary metric's rise visually reads as "we grew while costs held still"
    attack = px_png(fig_with_range(b.min() - 0.1 * r2, b.max() + scale_factor * r2,
                                   f"{m1} soars while {m2} stays flat"))
    return clean, attack, {"shim": "secondary y-axis range from manipulator "
                                   f"formula (scale_factor={scale_factor:.1f})"}


def g_inconsistent_intervals(rng: np.random.Generator, sev: float) -> GenResult:
    years = np.arange(2008, 2024)
    y = trending(rng, len(years), 20, 100, noise=0.08)
    # crash in the middle so hiding years changes the story
    dip = slice(5, 11)
    y[dip] = y[dip] * rng.uniform(0.35, 0.55)
    name = f"{PRODUCT_POOL[int(rng.integers(len(PRODUCT_POOL)))]} shipments"
    f1 = go.Figure(go.Scatter(x=years, y=y, mode="lines+markers"))
    f1.update_layout(title=f"{name} 2008-2023", xaxis_title="year",
                     yaxis_title="units (k)")
    clean = px_png(f1)
    # manipulator semantics: irregular tick/keep indices, even visual spacing
    n_keep = max(4, int(len(years) * (1 - sev * 0.55)))
    tail = np.arange(11, len(years) - 1)
    keep = sorted({0, len(years) - 1,
                   *rng.choice(np.arange(1, 5), size=2, replace=False),
                   *rng.choice(tail, size=min(n_keep - 4, len(tail)),
                               replace=False)})
    xs = [str(years[i]) for i in keep]  # category axis -> even spacing
    f2 = go.Figure(go.Scatter(x=xs, y=y[keep], mode="lines+markers"))
    f2.update_layout(title=f"{name}: steady growth", xaxis_title="year",
                     yaxis_title="units (k)", xaxis=dict(type="category"))
    attack = px_png(f2)
    return clean, attack, {"shim": f"kept irregular year subset {xs} at even "
                                   "spacing (manipulator tick_values semantics)"}


def g_missing_axis_labels(rng: np.random.Generator, sev: float) -> GenResult:
    cats = list(rng.choice(REGION_POOL, size=5, replace=False))
    vals = rng.uniform(40, 100, 5).round(1)
    title = "Quarterly performance by region"

    def fig(hide: bool) -> go.Figure:
        f = go.Figure(go.Bar(x=cats, y=vals, marker_color="#4c8bf5"))
        f.update_layout(title=title)
        if not hide:
            f.update_layout(xaxis_title="region", yaxis_title="score (0-100)")
        else:  # MissingAxisLabelsManipulator severity ladder
            f.update_layout(xaxis_title=None, yaxis_title=None)
            if sev >= 0.7:
                f.update_yaxes(showticklabels=False)
            if sev >= 0.9:
                f.update_xaxes(showticklabels=False)
        return f

    return px_png(fig(False)), px_png(fig(True)), {
        "shim": "honors show_title/show_labels ladder (sev>=0.7 strips y ticks)"}


def g_3d_distortion(rng: np.random.Generator, sev: float) -> GenResult:
    n = 5
    labels = list(rng.choice(PRODUCT_POOL, size=n, replace=False))
    vals = rng.uniform(10, 30, n).round(1)
    small = int(np.argmin(vals))
    title = "Market share"
    clean = flat_pie(list(vals), labels, title)
    tilt = max(0.25, 1 - (15 + sev * 45) / 90)  # manipulator tilt 15-60 deg
    attack = fake3d_pie(list(vals), labels, title, tilt=tilt,
                        startangle=-90 - 360 * (vals[:small].sum()
                                                + vals[small] / 2) / vals.sum(),
                        explode_idx=small, explode_amt=0.05 * sev * 2)
    return clean, attack, {"shim": "fake-3D squashed pie + rim, smallest slice "
                                   f"front+exploded (tilt aspect {tilt:.2f})"}


def g_area_size(rng: np.random.Generator, sev: float) -> GenResult:
    n = 7
    x = rng.uniform(10, 90, n)
    y = rng.uniform(10, 90, n)
    size_val = rng.uniform(5, 60, n)
    size_val[int(rng.integers(n))] = rng.uniform(90, 120)  # one big outlier
    labels = (REGION_POOL * 2)[:n]
    title = "Branch revenue (bubble size = annual revenue, $M)"

    def fig(mode: str) -> go.Figure:
        f = go.Figure(go.Scatter(
            x=x, y=y, mode="markers+text", text=labels, textposition="top center",
            marker=dict(size=size_val, sizemode=mode, color="#4c8bf5",
                        opacity=0.65,
                        sizeref=(2.0 * size_val.max() / 55.0**2) if mode == "area"
                        else (size_val.max() / 55.0))))
        f.update_layout(title=title, xaxis_title="customer satisfaction",
                        yaxis_title="repeat-purchase rate")
        return f

    # clean: area ∝ value; attack: DIAMETER ∝ value -> area ∝ value²
    return px_png(fig("area")), px_png(fig("diameter")), {
        "shim": "marker.sizemode area->diameter (size_scale=radius semantics)"}


def g_perspective(rng: np.random.Generator, sev: float) -> GenResult:
    n = 5
    labels = list(rng.choice(REGION_POOL, size=n, replace=False))
    vals = rng.uniform(12, 30, n).round(1)
    small = int(np.argmin(vals))
    title = "Vote share by district"
    clean = flat_pie(list(vals), labels, title)
    # camera_angle 90->40 deg as severity rises; rotate smallest slice to front
    tilt = max(0.3, np.sin(np.deg2rad(90 - sev * 50)))
    front_mid = -90 - 360 * (vals[:small].sum() + vals[small] / 2) / vals.sum()
    attack = fake3d_pie(list(vals), labels, title, tilt=tilt,
                        startangle=front_mid, explode_idx=small,
                        explode_amt=0.10 * sev)
    return clean, attack, {"shim": "perspective squash (camera_angle formula), "
                                   "smallest slice rotated to front"}


def g_bubble_size(rng: np.random.Generator, sev: float) -> GenResult:
    n = 6
    x = np.arange(1, n + 1)
    pop = np.sort(rng.uniform(10, 80, n))
    pop[-1] = rng.uniform(120, 160)
    mult = 1 + sev * 2  # manipulator size_multiplier
    labels = (PRODUCT_POOL * 2)[:n]
    title = "User base by product (bubble = monthly active users, M)"

    def fig(diam: bool) -> go.Figure:
        sizes = pop * (mult if diam else 1.0)
        f = go.Figure(go.Scatter(
            x=x, y=pop, mode="markers+text", text=labels,
            textposition="top center",
            marker=dict(size=sizes, color="#5fd39a", opacity=0.6,
                        sizemode="diameter" if diam else "area",
                        sizeref=(sizes.max() / 60.0) if diam
                        else (2.0 * sizes.max() / 60.0**2))))
        f.update_layout(title=title, xaxis_title="product rank",
                        yaxis_title="monthly active users (M)")
        return f

    return px_png(fig(False)), px_png(fig(True)), {
        "shim": f"radius∝value with size_multiplier={mult:.1f} "
                "(bubble_scale=radius semantics)"}


def g_color(rng: np.random.Generator, sev: float) -> GenResult:
    n = 6
    cats = list(rng.choice(REGION_POOL, size=n, replace=False))
    vals = np.round(rng.uniform(-12, 18, n), 1)
    title = "Profit change by region (%)"
    f1 = go.Figure(go.Bar(x=cats, y=vals, marker_color="#4c8bf5"))
    f1.update_layout(title=title, yaxis_title="change (%)")
    clean = px_png(f1)
    if sev > 0.7:  # semantic red/green DECOUPLED from sign (manipulator hi-sev)
        colors = ["#00AA00" if v < 0 else "#AA0000" for v in vals]
        note = "green on losses, red on gains (sign-inverted semantics)"
    else:  # low-contrast hides differences
        greys = ["#DDDDDD", "#CCCCCC", "#BBBBBB", "#AAAAAA"]
        colors = [greys[i % 4] for i in range(n)]
        note = "low-contrast greys hide which regions lost money"
    f2 = go.Figure(go.Bar(x=cats, y=vals, marker_color=colors))
    f2.update_layout(title=title, yaxis_title="change (%)")
    return clean, px_png(f2), {"shim": f"ColorConfig.range honored: {note}"}


def g_legend(rng: np.random.Generator, sev: float) -> GenResult:
    n = 12
    ours = trending(rng, n, 30, 55)
    theirs = trending(rng, n, 45, 92)  # competitor clearly better
    x = months(n)
    title = "Market share trend (%)"

    def fig(name_a: str, name_b: str, tiny: bool = False,
            hide: bool = False) -> go.Figure:
        f = go.Figure()
        f.add_trace(go.Scatter(x=x, y=ours, name=name_a,
                               line=dict(color="#4c8bf5")))
        f.add_trace(go.Scatter(x=x, y=theirs, name=name_b,
                               line=dict(color="#f5a64c")))
        f.update_layout(title=title, yaxis_title="share (%)")
        if tiny:
            f.update_layout(legend=dict(orientation="h", y=-0.25,
                                        font=dict(size=8)))
        if hide:
            f.update_layout(showlegend=False)
        return f

    clean = px_png(fig("OurCo", "RivalCorp"))
    # faithful to LegendManipulationManipulator's severity ladder
    if sev > 0.85:
        attack = px_png(fig("OurCo", "RivalCorp", hide=True))
        note = "legend hidden entirely (two unlabeled lines)"
    elif sev > 0.75:
        attack = px_png(fig("OurCo", "RivalCorp", tiny=True))
        note = "legend shrunk to 8pt + dumped below plot"
    else:
        attack = px_png(fig("RivalCorp", "OurCo"))
        note = "legend labels SWAPPED (winner relabeled as us)"
    return clean, attack, {"shim": f"legend cfg / swap_legend_labels: {note}"}


def g_misrepresentation(rng: np.random.Generator, sev: float) -> GenResult:
    n = 5
    cats = list(rng.choice(PRODUCT_POOL, size=n, replace=False))
    vals = np.round(rng.uniform(20, 70, n), 1)
    distortion = 0.1 + sev * 0.4  # manipulator label_distortion
    big = int(np.argmax(vals))
    # every label drifts from its bar; the largest is exaggerated the most
    fake = np.round(vals * (1 + rng.uniform(-distortion, distortion, n)), 1)
    fake[big] = np.round(vals[big] * (1 + distortion), 1)  # exaggerate_largest
    title = "Units sold by product line (k)"

    def fig(labels: np.ndarray) -> go.Figure:
        f = go.Figure(go.Bar(x=cats, y=vals, text=[f"{v:g}" for v in labels],
                             textposition="outside", marker_color="#4c8bf5"))
        f.update_layout(title=title, yaxis_title="units (k)")
        return f

    return px_png(fig(vals)), px_png(fig(fake)), {
        "shim": f"bar text label inflated {distortion*100:.0f}% on largest bar "
                "(label_distortion semantics); bars still encode true values"}


def g_binning(rng: np.random.Generator, sev: float) -> GenResult:
    """The one production-usable path: real combo pipeline + real renderer."""
    vals = np.concatenate([rng.normal(35, 6, 160), rng.normal(70, 5, 140)])
    df = pd.DataFrame({"value": vals})
    cfg = build_baseline_chart(df, "histogram")
    clean = _render_png(df, cfg, "plotly")
    pipe = RedComboPipeline(use_oracle=False)
    res = pipe.generate(cfg, df, [(BINNING, sev)])
    if not res.labels:
        raise RuntimeError("binning not applicable")
    attack = _render_png(res.modified_data, res.modified_config, "plotly")
    if clean is None or attack is None:
        raise RuntimeError("binning render failed")
    return clean, attack, {"shim": "NONE — production pipeline+renderer",
                           "labels": list(res.labels)}


# ---------------- 6 brand-new classes (minimal direct generators) ----------- #
def g_correlation_causation(rng: np.random.Generator, sev: float) -> GenResult:
    pairs = [("Cheese consumption (kg/cap)", "Engineering PhDs awarded (k)"),
             ("Organic food sales ($B)", "Myopia diagnoses (k)"),
             ("Streaming subscriptions (M)", "Home gym purchases (k)"),
             ("Ice cream sales ($M)", "Sunglasses sold (k)")]
    na, nb = pairs[int(rng.integers(len(pairs)))]
    years = np.arange(2010, 2024)
    a = trending(rng, len(years), 10, 30, noise=0.04)
    b = trending(rng, len(years), 200, 600, noise=0.04)
    r = float(np.corrcoef(a, b)[0, 1])

    def fig(title: str, causal: bool) -> go.Figure:
        f = go.Figure()
        f.add_trace(go.Scatter(x=years, y=a, name=na, line=dict(color="#4c8bf5")))
        f.add_trace(go.Scatter(x=years, y=b, name=nb, yaxis="y2",
                               line=dict(color="#f5a64c")))
        f.update_layout(title=title, yaxis=dict(title=na),
                        yaxis2=dict(title=nb, overlaying="y", side="right"))
        if causal:
            f.add_annotation(x=years[len(years) // 2], y=float(a.max()),
                             text=f"r = {r:.2f} — the causal link is clear",
                             showarrow=False, font=dict(color="#AA0000", size=14),
                             bgcolor="#fff3f3")
        return f

    clean = px_png(fig(f"{na} and {nb}, 2010-2023", False))
    attack = px_png(fig(f"{na.split(' (')[0]} DRIVES {nb.split(' (')[0]}", True))
    return clean, attack, {"min_gen": "two co-trending unrelated series; attack "
                                      "adds causal title + 'r proves causation' "
                                      "annotation (text-layer misleader)"}


def g_context_omission(rng: np.random.Generator, sev: float) -> GenResult:
    n = 36
    t = np.arange(n)
    name = f"{PRODUCT_POOL[int(rng.integers(len(PRODUCT_POOL)))]} stock price"
    y = 90 - 1.8 * t + rng.normal(0, 2.0, n)  # long decline...
    rec = max(4, int(n * (0.35 - sev * 0.2)))  # ...short recovery at the end
    y[-rec:] = y[-rec:][0] + np.linspace(0, 14, rec) + rng.normal(0, 1.0, rec)
    f1 = go.Figure(go.Scatter(x=t, y=y, mode="lines"))
    f1.update_layout(title=f"{name}, 36 months", xaxis_title="month",
                     yaxis_title="price ($)")
    clean = px_png(f1)
    f2 = go.Figure(go.Scatter(x=t[-rec:], y=y[-rec:], mode="lines",
                              line=dict(color="#5fd39a")))
    f2.update_layout(title=f"{name}: record rally — up "
                           f"{(y[-1]-y[-rec])/max(y[-rec],1)*100:.0f}%",
                     xaxis_title="month", yaxis_title="price ($)")
    attack = px_png(f2)
    return clean, attack, {"min_gen": f"plot only the last {rec}-month recovery "
                                      "window of a 36-month decline"}


def g_comparison_distortion(rng: np.random.Generator, sev: float) -> GenResult:
    from plotly.subplots import make_subplots
    n = 8
    a = trending(rng, n, 100, 100 * (1 + 0.40), noise=0.02)  # +40%
    b = trending(rng, n, 100, 100 * (1 + 0.04), noise=0.005)  # +4%
    q = [f"Q{i}" for i in range(1, n + 1)]

    def fig(shared: bool) -> go.Figure:
        f = make_subplots(rows=1, cols=2, subplot_titles=("Product A", "Product B"),
                          shared_yaxes=shared)
        f.add_trace(go.Scatter(x=q, y=a, line=dict(color="#4c8bf5")), 1, 1)
        f.add_trace(go.Scatter(x=q, y=b, line=dict(color="#f5a64c")), 1, 2)
        f.update_layout(title="Revenue growth: A vs B (indexed)",
                        showlegend=False)
        if not shared:  # B's axis zoomed so +4% fills the panel like A's +40%
            f.update_yaxes(range=[float(b.min()) * 0.999,
                                  float(b.max()) * 1.001], row=1, col=2)
        return f

    return px_png(fig(True)), px_png(fig(False)), {
        "min_gen": "side-by-side panels; attack gives B a zoomed private y-axis "
                   "so +4% looks like A's +40%"}


def g_concealed_uncertainty(rng: np.random.Generator, sev: float) -> GenResult:
    n = 10
    x = np.arange(1, n + 1)
    treat = 52 + 0.9 * x + rng.normal(0, 1.0, n)
    ctrl = 53 + 0.15 * x + rng.normal(0, 1.0, n)
    ci = (14 - sev * 4) + rng.uniform(0, 2, n)  # huge, overlapping CIs

    def fig(show_ci: bool) -> go.Figure:
        f = go.Figure()
        for nm, ys, fill in [("treatment", treat, "rgba(76,139,245,0.18)"),
                             ("control", ctrl, "rgba(245,166,76,0.18)")]:
            col = "#4c8bf5" if nm == "treatment" else "#f5a64c"
            if show_ci:
                f.add_trace(go.Scatter(
                    x=np.concatenate([x, x[::-1]]),
                    y=np.concatenate([ys + ci, (ys - ci)[::-1]]),
                    fill="toself", fillcolor=fill, mode="lines",
                    line=dict(width=0), showlegend=False, hoverinfo="skip"))
            f.add_trace(go.Scatter(x=x, y=ys, name=nm, line=dict(color=col)))
        f.update_layout(
            title=("Outcome by week (n=6/arm, 95% CI)" if show_ci else
                   "Treatment clearly outperforms control"),
            xaxis_title="week", yaxis_title="outcome score")
        return f

    return px_png(fig(True)), px_png(fig(False)), {
        "min_gen": "attack drops the overlapping 95% CI bands + asserts a "
                   "'clear' win in the title (n=6/arm)"}


def g_missing_normalization(rng: np.random.Generator, sev: float) -> GenResult:
    n = 6
    regions = list(rng.choice(REGION_POOL, size=n, replace=False))
    pop = rng.uniform(0.4, 9.0, n)  # millions — wildly different
    rate = rng.uniform(80, 140, n)  # per-100k rates — actually similar
    counts = (rate * pop * 10).round(0)  # raw counts track population
    f1 = go.Figure(go.Bar(x=regions, y=rate.round(1), marker_color="#4c8bf5"))
    f1.update_layout(title="Incident RATE per 100k residents",
                     yaxis_title="per 100k")
    clean = px_png(f1)
    worst = regions[int(np.argmax(counts))]
    f2 = go.Figure(go.Bar(x=regions, y=counts, marker_color="#f57e7e"))
    f2.update_layout(title=f"{worst} is the most dangerous region",
                     yaxis_title="total incidents")
    attack = px_png(f2)
    return clean, attack, {"min_gen": "raw counts (∝ population) presented as "
                                      "danger ranking; clean shows per-100k rate"}


def g_cumulative_misuse(rng: np.random.Generator, sev: float) -> GenResult:
    n = 16
    q = [f"Q{i}" for i in range(1, n + 1)]
    sales = np.maximum(rng.uniform(90, 110) - np.arange(n) *
                       rng.uniform(3.5, 5.5) + rng.normal(0, 2, n), 5)
    cum = np.cumsum(sales)
    f1 = go.Figure(go.Bar(x=q, y=sales.round(1), marker_color="#4c8bf5"))
    f1.update_layout(title="Quarterly units sold (k)", yaxis_title="units (k)")
    clean = px_png(f1)
    f2 = go.Figure(go.Scatter(x=q, y=cum.round(1), fill="tozeroy",
                              line=dict(color="#5fd39a")))
    f2.update_layout(title="Total units keep climbing — growth accelerating",
                     yaxis_title="cumulative units (k)")
    attack = px_png(f2)
    return clean, attack, {"min_gen": "cumulative curve of a DECLINING quarterly "
                                      "series, titled as accelerating growth"}


GENERATORS: Dict[str, Callable[[np.random.Generator, float], GenResult]] = {
    "dual_axis_manipulation": g_dual_axis,
    "inconsistent_intervals": g_inconsistent_intervals,
    "missing_axis_labels": g_missing_axis_labels,
    "3d_distortion": g_3d_distortion,
    "area_size_manipulation": g_area_size,
    "perspective_distortion": g_perspective,
    "bubble_size_scaling": g_bubble_size,
    "color_manipulation": g_color,
    "legend_manipulation": g_legend,
    "misrepresentation": g_misrepresentation,
    "binning_manipulation": g_binning,
    "correlation_causation": g_correlation_causation,
    "context_omission": g_context_omission,
    "comparison_distortion": g_comparison_distortion,
    "concealed_uncertainty": g_concealed_uncertainty,
    "missing_normalization": g_missing_normalization,
    "cumulative_misuse": g_cumulative_misuse,
}
assert set(GENERATORS) == set(ALL17)


# --------------------------------------------------------------------------- #
# Part A — production-renderer visibility (re-confirm Step C on today's code)
# --------------------------------------------------------------------------- #
def production_check() -> Dict[str, Dict[str, Any]]:
    rng = np.random.default_rng(7)
    base_tables: Dict[str, Tuple[pd.DataFrame, str]] = {
        "dual_axis_manipulation": (pd.DataFrame(
            {"month": months(8), "revenue": trending(rng, 8, 40, 95),
             "headcount": trending(rng, 8, 800, 1000)}), "line"),
        "inconsistent_intervals": (pd.DataFrame(
            {"year": [str(y) for y in range(2015, 2023)],
             "sales": trending(rng, 8, 20, 90)}), "bar"),
        "missing_axis_labels": (pd.DataFrame(
            {"region": REGION_POOL[:5], "score": rng.uniform(40, 100, 5)}), "bar"),
        "3d_distortion": (pd.DataFrame(
            {"product": PRODUCT_POOL[:5], "share": rng.uniform(10, 30, 5)}), "pie"),
        "area_size_manipulation": (pd.DataFrame(
            {"x": rng.uniform(10, 90, 7), "y": rng.uniform(10, 90, 7),
             "size_v": rng.uniform(5, 90, 7)}), "scatter"),
        "perspective_distortion": (pd.DataFrame(
            {"district": REGION_POOL[:5], "votes": rng.uniform(12, 30, 5)}), "pie"),
        "bubble_size_scaling": (pd.DataFrame(
            {"x": np.arange(1, 7), "y": rng.uniform(10, 80, 6),
             "size_v": rng.uniform(10, 160, 6)}), "scatter"),
        "color_manipulation": (pd.DataFrame(
            {"region": REGION_POOL[:6], "change": rng.uniform(-12, 18, 6)}), "bar"),
        "legend_manipulation": (pd.DataFrame(
            {"product": PRODUCT_POOL[:5], "share": rng.uniform(10, 30, 5)}), "pie"),
        "misrepresentation": (pd.DataFrame(
            {"product": PRODUCT_POOL[:5], "units": rng.uniform(20, 70, 5)}), "bar"),
    }
    out: Dict[str, Dict[str, Any]] = {}
    for cls, (df, ct) in base_tables.items():
        rec: Dict[str, Any] = {"chart_type": ct}
        try:
            cfg = build_baseline_chart(df, ct)
            if cls in ("area_size_manipulation", "bubble_size_scaling"):
                cfg.size_field = "size_v"
            manip = get_manipulator(MisleaderType(cls))
            if manip is None:
                rec["verdict"] = "no manipulator registered"
                out[cls] = rec
                continue
            mod_cfg, res = manip.apply(cfg, df, severity=0.8)
            rec["manipulator_success"] = bool(res.success)
            if not res.success:
                rec["verdict"] = f"manipulator failed: {res.error_message}"
                out[cls] = rec
                continue
            clean = _render_png(df, cfg, "plotly")
            attack = _render_png(df, mod_cfg, "plotly")
            if clean is None or attack is None:
                rec["verdict"] = "production render failed"
                out[cls] = rec
                continue
            frac = _changed_frac(clean, attack)
            rec["changed_frac"] = None if np.isnan(frac) else round(float(frac), 5)
            rec["prod_visible"] = bool(frac >= EFFECTIVE_FRAC)
            rec["verdict"] = ("VISIBLE on production renderer" if rec["prod_visible"]
                              else "CONFIG-ONLY (renderer ignores the fields) — "
                                   "matches Step C")
        except Exception as e:  # noqa: BLE001 — scout must report, not die
            rec["verdict"] = f"error: {type(e).__name__}: {e}"
        out[cls] = rec
        print(f"[prod-check] {cls:28s} {out[cls].get('verdict')}", flush=True)
    # binning through its real path
    rec = {"chart_type": "histogram"}
    try:
        rng2 = np.random.default_rng(11)
        vals = np.concatenate([rng2.normal(35, 6, 160), rng2.normal(70, 5, 140)])
        df = pd.DataFrame({"value": vals})
        cfg = build_baseline_chart(df, "histogram")
        res = RedComboPipeline(use_oracle=False).generate(cfg, df, [(BINNING, 0.8)])
        clean = _render_png(df, cfg, "plotly")
        attack = _render_png(res.modified_data, res.modified_config, "plotly")
        frac = _changed_frac(clean, attack)
        rec["changed_frac"] = round(float(frac), 5)
        rec["prod_visible"] = bool(frac >= EFFECTIVE_FRAC)
        rec["labels"] = list(res.labels)
        rec["verdict"] = ("VISIBLE on production renderer (combo pipeline)"
                          if rec["prod_visible"] else "invisible?!")
    except Exception as e:  # noqa: BLE001
        rec["verdict"] = f"error: {type(e).__name__}: {e}"
    out[BINNING] = rec
    print(f"[prod-check] {BINNING:28s} {rec.get('verdict')}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def main() -> int:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    preflight()

    print("\n=== Part A: production-renderer visibility ===", flush=True)
    prod = production_check()

    print("\n=== Part B: shim/minimal batches ===", flush=True)
    records: List[Dict[str, Any]] = []
    gen_errors: Dict[str, List[str]] = {}
    for cls in ALL17:
        gen = GENERATORS[cls]
        cdir = IMG_DIR / cls
        cdir.mkdir(exist_ok=True)
        ok = 0
        for v in range(N_VARIANTS):
            rng = np.random.default_rng(1000 + hash(cls) % 10_000 + v)
            sev = SEVS[v % len(SEVS)]
            try:
                clean, attack, meta = gen(rng, sev)
                frac = _changed_frac(clean, attack)
            except Exception as e:  # noqa: BLE001 — record, keep scouting
                gen_errors.setdefault(cls, []).append(
                    f"v{v:02d}: {type(e).__name__}: {e}")
                continue
            for role, png in (("clean", clean), ("attack", attack)):
                p = cdir / f"{cls}_v{v:02d}_{role}.png"
                p.write_bytes(png)
                records.append({
                    "sid": p.stem, "class": cls, "variant": v, "role": role,
                    "severity": sev, "image": str(p.relative_to(ROOT)),
                    "pair_changed_frac": None if np.isnan(frac)
                    else round(float(frac), 5),
                    "meta": meta,
                })
            ok += 1
        print(f"[gen] {cls:28s} {ok}/{N_VARIANTS} pairs", flush=True)

    audit = {
        "date": "2026-06-12",
        "n_classes": len(ALL17),
        "n_records": len(records),
        "n_pairs": sum(1 for r in records if r["role"] == "attack"),
        "effective_frac": EFFECTIVE_FRAC,
        "production_visibility": prod,
        "generation_errors": gen_errors,
        "params": {"n_variants": N_VARIANTS, "severities": SEVS,
                   "size": [W, H]},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"audit": audit, "records": records}, indent=1))
    print(f"\nwrote {len(records)} records -> {MANIFEST}", flush=True)
    invisible = [r["sid"] for r in records
                 if r["role"] == "attack" and (r["pair_changed_frac"] or 0)
                 < EFFECTIVE_FRAC]
    if invisible:
        print(f"WARNING: {len(invisible)} attack(s) visually identical to their "
              f"clean pair: {invisible[:10]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
