"""Render a handful of combo-Red PLOTLY attack charts (baseline vs attacked) for
visual confirmation. Saves PNG pairs to vis_output/idea3_plotly_samples/."""
from __future__ import annotations
import io, os, sys, warnings
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data.baseline_chart import build_baseline_chart
from src.data.data_pool import MisvizDataPool
from src.agents.red_agent.combo_pipeline import RedComboPipeline
from src.rendering.factory import render_chart
import matplotlib.image as mpimg

OUT = ROOT / "vis_output" / "idea3_plotly_samples"; OUT.mkdir(parents=True, exist_ok=True)
pool = MisvizDataPool(clean_only=True); pool.load_index()

def first_table(ct):
    for df, meta in pool.sample_tables(60, balanced=False, seed=7, chart_type=ct):
        if len(df) >= 4 and len(df) <= 30:
            return df.reset_index(drop=True), meta
    df, meta = pool.sample_tables(1, seed=7, chart_type=ct)[0]
    return df.reset_index(drop=True), meta

def synth_hist():
    rng = np.random.default_rng(3)
    return pd.DataFrame({"value": rng.normal(50, 12, 200)})

def changed_frac(a, b):
    A = mpimg.imread(io.BytesIO(a), format="png"); B = mpimg.imread(io.BytesIO(b), format="png")
    if A.shape != B.shape: return 1.0
    return float((np.abs(A[..., :3].mean(2) - B[..., :3].mean(2)) > 2/255).mean())

def save(df, cfg, name):
    r = render_chart(df, cfg, backend="plotly")
    assert r.success and r.backend.value == "plotly", name
    (OUT / name).write_bytes(r.data)
    return r.data

# (chart_type, manipulator, severity)
CASES = [
    ("bar",     "truncated_axis",          0.9),
    ("line",    "inverted_axis",           0.9),
    ("line",    "non_linear_scale",        0.9),
    ("line",    "aspect_ratio_distortion", 0.9),
    ("bar",     "chart_type_mismatch",     0.9),
    ("scatter", "cherry_picking",          0.85),
    ("bar",     "framing_bias",            0.9),
    ("line",    "misleading_annotation",   0.9),
    ("histogram","binning_manipulation",   0.9),
]
pipe = RedComboPipeline(use_oracle=False)
print(f"{'manipulator':24s} {'chart':9s} {'labels':28s} changed_frac")
for ct, manip, sev in CASES:
    df = synth_hist() if ct == "histogram" else first_table(ct)[0]
    base = build_baseline_chart(df, ct)
    res = pipe.generate(base, df, [(manip, sev)])
    if not res.labels:
        print(f"{manip:24s} {ct:9s} (skipped/not-applicable)"); continue
    tag = f"{manip}_{ct}"
    b = save(df, base, f"{tag}__1_clean.png")
    a = save(res.modified_data, res.modified_config, f"{tag}__2_attacked.png")
    print(f"{manip:24s} {ct:9s} {str(res.labels):28s} {changed_frac(b,a):.3f}")
print(f"\nsaved to {OUT}")
