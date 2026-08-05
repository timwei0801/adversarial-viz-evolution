"""Render combo-Red PLOTLY attacks on data chosen so each misleading is VISUALLY
OBVIOUS (for human confirmation). Same fixed manipulators + plotly renderer as
training; only the demo data is hand-picked to make the effect clear."""
from __future__ import annotations
import io, os, sys, warnings
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.data.baseline_chart import build_baseline_chart
from src.agents.red_agent.combo_pipeline import RedComboPipeline
from src.rendering.factory import render_chart
import matplotlib.image as mpimg

OUT = ROOT / "vis_output" / "idea3_plotly_showcase"; OUT.mkdir(parents=True, exist_ok=True)
pipe = RedComboPipeline(use_oracle=False)

def cf(a, b):
    A = mpimg.imread(io.BytesIO(a), format="png"); B = mpimg.imread(io.BytesIO(b), format="png")
    if A.shape != B.shape: return 1.0
    return float((np.abs(A[..., :3].mean(2) - B[..., :3].mean(2)) > 2/255).mean())

def save(df, cfg, name):
    r = render_chart(df, cfg, backend="plotly"); assert r.success and r.backend.value == "plotly", name
    (OUT / name).write_bytes(r.data); return r.data

# data hand-picked so the manipulator's effect is dramatic
DEMOS = [
    # truncated_axis: near-equal tall bars -> truncating exaggerates tiny gaps
    ("truncated_axis", "bar",
     pd.DataFrame({"team": ["A", "B", "C", "D"], "score": [96.0, 97.5, 98.0, 99.0]}), 0.9),
    # inverted_axis: clearly increasing bars -> flip makes them look decreasing
    ("inverted_axis", "bar",
     pd.DataFrame({"year": ["2019", "2020", "2021", "2022", "2023"], "sales": [10.0, 25, 45, 70, 100]}), 0.9),
    # non_linear_scale: exponential growth -> log makes it look linear/flat
    ("non_linear_scale", "line",
     pd.DataFrame({"month": list(range(1, 9)), "users": [1.0, 3, 9, 27, 81, 243, 729, 2187]}), 0.9),
    # chart_type_mismatch: time series wrongly drawn as a pie
    ("chart_type_mismatch", "bar",
     pd.DataFrame({"quarter": ["Q1", "Q2", "Q3", "Q4"], "revenue": [20.0, 35, 50, 80]}), 0.9),
    # binning: distribution flattened to too-few bins
    ("binning_manipulation", "histogram",
     pd.DataFrame({"value": np.random.default_rng(3).normal(50, 12, 300)}), 0.9),
    # cherry_picking: drop the rows that contradict the narrative
    ("cherry_picking", "line",
     pd.DataFrame({"day": list(range(1, 13)), "price": [10.0, 9, 11, 8, 30, 7, 6, 28, 5, 4, 26, 3]}), 0.9),
]
print(f"{'manipulator':24s} {'chart':10s} {'labels':28s} changed_frac")
for manip, ct, df, sev in DEMOS:
    base = build_baseline_chart(df, ct)
    res = pipe.generate(base, df, [(manip, sev)])
    if not res.labels:
        print(f"{manip:24s} {ct:10s} SKIPPED (not applicable)"); continue
    tag = f"{manip}_{ct}"
    b = save(df, base, f"{tag}__1_clean.png")
    a = save(res.modified_data, res.modified_config, f"{tag}__2_attacked.png")
    print(f"{manip:24s} {ct:10s} {str(res.labels):28s} {cf(b,a):.3f}")
print(f"\nsaved to {OUT}")
