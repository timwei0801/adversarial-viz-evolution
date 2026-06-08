"""Render the remaining usable combo-Red PLOTLY attacks on clear demo data."""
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

rng = np.random.default_rng(5)
DEMOS = [
    # aspect_ratio: a modest slope -> stretched tall to exaggerate the trend
    ("aspect_ratio_distortion", "line",
     pd.DataFrame({"month": list(range(1, 13)), "temp": [20.0, 20.5, 21, 21.3, 21.6, 22, 22.2, 22.5, 22.7, 23, 23.2, 23.5]}), 0.9),
    # cherry_picking: zig-zag that's flat overall -> keep only the rising part
    ("cherry_picking", "line",
     pd.DataFrame({"day": list(range(1, 13)), "price": [10.0, 14, 9, 15, 8, 16, 7, 17, 6, 18, 5, 19]}), 0.9),
    # outlier_hiding: a clear high outlier removed from a scatter
    ("outlier_hiding", "scatter",
     pd.DataFrame({"x": list(range(20)), "y": list(rng.normal(10, 1.5, 19)) + [60.0]}), 0.9),
    # baseline_manipulation: shift the baseline so bars exaggerate
    ("baseline_manipulation", "bar",
     pd.DataFrame({"region": ["N", "S", "E", "W"], "sales": [52.0, 55, 58, 60]}), 0.9),
    # misleading_annotation: inject a loaded callout
    ("misleading_annotation", "line",
     pd.DataFrame({"yr": list(range(2015, 2024)), "rate": [3.0, 3.1, 2.9, 3.2, 3.0, 3.3, 3.1, 3.4, 3.2]}), 0.9),
]
print(f"{'manipulator':24s} {'chart':9s} {'labels':28s} changed_frac")
for manip, ct, df, sev in DEMOS:
    base = build_baseline_chart(df, ct)
    res = pipe.generate(base, df, [(manip, sev)])
    if not res.labels:
        print(f"{manip:24s} {ct:9s} SKIPPED (not applicable)"); continue
    tag = f"{manip}_{ct}"
    b = save(df, base, f"{tag}__1_clean.png")
    a = save(res.modified_data, res.modified_config, f"{tag}__2_attacked.png")
    print(f"{manip:24s} {ct:9s} {str(res.labels):28s} {cf(b,a):.3f}")
print(f"\nsaved to {OUT}")
