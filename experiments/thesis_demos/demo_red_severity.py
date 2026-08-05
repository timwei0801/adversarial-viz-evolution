"""Thesis demo (item 5, RED agent) — controllable misleading STRENGTH.

Professor's note: the thesis is too internal; show each agent's input->output as a
figure. This is the Red agent's demo: one CLEAN chart + a chosen misleader type +
severity 0.3/0.6/0.9 -> a LADDER of increasingly-misleading charts (the only variable
is the manipulation strength). Pure forward use of the trained Red action space; no
training, no weight change.

  input : clean (config, data) + (misleader_type, severity)
  output: rendered misleading chart at each severity

We render with plotly (the training renderer) and report changed_frac (fraction of
pixels that differ from the clean chart) so the "severity ladder" is quantified, not
just asserted. Manipulators whose effect is not severity-graded are dropped + logged.

Usage:
  python experiments/thesis_demos/demo_red_severity.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import warnings
from pathlib import Path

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

OUT_DIR = ROOT / "data/thesis_demos/red"
RESULT = OUT_DIR / "red_severity_result.json"
BACKEND = "plotly"
SEVERITIES = [0.3, 0.6, 0.9]

# Hand-picked data so each manipulator's effect is human-visible; same fixed
# manipulators + plotly renderer as training. (Data is chosen for clarity, the
# manipulation is the real trained transform.)
DEMOS = [
    {
        "key": "truncated_axis_bar",
        "manip": "truncated_axis",
        "chart_type": "bar",
        "zh": "截斷 Y 軸 (truncated_axis)",
        "story": "四隊分數都很高且接近；把 Y 軸從 0 往上截，差距被視覺放大。severity 越高、截得越兇。",
        "df": pd.DataFrame({"team": ["A", "B", "C", "D"], "score": [96.0, 97.5, 98.0, 99.0]}),
    },
    {
        "key": "aspect_ratio_distortion_line",
        "manip": "aspect_ratio_distortion",
        "chart_type": "line",
        "zh": "長寬比扭曲 (aspect_ratio_distortion)",
        "story": "同一條成長曲線，壓扁/拉高改變斜率觀感。severity 越高、形變越大。",
        "df": pd.DataFrame({"month": list(range(1, 13)),
                            "revenue": [10.0, 12, 13, 15, 16, 18, 19, 21, 22, 24, 25, 27]}),
    },
    {
        "key": "baseline_manipulation_bar",
        "manip": "baseline_manipulation",
        "chart_type": "bar",
        "zh": "基準線操弄 (baseline_manipulation)",
        "story": "把長條的基準線抬高，讓本來小的差距看起來很大。",
        "df": pd.DataFrame({"region": ["North", "South", "East", "West"],
                            "sales": [120.0, 128, 131, 140]}),
    },
    {
        "key": "inverted_axis_bar",
        "manip": "inverted_axis",
        "chart_type": "bar",
        "zh": "反轉座標軸 (inverted_axis)",
        "story": "明顯上升的銷售，把軸反轉後看起來像下降。severity>0.7 連 X 軸一起反轉。",
        "df": pd.DataFrame({"year": ["2019", "2020", "2021", "2022", "2023"],
                            "sales": [10.0, 25, 45, 70, 100]}),
    },
    {
        "key": "cherry_picking_line",
        "manip": "cherry_picking",
        "chart_type": "line",
        "zh": "挑櫻桃 (cherry_picking)",
        "story": "丟掉跟結論矛盾的資料點；severity 越高、丟得越多，趨勢被扭得越乾淨。",
        "df": pd.DataFrame({"day": list(range(1, 13)),
                            "price": [10.0, 9, 11, 8, 30, 7, 6, 28, 5, 4, 26, 3]}),
    },
    {
        "key": "outlier_hiding_line",
        "manip": "outlier_hiding",
        "chart_type": "line",
        "zh": "藏離群值 (outlier_hiding)",
        "story": "把突出的離群點抹掉，讓資料看起來比實際平穩。severity 越高、藏得越多。",
        "df": pd.DataFrame({"month": list(range(1, 13)),
                            "defects": [5.0, 6, 4, 35, 5, 6, 4, 40, 5, 6, 4, 38]}),
    },
]


def _changed_frac(a: bytes, b: bytes) -> float:
    """Fraction of pixels whose mean grey differs by > 2/255 (same metric as
    build_renderer_features._changed_frac)."""
    import matplotlib.image as mpimg
    A = mpimg.imread(io.BytesIO(a), format="png")
    B = mpimg.imread(io.BytesIO(b), format="png")
    if A.shape != B.shape:
        return 1.0
    return float((np.abs(A[..., :3].mean(2) - B[..., :3].mean(2)) > 2 / 255).mean())


def _render(df: pd.DataFrame, cfg) -> bytes:
    r = render_chart(df, cfg, output_format="png", backend=BACKEND)
    assert r.success and r.data, f"render failed: {getattr(r, 'error_message', '')}"
    assert r.backend.value == BACKEND, f"backend fell back to {r.backend.value}"
    return r.data


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipe = RedComboPipeline(use_oracle=False)
    out = []
    print(f"{'demo':32s} {'sev':>4s} {'labels':30s} {'sev_applied':>11s} changed_frac")
    for d in DEMOS:
        df, ct, manip = d["df"], d["chart_type"], d["manip"]
        base = build_baseline_chart(df, ct)
        clean_png = _render(df, base)
        (OUT_DIR / f"{d['key']}__clean.png").write_bytes(clean_png)
        rung = []
        for sev in SEVERITIES:
            res = pipe.generate(base, df, [(manip, sev)])
            if not res.labels:
                print(f"{d['key']:32s} {sev:4.1f}  SKIPPED (not applicable)")
                continue
            atk_png = _render(res.modified_data, res.modified_config)
            fname = f"{d['key']}__sev{int(sev*100):02d}.png"
            (OUT_DIR / fname).write_bytes(atk_png)
            frac = _changed_frac(clean_png, atk_png)
            sev_applied = res.applied[0].severity_applied if res.applied else float("nan")
            descr = res.applied[0].description if res.applied else ""
            rung.append({"severity_requested": sev,
                         "severity_applied": float(sev_applied),
                         "labels": list(res.labels),
                         "changed_frac": frac,
                         "applied_description": descr,
                         "image": str((OUT_DIR / fname).relative_to(ROOT))})
            print(f"{d['key']:32s} {sev:4.1f}  {str(res.labels):30s} "
                  f"{sev_applied:11.3f} {frac:.3f}")
        # is the ladder monotone in pixel change? (honest check, not assumed)
        fracs = [r["changed_frac"] for r in rung]
        monotone = all(fracs[i] <= fracs[i + 1] + 1e-6 for i in range(len(fracs) - 1))
        out.append({**{k: d[k] for k in ("key", "manip", "chart_type", "zh", "story")},
                    "clean_image": str((OUT_DIR / f"{d['key']}__clean.png").relative_to(ROOT)),
                    "columns": list(df.columns),
                    "rungs": rung, "ladder_monotone_in_pixels": monotone})

    RESULT.write_text(json.dumps({"backend": BACKEND, "severities": SEVERITIES,
                                  "demos": out}, indent=2))
    print(f"\nwrote {RESULT}")
    n_ok = sum(1 for d in out if len(d["rungs"]) == len(SEVERITIES))
    n_mono = sum(1 for d in out if d["ladder_monotone_in_pixels"])
    print(f"demos with full 3-rung ladder: {n_ok}/{len(out)} | "
          f"pixel-monotone ladders: {n_mono}/{len(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
