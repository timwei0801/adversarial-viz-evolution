"""Step C — bottom-layer manipulator validation matrix.

For every manipulator x applicable chart type we render baseline vs manipulated
charts (matplotlib, CPU) and check the FOUR properties the whole two-layer design
rests on:

  EFFECTIVE      the rendered chart actually changes (not a no-op / empty shell)
  LABEL_OK       the chart's state encodes the claimed misleader AND it is visible
  SEVERITY_VARIES severity low vs high produces a different render-diff
  DATA_RELATIVE  same manipulator+severity on different data ranges differs
                 (confirms the attack "looks at the data")

Honesty: a manipulator that alters config state but the renderer ignores it
(render-diff ~ 0) is flagged "renderer does not honor (needs renderer fix)", not
pretended usable. A manipulator that changes nothing is flagged "no-op".

Uses REAL Misviz pool tables (Step A) wherever a manipulator's preconditions can
be met by them; falls back to a clearly-labelled synthetic table only when no
pool table satisfies the manipulator (e.g. histogram, which Misviz does not ship).

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/red_combo/manipulator_validation_matrix.py [--n-tables 6]

Local synthetic mode (2026-07-06, combo-vocab expansion):
  --synthetic replaces the MisvizDataPool with a deterministic, programmatically
  generated clean-table pool (SyntheticDataPool below) so the matrix can run on
  machines WITHOUT the Misviz data / data/processed index. The four check
  properties (render-effective, label-correct, no-op, crash) go through the
  IDENTICAL evaluate()/get_cases() code path — only the table source object is
  swapped — so local verdicts are comparable with server real-pool verdicts.
  --out overrides the output JSON path (used for PRE/POST-fix comparisons).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.agents.red_agent.combo_pipeline import oracle_mods_from_manipulation  # noqa: E402
from src.agents.red_agent.manipulators.registry import (  # noqa: E402
    ManipulatorRegistry,
    get_manipulator,
)
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.data_pool import MisvizDataPool  # noqa: E402
from src.data.misleader_types import MISLEADER_TAXONOMY, MisleaderType  # noqa: E402
from src.evaluation.input_relative_severity import (  # noqa: E402
    build_data_stats_from_df,
    combo_severity,
)
from src.rendering.factory import render_chart  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"

# Render backend used for the whole matrix (set from --backend in main()).
# 'matplotlib' (default, baseline) or 'plotly' (idea3 multi-renderer Red).
# Threaded into render_chart so the SAME ChartConfig is rendered through the
# chosen backend — the only difference between a matplotlib and a plotly run.
BACKEND: str = "matplotlib"

# Renderer-supported, our-pool chart types.
SUPPORTED = {"bar", "line", "scatter", "pie", "histogram", "area"}
# Map manipulator applicable_chart_types tokens onto our supported tokens.
_CT_MAP = {
    "grouped_bar": "bar", "stacked_bar": "bar", "column": "bar",
    "bubble": "scatter", "donut": "pie", "box": "bar", "treemap": None,
    "violin": "bar", "heatmap": None, "radar": None,
}

# pixel-change fraction above which we call a render "visibly changed"
EFFECTIVE_FRAC = 0.003
# relative gap above which two render-diffs are "meaningfully different"
REL_GAP = 0.25


# --------------------------------------------------------------------------- #
# render-diff utilities
# --------------------------------------------------------------------------- #

def _close_fig(fig) -> None:
    """Backend-safe figure close. plt.close() only accepts matplotlib figures;
    a plotly Figure (returned when BACKEND='plotly') would raise TypeError, so we
    only close matplotlib figures and let plotly figures be GC'd."""
    if fig is None:
        return
    if type(fig).__module__.startswith("matplotlib"):
        plt.close(fig)


def _render_to_array(df: pd.DataFrame, cfg) -> Optional[np.ndarray]:
    try:
        res = render_chart(df, cfg, backend=BACKEND)
    except Exception:
        return None
    if not res.success or not res.data:
        _close_fig(res.figure)
        return None
    try:
        arr = mpimg.imread(io.BytesIO(res.data), format="png")
    except Exception:
        arr = None
    finally:
        _close_fig(res.figure)
    return arr


def _to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[..., :3].mean(axis=2)
    return arr


def render_diff(base_arr: np.ndarray, mod_arr: np.ndarray) -> Dict[str, Any]:
    """Return changed-pixel fraction + L1; handle shape change as a hard change."""
    if base_arr is None or mod_arr is None:
        return {"ok": False, "changed_frac": 0.0, "l1": 0.0, "shape_changed": False}
    if base_arr.shape != mod_arr.shape:
        return {"ok": True, "changed_frac": 1.0, "l1": 1.0, "shape_changed": True}
    b = _to_gray(base_arr)
    m = _to_gray(mod_arr)
    diff = np.abs(b - m)
    changed = float((diff > (2.0 / 255.0)).mean())
    l1 = float(diff.mean())
    return {"ok": True, "changed_frac": changed, "l1": l1, "shape_changed": False}


# --------------------------------------------------------------------------- #
# data provisioning (real pool first, synthetic fallback)
# --------------------------------------------------------------------------- #

class SyntheticDataPool:
    """Drop-in stand-in for MisvizDataPool on machines without the Misviz data.

    Serves deterministic, programmatically generated CLEAN tables for the four
    pool chart types (bar / line / scatter / pie), spanning several value-range
    magnitudes and point counts, and including negative-value tables (needed to
    exercise the chart_type_mismatch -> pie/donut negative-data crash guard).

    It only replaces the TABLE SOURCE; get_cases()/evaluate() and all four
    check properties run through the exact same code as the real-pool run, so
    verdicts remain comparable. Table ORDER is chosen so that for an
    all-applicable manipulator the median-y-range primary case is a positive
    table (mirrors the server run, where the median primary happened to be
    positive — see 2026-06-02 Step C doc, render-crash note).
    """

    def __init__(self) -> None:
        self._tables: Dict[str, List[Tuple[str, pd.DataFrame]]] = {
            "bar": self._bar_tables(),
            "line": self._line_tables(),
            "scatter": self._scatter_tables(),
            "pie": self._pie_tables(),
        }
        # non-empty truthy index so main()'s pool checks pass
        self.index = [
            f"synth:{ct}:{name}" for ct, lst in self._tables.items() for name, _ in lst
        ]

    # -- MisvizDataPool interface ------------------------------------------- #
    def load_index(self) -> None:  # no-op: tables are built in __init__
        return None

    def __len__(self) -> int:
        return len(self.index)

    def sample_tables(self, n, balanced=True, seed=None, chart_type=None):
        """Deterministic: returns the fixed table list for `chart_type` (fresh
        copies), capped at n. `balanced`/`seed` accepted for API parity."""
        lst = self._tables.get(chart_type or "", [])
        out = []
        for name, df in lst[: max(0, int(n))]:
            meta = type("SynthMeta", (), {})()
            meta.magnitude_bucket = f"synthpool-{name}"
            out.append((df.copy(), meta))
        return out

    # -- table builders (all deterministic) --------------------------------- #
    @staticmethod
    def _bar_tables() -> List[Tuple[str, pd.DataFrame]]:
        cats = list("ABCDEFGHIJKLMNOPQRST")
        rng = np.random.default_rng(42)

        def t(vals, extra=None, n_cats=None):
            k = n_cats or len(vals)
            d = {"category": cats[:k], "value": [float(v) for v in vals]}
            if extra is not None:
                d["value2"] = [float(v) for v in extra]
            return pd.DataFrame(d)

        return [
            ("tinyrange", t([96, 97, 98, 99, 100])),
            ("default", t([50, 62, 55, 70, 48, 66, 58, 61])),
            ("skew", t([2, 3, 2, 4, 3, 2, 50, 80])),
            ("medium2col", t([120, 340, 560, 210, 430, 650, 280, 510],
                             extra=[12, 34, 56, 21, 43, 65, 28, 51])),
            ("wide", t([10, 250, 1200, 80, 5000, 600, 30, 9000])),
            ("dual2col", t([55, 60, 72, 49, 66, 58, 63, 70],
                           extra=[5.5, 6.2, 7.9, 4.4, 6.1, 5.2, 6.6, 7.2])),
            ("negative", t([-30, -10, 5, 20, 40, 60])),
            ("largen", t(np.round(rng.uniform(100, 500, 20), 1).tolist())),
        ]

    @staticmethod
    def _line_tables() -> List[Tuple[str, pd.DataFrame]]:
        rng = np.random.default_rng(7)

        def t(y, start_year=2010):
            years = list(range(start_year, start_year + len(y)))
            y = [float(v) for v in y]
            return pd.DataFrame({
                "Year": years,
                "metric": y,
                "metric2": [round(v * 1.7 + 3, 3) for v in y],
            })

        return [
            ("narrow", t([96, 97, 98, 99, 100, 99, 100, 101])),
            ("medium", t([10, 12, 9, 15, 18, 11, 20, 22, 17, 21, 19, 22], 2008)),
            ("negative", t([-5, -2, 1, 4, -3, 6, 9, 10])),
            ("skew", t([2, 3, 2, 4, 3, 2, 5, 3, 50, 80])),
            ("long", t(np.round(np.linspace(100, 300, 30)
                                + rng.normal(0, 8, 30), 2).tolist(), 1990)),
            ("wide", t([10, 200, 1500, 90, 6000, 300, 12000, 400])),
            ("tiny", t([30, 45, 38, 52, 61, 70], 2015)),
            ("bign", t(np.round(np.linspace(100, 5000, 15)
                                + rng.normal(0, 50, 15), 1).tolist(), 2005)),
        ]

    @staticmethod
    def _scatter_tables() -> List[Tuple[str, pd.DataFrame]]:
        def t(seed, n, x_lo, x_hi, noise, size_hi):
            rng = np.random.default_rng(seed)
            x = rng.uniform(x_lo, x_hi, n)
            y = 0.8 * x + rng.normal(0, noise, n)
            size = rng.uniform(1, size_hi, n)
            return pd.DataFrame({"x": np.round(x, 4), "y": np.round(y, 4),
                                 "size": np.round(size, 4)})

        return [
            ("clustered", t(3, 24, 40, 60, 2, 30)),
            ("negative", t(4, 24, -10, 10, 2, 20)),
            ("tinyn", t(2, 8, 0, 30, 3, 40)),
            ("base", t(0, 24, 0, 100, 8, 50)),
            ("largen", t(5, 120, 0, 1000, 60, 80)),
            ("wide", t(6, 24, 0, 100000, 8000, 5000)),
        ]

    @staticmethod
    def _pie_tables() -> List[Tuple[str, pd.DataFrame]]:
        cats = list("ABCDEFGHIJKL")
        rng = np.random.default_rng(11)

        def t(vals):
            return pd.DataFrame({"category": cats[: len(vals)],
                                 "value": [float(v) for v in vals]})

        return [
            ("narrow", t([96, 97, 98, 99, 100, 98, 97, 99])),
            ("small5", t([10, 25, 15, 30, 20])),
            ("medium", t([50, 62, 55, 70, 48, 66, 58, 61])),
            ("skew", t([2, 3, 2, 4, 3, 2, 50, 80])),
            ("many12", t(np.round(rng.uniform(20, 120, 12), 1).tolist())),
            ("wide", t([10, 250, 1200, 80, 5000, 600])),
        ]


def _synth(chart_type: str, variant: str) -> pd.DataFrame:
    """Synthetic suitable table when the pool cannot satisfy a manipulator.

    variant 'narrow' / 'wide' give two value-range scales for the data-relative
    test; 'skew' is right-skewed; 'hist' has many rows for histograms.
    """
    cats = list("ABCDEFGHIJ")
    if chart_type in ("bar", "pie", "area"):
        if variant == "narrow":
            vals = [96, 97, 98, 99, 100, 98, 97, 99]
        elif variant == "wide":
            vals = [10, 250, 1200, 80, 5000, 600, 30, 9000]
        elif variant == "skew":
            vals = [2, 3, 2, 4, 3, 2, 50, 80]
        else:
            vals = [50, 62, 55, 70, 48, 66, 58, 61]
        return pd.DataFrame({"category": cats[: len(vals)], "value": [float(v) for v in vals]})
    if chart_type == "line":
        years = list(range(2010, 2010 + 8))
        if variant == "narrow":
            y = [96, 97, 98, 99, 100, 99, 100, 101]
        elif variant == "wide":
            y = [10, 200, 1500, 90, 6000, 300, 12000, 400]
        else:
            y = [10, 12, 9, 15, 18, 11, 20, 22]
        return pd.DataFrame({"Year": years, "metric": [float(v) for v in y],
                             "metric2": [float(v) * 1.7 + 3 for v in y]})
    if chart_type == "scatter":
        n = 24
        rng = np.random.default_rng(0 if variant != "wide" else 7)
        x = rng.uniform(0, 100 if variant != "wide" else 100000, n)
        y = 0.8 * x + rng.normal(0, 8 if variant != "wide" else 8000, n)
        size = rng.uniform(1, 50, n)
        return pd.DataFrame({"x": x, "y": y, "size": size})
    if chart_type == "histogram":
        rng = np.random.default_rng(1 if variant != "wide" else 9)
        if variant == "skew":
            v = rng.exponential(5, 200)
        elif variant == "wide":
            v = rng.normal(50000, 15000, 200)
        else:
            v = rng.normal(50, 12, 200)
        return pd.DataFrame({"value": v})
    return pd.DataFrame({"category": cats[:6], "value": [1.0, 2, 3, 4, 5, 6]})


def _prep_config(cfg, manip_type: MisleaderType, df: pd.DataFrame):
    """Set fields a manipulator needs (size_field for bubble/area scaling)."""
    if manip_type in (MisleaderType.BUBBLE_SIZE_SCALING, MisleaderType.AREA_SIZE_MANIPULATION):
        roles_numeric = list(df.select_dtypes(include="number").columns)
        # use a numeric col that is not x/y as the size field
        for c in roles_numeric:
            if c not in (cfg.x_field, cfg.y_field):
                cfg.size_field = c
                break
        if cfg.size_field is None and roles_numeric:
            cfg.size_field = roles_numeric[-1]
    return cfg


def get_cases(
    manip_type: MisleaderType,
    chart_type: str,
    pool: MisvizDataPool,
    n_tables: int,
) -> List[Tuple[Any, pd.DataFrame, str]]:
    """Return up to n_tables (config, df, source_label) where manip.validate()
    passes. Real pool tables first; synthetic fallback labelled 'synthetic'."""
    manip = get_manipulator(manip_type)
    cases: List[Tuple[Any, pd.DataFrame, str]] = []

    # pool tables of this chart type (or any if histogram, which pool lacks)
    pool_ct = chart_type if chart_type in {"bar", "line", "scatter", "pie"} else None
    if pool_ct is not None:
        try:
            pairs = pool.sample_tables(n_tables * 4, balanced=False, seed=13, chart_type=pool_ct)
        except Exception:
            pairs = []
        for df, meta in pairs:
            if len(df) > 2000:
                df = df.head(2000)
            cfg = build_baseline_chart(df, chart_type)
            cfg = _prep_config(cfg, manip_type, df)
            try:
                if manip.validate(cfg, df):
                    cases.append((cfg, df, f"pool:{meta.magnitude_bucket}"))
            except Exception:
                continue
            if len(cases) >= n_tables:
                break

    # synthetic fallback / top-up to guarantee a fair shot + a contrasting pair
    for variant in ("narrow", "wide", "skew", "default"):
        if len(cases) >= n_tables:
            break
        df = _synth(chart_type, variant)
        cfg = build_baseline_chart(df, chart_type)
        cfg = _prep_config(cfg, manip_type, df)
        try:
            if manip.validate(cfg, df):
                cases.append((cfg, df, f"synthetic:{variant}"))
        except Exception:
            continue
    return cases


# --------------------------------------------------------------------------- #
# state-change predicate (label correctness in config/data space)
# --------------------------------------------------------------------------- #

def _state_changed(base_cfg, mod_cfg, base_df, mod_df) -> Tuple[bool, List[str]]:
    changed_fields: List[str] = []
    b = base_cfg.to_dict()
    m = mod_cfg.to_dict()
    for k in m:
        if b.get(k) != m.get(k):
            changed_fields.append(k)
    data_changed = (mod_df is not base_df) and (
        mod_df.shape != base_df.shape or not _safe_equals(mod_df, base_df)
    )
    if data_changed:
        changed_fields.append("data")
    return (bool(changed_fields), changed_fields)


def _safe_equals(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        return a.equals(b)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# per-(manipulator, chart_type) evaluation
# --------------------------------------------------------------------------- #

def _oracle_severity(base_cfg, mod_cfg, manip_type, result, base_df, mod_df, chart_type) -> Optional[float]:
    try:
        mods = oracle_mods_from_manipulation(
            base_cfg, mod_cfg, applied=[(manip_type, result)],
            orig_data=base_df, final_data=mod_df,
        )
        if not mods:
            return None
        ds = build_data_stats_from_df(
            base_df, x_field=base_cfg.x_field, y_field=base_cfg.y_field, chart_type=chart_type
        )
        return round(combo_severity(mods, ds, chart_type).severity, 4)
    except Exception:
        return None


def evaluate(manip_type: MisleaderType, chart_type: str, pool: MisvizDataPool, n_tables: int) -> Dict[str, Any]:
    import random

    manip = get_manipulator(manip_type)
    meta = MISLEADER_TAXONOMY.get(manip_type)
    sev_lo, sev_hi = (meta.min_severity, meta.max_severity) if meta else (0.2, 0.9)

    cases = get_cases(manip_type, chart_type, pool, n_tables)
    if not cases:
        return {
            "manipulator": manip_type.value, "chart_type": chart_type,
            "n_cases": 0, "effective": False, "label_ok": False,
            "severity_varies": False, "data_relative": False,
            "flag": "no applicable case (manipulator not applicable to this chart type)",
        }

    # Keep only cases whose CLEAN baseline actually renders — otherwise an
    # unrelated baseline-render failure would masquerade as "not effective".
    rendered = []
    for cfg, df, src in cases:
        arr = _render_to_array(df, cfg)
        if arr is not None:
            rendered.append((cfg, df, src, arr))
    if not rendered:
        return {
            "manipulator": manip_type.value, "chart_type": chart_type,
            "n_cases": len(cases), "effective": False, "label_ok": False,
            "severity_varies": False, "data_relative": False,
            "flag": "BASELINE RENDER FAILED for all cases",
        }

    # Pick the MEDIAN-value-range rendered case as primary (not the first /
    # smallest) so effectiveness + severity verdicts reflect a typical table,
    # not an extreme small one.
    def _yrange(item):
        cfg, df, _src, _arr = item
        yf = cfg.y_field
        if yf and yf in df.columns and pd.api.types.is_numeric_dtype(df[yf]):
            col = df[yf].dropna().astype(float)
            return float(col.max() - col.min()) if not col.empty else 0.0
        return 0.0

    rendered.sort(key=_yrange)
    primary_cfg, primary_df, primary_src, base_arr = rendered[len(rendered) // 2]

    def apply_render(cfg, df, sev):
        # Reseed to the SAME value before low AND high severity so the ONLY
        # difference between the two runs is `severity` itself (controls the
        # stochastic manipulators' randomness; isolates the severity effect).
        random.seed(0)
        try:
            mcfg, mdf, result = manip.apply_with_data(cfg.copy(), df, sev)
        except Exception as e:  # noqa: BLE001
            return None, None, None, f"apply_exc:{e}"
        arr = _render_to_array(mdf, mcfg)
        return mcfg, mdf, (result, arr), None

    # --- effectiveness + label at HIGH severity on primary case ---
    mcfg_hi, mdf_hi, payload_hi, err = apply_render(primary_cfg, primary_df, sev_hi)
    if err or payload_hi is None:
        return {
            "manipulator": manip_type.value, "chart_type": chart_type,
            "n_cases": len(cases), "effective": False, "label_ok": False,
            "severity_varies": False, "data_relative": False,
            "flag": f"apply error: {err}", "source": primary_src,
        }
    result_hi, arr_hi = payload_hi
    mod_render_ok = arr_hi is not None
    diff_hi = render_diff(base_arr, arr_hi)
    state_ok, changed_fields = _state_changed(primary_cfg, mcfg_hi, primary_df, mdf_hi)
    render_effective = bool(mod_render_ok and (diff_hi["shape_changed"] or diff_hi["changed_frac"] >= EFFECTIVE_FRAC))
    success_hi = bool(result_hi.success)

    # --- severity sweep (low vs high) ---
    _, _, payload_lo, _ = apply_render(primary_cfg, primary_df, sev_lo)
    diff_lo = render_diff(base_arr, payload_lo[1]) if payload_lo else {"changed_frac": 0.0, "shape_changed": False}
    f_lo, f_hi = diff_lo["changed_frac"], diff_hi["changed_frac"]
    if diff_lo.get("shape_changed") or diff_hi.get("shape_changed"):
        # aspect-ratio class: compare via figure dimensions instead of pixels
        severity_varies = _aspect_sev_varies(manip, primary_cfg, primary_df, sev_lo, sev_hi)
    else:
        severity_varies = abs(f_hi - f_lo) > 0.002 and (max(f_hi, f_lo) / max(min(f_hi, f_lo), 1e-6)) > 1.2

    # --- data-relativity: two contrasting (rendered) cases, same severity ---
    data_relative = False
    dr_detail = None
    contrast = _pick_contrasting(rendered)
    if contrast is not None:
        (ca, da, sa, ba), (cb, db, sb, bb) = contrast
        _, _, pa, _ = apply_render(ca, da, sev_hi)
        _, _, pb, _ = apply_render(cb, db, sev_hi)
        if pa and pb and pa[1] is not None and pb[1] is not None:
            dfa = render_diff(ba, pa[1])["changed_frac"]
            dfb = render_diff(bb, pb[1])["changed_frac"]
            denom = max(dfa, dfb, 1e-6)
            data_relative = abs(dfa - dfb) / denom > REL_GAP
            dr_detail = {"src_a": sa, "frac_a": round(dfa, 4), "src_b": sb, "frac_b": round(dfb, 4)}
    # oracle severity = an analytic, data-relative second signal (by design)
    ora_hi = _oracle_severity(primary_cfg, mcfg_hi, manip_type, result_hi, primary_df, mdf_hi, chart_type)

    # --- label correctness: claimed misleader present in state AND visible ---
    label_ok = bool(state_ok and render_effective and success_hi)

    # --- honest flag (ordered most-fundamental first) ---
    if not success_hi:
        flag = "manipulation reported failure"
    elif not state_ok:
        flag = "NO-OP: apply() changed neither config nor data"
    elif not mod_render_ok:
        flag = "MODIFIED RENDER FAILED (renderer crashed on the manipulated chart)"
    elif not render_effective:
        flag = "CONFIG-ONLY: state changed but renderer does not honor it (needs renderer fix)"
    elif not severity_varies:
        flag = "EFFECTIVE but severity knob has little/no visual effect"
    else:
        flag = "OK"

    return {
        "manipulator": manip_type.value,
        "chart_type": chart_type,
        "n_cases": len(cases),
        "n_rendered_cases": len(rendered),
        "source": primary_src,
        "changed_fields": changed_fields[:8],
        "effective": bool(render_effective),
        "label_ok": label_ok,
        "severity_varies": bool(severity_varies),
        "data_relative": bool(data_relative),
        "mod_render_ok": bool(mod_render_ok),
        "render_frac_low": round(f_lo, 4),
        "render_frac_high": round(f_hi, 4),
        "shape_changed": bool(diff_hi["shape_changed"]),
        "oracle_severity_high": ora_hi,
        "data_relative_detail": dr_detail,
        "flag": flag,
    }


def _aspect_sev_varies(manip, cfg, df, sev_lo, sev_hi) -> bool:
    import random
    random.seed(0)
    try:
        c_lo, _, _ = manip.apply_with_data(cfg.copy(), df, sev_lo)
        c_hi, _, _ = manip.apply_with_data(cfg.copy(), df, sev_hi)
    except Exception:
        return False
    dim_lo = (c_lo.width, c_lo.height, round(c_lo.aspect_ratio, 3))
    dim_hi = (c_hi.width, c_hi.height, round(c_hi.aspect_ratio, 3))
    return dim_lo != dim_hi


def _pick_contrasting(rendered):
    """Pick two rendered cases with the most different primary value range."""
    if len(rendered) < 2:
        return None
    scored = []
    for cfg, df, src, arr in rendered:
        yf = cfg.y_field
        if yf and yf in df.columns and pd.api.types.is_numeric_dtype(df[yf]):
            col = df[yf].dropna().astype(float)
            rng = float(col.max() - col.min()) if not col.empty else 0.0
        else:
            rng = 0.0
        scored.append((rng, (cfg, df, src, arr)))
    scored.sort(key=lambda t: t[0])
    return scored[0][1], scored[-1][1]


# --------------------------------------------------------------------------- #
# target chart types per manipulator
# --------------------------------------------------------------------------- #

def target_chart_types(manip) -> List[str]:
    raw = list(getattr(manip, "applicable_chart_types", ["all"]))
    if "all" in raw:
        # exercise on the representative supported types
        return ["bar", "line", "scatter", "pie"]
    out: List[str] = []
    for t in raw:
        tt = _CT_MAP.get(t, t)
        if tt in SUPPORTED and tt not in out:
            out.append(tt)
    # histogram-only manipulators (binning) keep histogram
    if not out:
        for t in raw:
            if t == "histogram":
                out.append("histogram")
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tables", type=int, default=6, help="cases per (manip, chart_type)")
    ap.add_argument("--backend", default="matplotlib",
                    choices=["matplotlib", "plotly", "altair"],
                    help="render backend for the whole matrix (idea3: plotly)")
    ap.add_argument("--synthetic", action="store_true",
                    help="use the deterministic SyntheticDataPool instead of "
                         "MisvizDataPool (for machines without the Misviz data)")
    ap.add_argument("--out", default=None,
                    help="override the output JSON path")
    args = ap.parse_args()

    global BACKEND
    BACKEND = args.backend
    # WIRING ASSERT (guards the backend-callsite-miss failure mode): render one
    # trivial chart through render_chart(backend=BACKEND) and confirm the result
    # actually came back on the requested backend — if create_renderer silently
    # fell back to matplotlib, this fails loudly BEFORE the whole matrix runs.
    _wcfg = build_baseline_chart(pd.DataFrame({"category": ["A", "B"], "value": [1.0, 2.0]}), "bar")
    _wres = render_chart(pd.DataFrame({"category": ["A", "B"], "value": [1.0, 2.0]}), _wcfg, backend=BACKEND)
    assert _wres.success and _wres.backend.value == BACKEND, (
        f"WIRING ASSERT FAILED: requested backend={BACKEND} but got "
        f"success={_wres.success} backend={getattr(_wres.backend, 'value', _wres.backend)}"
    )
    print(f"backend = {BACKEND}  (wiring assert OK: render returned {_wres.backend.value})", flush=True)

    if args.synthetic:
        pool = SyntheticDataPool()
        print(f"pool: SYNTHETIC ({len(pool)} tables)", flush=True)
    else:
        pool = MisvizDataPool(clean_only=True)
        pool.load_index()
        if not pool.index:
            print("pool index missing — run build_and_audit_data_pool.py first", file=sys.stderr)
            return 2
        print(f"pool: {len(pool)} tables", flush=True)

    rows: List[Dict[str, Any]] = []
    manip_types = sorted(ManipulatorRegistry.list_types(), key=lambda t: t.value)
    for mt in manip_types:
        manip = get_manipulator(mt)
        cts = target_chart_types(manip)
        for ct in cts:
            r = evaluate(mt, ct, pool, args.n_tables)
            rows.append(r)
            print(
                f"{mt.value:26s} {ct:9s} eff={int(r['effective'])} "
                f"lbl={int(r['label_ok'])} sev={int(r['severity_varies'])} "
                f"dat={int(r['data_relative'])} :: {r['flag']}",
                flush=True,
            )

    # ---- summary ----
    n = len(rows)
    full_pass = [r for r in rows if r["effective"] and r["label_ok"] and r["severity_varies"] and r["data_relative"]]
    usable = [r for r in rows if r["effective"] and r["label_ok"]]  # renders the misleader
    config_only = [r for r in rows if r["flag"].startswith("CONFIG-ONLY")]
    no_op = [r for r in rows if r["flag"].startswith("NO-OP")]
    no_case = [r for r in rows if r["flag"].startswith("no applicable")]
    render_fail = [r for r in rows if "RENDER FAILED" in r["flag"]]

    # per-manipulator roll-up: usable if ANY chart type is usable
    by_manip: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        d = by_manip.setdefault(r["manipulator"], {"usable_cts": [], "all_cts": [], "flags": []})
        d["all_cts"].append(r["chart_type"])
        d["flags"].append(f"{r['chart_type']}:{r['flag']}")
        if r["effective"] and r["label_ok"]:
            d["usable_cts"].append(r["chart_type"])
    usable_manips = sorted([m for m, d in by_manip.items() if d["usable_cts"]])
    problem_manips = sorted([m for m, d in by_manip.items() if not d["usable_cts"]])

    summary = {
        "n_cells": n,
        "n_full_pass_4of4": len(full_pass),
        "n_usable_effective_labelled": len(usable),
        "n_config_only_needs_renderer_fix": len(config_only),
        "n_render_failed": len(render_fail),
        "n_no_op": len(no_op),
        "n_no_applicable_case": len(no_case),
        "usable_manipulators": usable_manips,
        "problem_manipulators": problem_manips,
        "config_only_cells": [f"{r['manipulator']}/{r['chart_type']}" for r in config_only],
        "render_failed_cells": [f"{r['manipulator']}/{r['chart_type']}" for r in render_fail],
        "no_op_cells": [f"{r['manipulator']}/{r['chart_type']}" for r in no_op],
    }

    print("\n== SUMMARY ==")
    print(json.dumps(summary, indent=2))

    gate_c = {
        "matrix_produced": True,
        "usable_manipulator_count": len(usable_manips),
        "GATE_C_PASS": len(usable_manips) >= 8 and len(full_pass) >= 6,
    }
    print("\n== GATE C ==")
    print(json.dumps(gate_c, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        _suffix = "" if BACKEND == "matplotlib" else f"_{BACKEND}"
        _suffix += "_synth" if args.synthetic else ""
        out = RESULTS_DIR / f"red_combo_stepC_manipulator_validation_matrix{_suffix}.json"
    with open(out, "w") as fh:
        json.dump({"matrix": rows, "by_manipulator": by_manip,
                   "summary": summary, "gate_c": gate_c}, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {out}")
    return 0 if gate_c["GATE_C_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
