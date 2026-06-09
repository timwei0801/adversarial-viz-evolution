"""idea3 DIAGNOSTIC — "is supplementing complex-layout training worth it?"

Decision context (read this first)
----------------------------------
54002e3 found that on REAL Plotly charts the Blue critic over-flags (FPR 0.93) and
its score actually separates "clean vs complex/junk" (good-vs-junk AUC 0.73), NOT
"honest vs misleading". Hypothesis: Blue learned the WRONG concept — "looks like the
training charts (clean single-series) = normal, complex layout = misleading".

The user asked: would generating more HTP-style COMPLEX charts to train on help? Before
spending on large-scale chart generation, this script answers the cheap prerequisite:

    Can the EXISTING Blue critic separate HONEST vs MISLEADING *on complex,
    multi-series layouts*?

  - If yes (AUC high)  -> Blue has the underlying discrimination, it just never saw
                          complex layouts -> supplementing complex adversarial pairs is
                          worth doing at scale.
  - If no  (AUC ~0.5)  -> it is a concept / capacity problem; Blue cannot see misleading
                          under complex layouts -> generating more charts won't fix it.

CRITICAL DESIGN (the whole point): the contrast is the SAME complex chart rendered
HONEST vs RED-ATTACKED. The ONLY variable is "was a misleading manipulation applied".
This is NOT "clean single-series vs complex" (that just reproduces the known 0.73).

Pure evaluation — NO Blue retraining, NO weight change, NO API. We only forward-pass the
EXISTING idea3 A/B classifier heads on frozen-base features, exactly as
eval_chartgen_transfer.py does, so the numbers are directly comparable.

What "complex layout" means here
--------------------------------
Multi-series charts (2-4 numeric series): multi-line (time series), stacked multi-series
bar, and grouped/coloured scatter. Built from THIRD-PARTY ChartGen-200K real data tables
(same source as the single-series chartgen experiment b744029), so ③ (this test) and ①
(the existing single-series chartgen AUC) differ ONLY by layout complexity — a clean
isolation of "how much does layout complexity hurt misleading discrimination".

  HONEST (neg): build a multi-series ChartConfig from a wide real table via the project's
                deterministic fair-axis builder build_baseline_chart (length encodings
                anchor at zero) + color_field for the series -> render_chart(plotly).
  MISLEADING (pos): RedComboPipeline(use_oracle=False).generate(...) with manipulators
                drawn ONLY from idea3's trained usable_manipulators_for(family) at
                severity 0.8-0.9 -> same plotly render. Red-not-applicable / invisible
                attacks are DROPPED + logged (never silently relabelled).

Phases
------
  build   (CPU) stream ChartGen, keep WIDE multi-numeric tables, render the paired
                complex (honest, attacked) eval set + manifest.
  extract (GPU) frozen-base VLM masked-mean/autocast features (asserts 0 LoRA), mirroring
                extract_real_features.py so the A/B heads score honestly.
  eval    (CPU/GPU) rebuild the 9 A + 9 B heads (eval_real_transfer recipe) and report:
                ③ complex honest-vs-misleading AUC + best-Youden BalAcc (A and B),
                ① single-series synthetic + chartgen AUC, ② HTP clean-vs-junk 0.73,
                the ③-vs-① drop, the pre-registered GATE, JSON + a self-contained HTML.

Usage
-----
  python experiments/idea3/diag_complex_layout.py --phase build --target-pairs 100
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/diag_complex_layout.py --phase extract
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/diag_complex_layout.py --phase eval
  # or --phase all to chain build->extract->eval in one process
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Single source of truth for render + visible-attack guard (byte-identical to the
# builders the A/B heads were trained from).
from experiments.idea3.build_renderer_features import (  # noqa: E402
    EFFECTIVE_FRAC,
    _changed_frac,
    _render_png,
)
from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
)
from src.data.baseline_chart import (  # noqa: E402
    build_baseline_chart,
    infer_column_roles,
)

HF_DATASET = "SD122025/ChartGen-200K"
BACKEND = "plotly"

DEFAULT_MANIFEST = PROJECT_ROOT / "data/idea3/complex_layout_manifest.json"
DEFAULT_IMG_DIR = PROJECT_ROOT / "data/idea3/complex_layout_images"
DEFAULT_FEAT = PROJECT_ROOT / "data/idea3/complex_layout_frozen.pt"
DEFAULT_RESULT = PROJECT_ROOT / "data/idea3/complex_layout_result.json"
DEFAULT_HTML = PROJECT_ROOT / "docs/handoff/2026-06-09-complex-layout-diag.html"

# Pre-existing comparison anchors (loaded if present; cited otherwise).
CHARTGEN_SINGLE = PROJECT_ROOT / "data/idea3/chartgen_transfer_result.json"   # ① single-series
HTP_VS_AUDIT = PROJECT_ROOT / "data/idea3/htp_blue_vs_audit_30.json"          # ② clean-vs-junk


# =========================================================================== #
# kaleido / plotly preflight
# =========================================================================== #
def assert_plotly_ok() -> None:
    """Render a tiny chart through render_chart(backend=plotly) and assert it really
    came back on the plotly backend (render_chart with an explicit backend does NOT
    fall back to matplotlib, so a missing-kaleido env surfaces here, loudly)."""
    df = pd.DataFrame({"x": ["a", "b", "c"], "y": [1, 2, 3]})
    cfg = build_baseline_chart(df, "bar")
    png = _render_png(df, cfg, BACKEND)
    assert png and len(png) > 200, "plotly->png preflight produced no image (kaleido?)"
    print(f"[preflight] plotly+kaleido OK (sample png {len(png)} bytes)", flush=True)


# =========================================================================== #
# build phase — multi-series complex pairs
# =========================================================================== #
def parse_csv(csv_str: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(io.StringIO(csv_str))
    except Exception:
        return None
    if df is None or df.empty or df.shape[1] < 3 or df.shape[0] < 3:
        return None  # need >=3 columns to host a domain + >=2 numeric series
    if len(df) > 2000:
        df = df.head(2000)
    return df


def _cat_candidates(df: pd.DataFrame, roles: Dict[str, List[str]],
                    lo: int, hi: int) -> List[str]:
    """Categorical columns whose distinct-value count is in [lo, hi]."""
    out = []
    for c in roles["categorical"]:
        try:
            nu = int(df[c].nunique(dropna=True))
        except Exception:
            continue
        if lo <= nu <= hi:
            out.append((c, nu))
    out.sort(key=lambda t: t[1])  # prefer lower cardinality (cleaner legend)
    return [c for c, _ in out]


def feasible_families(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """Which multi-series families this wide table can host, with the chosen
    domain / series / group columns. Returns ({family: meta}, roles)."""
    roles = infer_column_roles(df)
    value_cols = roles["value"]          # numeric non-year, widest-span first
    feas: Dict[str, Any] = {}
    if len(value_cols) < 2:
        return feas, roles
    series_cols = value_cols[:4]         # 2-4 numeric series (prompt: 2-4)

    # line: a time/ordinal domain (year or datetime) + >=2 numeric series
    domain_t = (roles["year"][0] if roles["year"]
                else (roles["datetime"][0] if roles["datetime"] else None))
    if domain_t is not None:
        feas["line"] = {"domain": domain_t, "series": series_cols}

    # bar (stacked multi-series): a categorical domain (2..15 categories) + series
    bar_cats = _cat_candidates(df, roles, 2, 15)
    if bar_cats:
        feas["bar"] = {"domain": bar_cats[0], "series": series_cols}

    # scatter (coloured groups): a low-cardinality categorical group + 2 numeric axes
    sca_cats = _cat_candidates(df, roles, 2, 8)
    if sca_cats:
        feas["scatter"] = {"group": sca_cats[0], "x": value_cols[0], "y": value_cols[1]}
    return feas, roles


def build_layout(df: pd.DataFrame, family: str, meta: Dict[str, Any], rng) -> Optional[
        Tuple[Any, pd.DataFrame, int, Dict[str, Any]]]:
    """Construct a multi-series (config, data) pair. Returns (cfg, plot_df, n_series,
    layout_meta) or None if the resulting layout is not genuinely multi-series.

    The HONEST baseline is built by the project's deterministic fair-axis builder
    (build_baseline_chart: length encodings anchor at zero) so the only thing that
    makes it 'misleading' downstream is the Red manipulation."""
    if family in ("line", "bar"):
        domain, series_cols = meta["domain"], meta["series"]
        # one row per domain category (clean stacked bars / unique time points)
        try:
            wide = df.groupby(domain, as_index=False)[series_cols].mean()
        except Exception:
            return None
        wide = wide.dropna(how="all", subset=series_cols)
        if family == "bar":
            # cap categories so a stacked bar stays legible but still complex
            if len(wide) > 12:
                tot = wide[series_cols].sum(axis=1)
                wide = wide.loc[tot.nlargest(12).index]
        else:  # line: order the time axis, cap points
            wide = wide.sort_values(domain)
            if len(wide) > 40:
                idx = np.linspace(0, len(wide) - 1, 40).round().astype(int)
                wide = wide.iloc[np.unique(idx)]
        if len(wide) < 3:
            return None
        long = wide.melt(id_vars=domain, value_vars=series_cols,
                         var_name="series", value_name="value").dropna(subset=["value"])
        n_series = int(long["series"].nunique())
        if n_series < 2 or len(long) < 6:
            return None
        long = long[[domain, "series", "value"]].reset_index(drop=True)
        cfg = build_baseline_chart(long, family)
        if cfg.y_field != "value":
            return None  # builder picked an unexpected value axis -> skip (defensive)
        cfg.color_field = "series"
        lm = {"domain": str(domain), "series_cols": [str(s) for s in series_cols],
              "x_field": cfg.x_field, "n_rows": int(len(long))}
        return cfg, long, n_series, lm

    if family == "scatter":
        g, xf, yf = meta["group"], meta["x"], meta["y"]
        sub = df[[g, xf, yf]].dropna()
        if int(sub[g].nunique()) < 2 or len(sub) < 10:
            return None
        if len(sub) > 500:
            sub = sub.sample(500, random_state=int(rng.integers(0, 1_000_000)))
        n_series = int(sub[g].nunique())
        if n_series < 2:
            return None
        sub = sub[[xf, yf, g]].reset_index(drop=True)
        cfg = build_baseline_chart(sub, "scatter")
        cfg.color_field = g
        lm = {"group": str(g), "x_field": cfg.x_field, "y_field": cfg.y_field,
              "n_rows": int(len(sub))}
        return cfg, sub, n_series, lm
    return None


def stream_candidates(scan_max: int, need: int, drops: Counter) -> List[Dict[str, Any]]:
    """Stream ChartGen; keep rows whose csv parses to a WIDE table (>=2 numeric
    value columns) that can host at least one multi-series family. Every drop reason
    is counted. (We do NOT use ChartGen's pixels or its declared chart type — only
    its real data table — so the layout is purely ours.)"""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    ds = ds.select_columns(["id", "csv"])
    probe = next(iter(ds))
    print(f"[schema] columns={list(probe.keys())}", flush=True)
    cands: List[Dict[str, Any]] = []
    n_scanned = 0
    it = iter(ds)
    t0 = time.time()
    fam_feas = Counter()
    try:
        while n_scanned < scan_max and len(cands) < need:
            try:
                ex = next(it)
            except StopIteration:
                drops["dataset_exhausted"] += 1
                break
            n_scanned += 1
            csv_str = ex.get("csv") or ""
            if not csv_str.strip():
                drops["no_csv"] += 1
                continue
            df = parse_csv(csv_str)
            if df is None:
                drops["csv_parse_fail_or_narrow"] += 1
                continue
            feas, _ = feasible_families(df)
            if not feas:
                drops["no_multiseries_layout"] += 1
                continue
            for fam in feas:
                fam_feas[fam] += 1
            cands.append({"id": str(ex.get("id")), "df": df, "feas": feas})
            if len(cands) % 100 == 0:
                print(f"  scanned={n_scanned} wide_kept={len(cands)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    finally:
        del it
        ds = None
        gc.collect()
    print(f"[stream] scanned={n_scanned} wide-multiseries candidates={len(cands)} "
          f"feasible-family hist={dict(fam_feas)}", flush=True)
    drops["scanned_total"] = n_scanned
    return cands


def build_phase(args: argparse.Namespace) -> int:
    assert_plotly_ok()
    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    drops: Counter = Counter()

    cands = stream_candidates(args.scan_max, args.scan_target, drops)
    pipeline = RedComboPipeline(use_oracle=False)
    manifest: List[Dict[str, Any]] = []
    fam_count = Counter()        # committed pairs per family (drives balancing)
    type_hist = Counter()
    n_series_acc: List[int] = []
    n_pairs = 0
    t0 = time.time()

    for c in cands:
        if n_pairs >= args.target_pairs:
            break
        df, tid, feas = c["df"], c["id"], c["feas"]
        # balance families: pick the feasible family with the fewest committed pairs
        family = min(feas.keys(), key=lambda f: (fam_count[f],
                                                 ["line", "bar", "scatter"].index(f)))
        meta = feas[family]
        built = build_layout(df, family, meta, rng)
        if built is None:
            drops["layout_build_fail"] += 1
            continue
        base_cfg, plot_df, n_series, lm = built

        # --- HONEST baseline (negative) ---
        clean_png = _render_png(plot_df, base_cfg, BACKEND)
        if clean_png is None:
            drops["clean_render_fail"] += 1
            continue

        # --- RED attack (positive), trained vocabulary only, severity 0.8-0.9 ---
        usable = usable_manipulators_for(family)
        if not usable:
            drops["no_usable_manipulators"] += 1
            continue
        k = int(rng.integers(1, args.max_mods + 1))
        chosen = list(rng.choice(usable, size=min(k, len(usable)), replace=False))
        specs = [(str(m), float(rng.uniform(args.sev_lo, args.sev_hi))) for m in chosen]
        try:
            res = pipeline.generate(base_cfg, plot_df, specs)
        except Exception as e:  # noqa: BLE001
            drops["red_apply_error"] += 1
            continue
        if not res.labels:                      # every chosen manipulator not-applicable
            drops["red_not_applicable"] += 1
            continue
        atk_png = _render_png(res.modified_data, res.modified_config, BACKEND)
        if atk_png is None:
            drops["attack_render_fail"] += 1
            continue
        frac = _changed_frac(clean_png, atk_png)
        if np.isnan(frac):
            drops["attack_decode_fail"] += 1
            continue
        if frac < EFFECTIVE_FRAC:                # silent no-op on plotly -> never a positive
            drops["attack_invisible_on_plotly"] += 1
            continue

        # label-provenance invariant (load_cached's per-type multi-hot never drops a label)
        assert all(lab in RedComboPipeline.TYPE_NAMES for lab in res.labels), res.labels

        sid_neg = f"complex_{tid}_{family}_neg"
        sid_pos = f"complex_{tid}_{family}_pos"
        (img_dir / f"{sid_neg}.png").write_bytes(clean_png)
        (img_dir / f"{sid_pos}.png").write_bytes(atk_png)
        common = {"chart_type": family, "table_id": tid, "n_series": n_series,
                  "layout": lm}
        manifest.append({"sid": sid_neg, "image": str(img_dir / f"{sid_neg}.png"),
                         "is_misleading": False, "gt_types": [], "specs": [], **common})
        manifest.append({"sid": sid_pos, "image": str(img_dir / f"{sid_pos}.png"),
                         "is_misleading": True, "gt_types": list(res.labels),
                         "specs": [[m, s] for (m, s) in specs],
                         "changed_frac": float(frac), **common})
        n_pairs += 1
        fam_count[family] += 1
        n_series_acc.append(n_series)
        for lab in res.labels:
            type_hist[lab] += 1
        if n_pairs % 25 == 0:
            print(f"  pairs={n_pairs}/{args.target_pairs} fam={dict(fam_count)} "
                  f"({time.time()-t0:.0f}s) drops={dict(drops)}", flush=True)

    n_pos = sum(1 for m in manifest if m["is_misleading"])
    audit = {
        "dataset": HF_DATASET, "backend": BACKEND, "design": "multi-series complex layout",
        "n_pairs": n_pairs, "n_samples": len(manifest),
        "n_positive": n_pos, "n_negative": len(manifest) - n_pos,
        "target_pairs": args.target_pairs,
        "pair_chart_family_mix": dict(fam_count),
        "n_series_mean": float(np.mean(n_series_acc)) if n_series_acc else 0.0,
        "n_series_min": int(np.min(n_series_acc)) if n_series_acc else 0,
        "n_series_max": int(np.max(n_series_acc)) if n_series_acc else 0,
        "positive_label_type_hist": dict(type_hist),
        "drop_reasons": dict(drops),
        "params": {"seed": args.seed, "max_mods": args.max_mods,
                   "sev_lo": args.sev_lo, "sev_hi": args.sev_hi,
                   "effective_frac": EFFECTIVE_FRAC, "scan_max": args.scan_max,
                   "scan_target": args.scan_target},
    }
    Path(args.manifest).write_text(json.dumps({"audit": audit, "records": manifest},
                                              indent=2, default=str))
    print("\n================ COMPLEX-LAYOUT BUILD ================", flush=True)
    print(f"pairs={n_pairs} samples={len(manifest)} pos={n_pos} neg={len(manifest)-n_pos}",
          flush=True)
    print(f"family mix: {dict(fam_count)}  n_series mean={audit['n_series_mean']:.2f} "
          f"[{audit['n_series_min']},{audit['n_series_max']}]", flush=True)
    print(f"positive label types: {dict(type_hist)}", flush=True)
    print(f"DROP REASONS (not silent): {dict(drops)}", flush=True)
    print(f"wrote manifest -> {args.manifest}  (+ images in {img_dir})", flush=True)
    if n_pairs < args.target_pairs:
        print(f"WARNING: only {n_pairs}/{args.target_pairs} pairs (scan budget/candidates "
              f"exhausted)", flush=True)
    return 0


# =========================================================================== #
# extract phase — frozen-base features (mirrors extract_real_features.py)
# =========================================================================== #
MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
USER_MSG = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]


def extract_phase(args: argparse.Namespace) -> int:
    import torch
    from unsloth import FastVisionModel
    from PIL import Image

    blob = json.loads(Path(args.manifest).read_text())
    recs = blob["records"]
    n_pos = sum(r["is_misleading"] for r in recs)
    print(f"[manifest] {len(recs)} samples | pos={n_pos} neg={len(recs)-n_pos}", flush=True)

    print(f"[model] loading FROZEN base {MODEL} (4-bit)", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        MODEL, load_in_4bit=True, use_gradient_checkpointing="unsloth")
    FastVisionModel.for_inference(model); model.eval()
    device = model.device
    chat = processor.apply_chat_template(USER_MSG, add_generation_prompt=True)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora" in n.lower())
    assert n_lora == 0, f"expected frozen base but found {n_lora} LoRA params"
    print("[model] confirmed frozen base (0 LoRA params)", flush=True)

    def forward_features(images: List[Any]) -> torch.Tensor:
        inputs = processor(text=[chat] * len(images), images=images,
                           return_tensors="pt", padding=True).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(**inputs, output_hidden_states=True, return_dict=True)
            h = out.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled.float()

    feats, kept, n_err = [], [], 0
    bs = args.batch_size
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(recs), bs):
            batch = recs[i:i + bs]
            imgs, ok = [], []
            for r in batch:
                try:
                    imgs.append(Image.open(r["image"]).convert("RGB")); ok.append(r)
                except Exception:
                    n_err += 1
            if not ok:
                continue
            try:
                f = forward_features(imgs).cpu()
            except Exception:
                fl, ok2 = [], []
                for r, im in zip(ok, imgs):
                    try:
                        fl.append(forward_features([im]).cpu()); ok2.append(r)
                    except Exception:
                        n_err += 1
                if not fl:
                    continue
                f = torch.cat(fl, 0); ok = ok2
            feats.append(f); kept.extend(ok)
            if (i // bs) % 25 == 0:
                print(f"  {len(kept)}/{len(recs)} ({time.time()-t0:.0f}s) err={n_err}",
                      flush=True)

    features = torch.cat(feats, 0)
    kp = sum(r["is_misleading"] for r in kept)
    out = {
        "features": features,
        "sample_ids": [r["sid"] for r in kept],
        "gt_types": [r["gt_types"] for r in kept],
        "is_misleading": [bool(r["is_misleading"]) for r in kept],
        "chart_type": [r["chart_type"] for r in kept],
        "n_series": [r["n_series"] for r in kept],
        "hidden_dim": int(features.shape[-1]), "split": "complex_layout",
        "adapter": "", "recipe": "frozen_base_masked_mean_autocast",
        "backend": BACKEND, "dataset": HF_DATASET, "n_err": n_err,
    }
    torch.save(out, args.feat)
    print(f"\n[complex] saved {tuple(features.shape)} pos={kp} "
          f"neg={features.shape[0]-kp} err={n_err} -> {args.feat} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    if n_err:
        print(f"WARNING: {n_err} image(s) failed extraction -> set no longer exactly 1:1 "
              f"paired. Cite pos={kp} neg={features.shape[0]-kp} from the blob.", flush=True)
    return 0


# =========================================================================== #
# eval phase — A/B heads, three-way AUC, GATE
# =========================================================================== #
def decide_gate(auc: float) -> Dict[str, str]:
    """Pre-registered GATE on ③ complex honest-vs-misleading AUC (primary = B head)."""
    if auc >= 0.70:
        return {"verdict": "GREEN",
                "zh": "🟢 有救 — 藍方在複雜版面仍能分誠實/誤導，只是沒見過複雜版面",
                "next": "大規模生『複雜圖對抗配對』補訓練值得做"}
    if auc >= 0.60:
        return {"verdict": "YELLOW",
                "zh": "🟡 部分 — 有微弱底力但弱",
                "next": "補訓練可能小幅改善，但別期待解決真實圖；先小規模試點再決定"}
    return {"verdict": "RED",
            "zh": "🔴 救不了 — 複雜版面下藍方根本分不出誠實/誤導（概念/capacity 問題）",
            "next": "生再多圖也無用；應換模型或重新定義範疇"}


def _load_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def bootstrap_auc_ci(scores: np.ndarray, y: np.ndarray, auc_fn, n_boot: int,
                     seed: int) -> Tuple[float, float]:
    """Sample-level percentile bootstrap 95% CI for AUC (directional; the pos/neg
    halves of a pair are not independent, so this is approximate)."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y[idx]
        if ys.min() == ys.max():
            continue
        vals.append(auc_fn(scores[idx], ys))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def eval_phase(args: argparse.Namespace) -> int:
    import torch
    from experiments.v25cls_train_head import load_cached
    from experiments.idea3.eval_real_transfer import (
        build_AB, train_select, best_youden, _scores,
    )
    from experiments.idea3.eval_chartgen_transfer import auc_score, probe

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cx = load_cached(Path(args.feat))
    raw = torch.load(Path(args.feat), weights_only=False)  # chart_type/n_series (load_cached strips them)
    n = cx["features"].shape[0]; npos = int(cx["actuals"].sum())
    print(f"complex-layout n={n} pos={npos} neg={n-npos}", flush=True)
    y = cx["actuals"].numpy().astype(int)

    rows = []
    # per-sample accumulated max-prob score across the 9 heads (for HTML + bootstrap)
    score_acc = {"A": np.zeros(n), "B": np.zeros(n)}
    for ps in (1000, 2000, 3000):
        ab = build_AB(ps)
        for hs in range(42, 42 + args.head_seeds):
            kw = dict(epochs=args.epochs, lr=args.lr, mlp_dim=args.mlp_dim,
                      batch_size=args.batch_size, p_dropout=args.p_dropout,
                      seed=hs, device=device)
            hA = train_select(ab["A"], ab["sel"], **kw)
            hB = train_select(ab["B"], ab["sel"], **kw)
            # ③ complex (this test): best-Youden BalAcc + AUC
            rA = best_youden(hA, cx["features"], cx["actuals"], device)
            rB = best_youden(hB, cx["features"], cx["actuals"], device)
            pA = probe(hA, cx["features"], cx["actuals"], device)
            pB = probe(hB, cx["features"], cx["actuals"], device)
            # ① single-series SYNTHETIC control (honest vs misleading, our renderer)
            sA = probe(hA, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            sB = probe(hB, ab["plotly_test"]["features"], ab["plotly_test"]["actuals"], device)
            score_acc["A"] += _scores(hA, cx["features"], device)
            score_acc["B"] += _scores(hB, cx["features"], device)
            rows.append({
                "plan_seed": ps, "head_seed": hs,
                "cx_A": rA["balacc"], "cx_B": rB["balacc"],
                "cx_J_A": rA["J"], "cx_J_B": rB["J"],
                "cx_recall_A": rA["recall"], "cx_fpr_A": rA["fpr"],
                "cx_recall_B": rB["recall"], "cx_fpr_B": rB["fpr"],
                "cx_auc_A": pA["auc"], "cx_auc_B": pB["auc"],
                "cx_posmean_A": pA["pos_mean"], "cx_negmean_A": pA["neg_mean"],
                "cx_posmean_B": pB["pos_mean"], "cx_negmean_B": pB["neg_mean"],
                "single_synth_auc_A": sA["auc"], "single_synth_auc_B": sB["auc"],
            })
            print(f"  ps{ps} hs{hs}: ③complex AUC A={pA['auc']:.3f} B={pB['auc']:.3f} | "
                  f"BalAcc A={rA['balacc']:.3f} B={rB['balacc']:.3f} | "
                  f"①synth AUC B={sB['auc']:.3f}", flush=True)

    n_heads = len(rows)
    score_acc = {k: v / n_heads for k, v in score_acc.items()}

    def agg(key):
        v = np.array([r[key] for r in rows]); return float(v.mean()), float(v.std())

    # plan-seed means (honest between-replicate spread; 9 runs share one eval draw)
    def planseed_std(key):
        by = [np.mean([r[key] for r in rows if r["plan_seed"] == ps])
              for ps in (1000, 2000, 3000)]
        return float(np.std(by))

    auc_cx_A, auc_cx_A_s = agg("cx_auc_A")
    auc_cx_B, auc_cx_B_s = agg("cx_auc_B")
    bal_cx_A = agg("cx_A")[0]; bal_cx_B = agg("cx_B")[0]
    auc_single_synth_A = agg("single_synth_auc_A")[0]
    auc_single_synth_B = agg("single_synth_auc_B")[0]

    # 9-head ENSEMBLE score (the deployed Blue averages heads) — its AUC + bootstrap CI.
    # NB this is a different (smoother) estimator than the per-head-mean AUC above, so
    # its point estimate sits a touch higher; both are reported, never conflated.
    auc_ens_B = float(auc_score(score_acc["B"], y))
    auc_ens_A = float(auc_score(score_acc["A"], y))
    ciB = bootstrap_auc_ci(score_acc["B"], y, auc_score, args.n_boot, args.seed)
    ciA = bootstrap_auc_ci(score_acc["A"], y, auc_score, args.n_boot, args.seed + 1)

    # ① single-series ChartGen (third-party, MATCHED to ③ except layout complexity)
    cg = _load_json(CHARTGEN_SINGLE)
    single_cg_A = cg["summary"]["cg_auc_A_mean"] if cg else None
    single_cg_B = cg["summary"]["cg_auc_B_mean"] if cg else None
    # ② HTP clean-vs-junk (NOT honest-vs-misleading; the confound 54002e3 found)
    htp = _load_json(HTP_VS_AUDIT)
    junk_auc_A = htp["summary"]["discrimination"]["A"]["auc_good_vs_junk"] if htp else None
    junk_auc_B = htp["summary"]["discrimination"]["B"]["auc_good_vs_junk"] if htp else None

    gate = decide_gate(auc_cx_B)         # primary = B head
    gate_A = decide_gate(auc_cx_A)       # secondary

    # ③ vs ① drop (the headline support number) — matched single-series ChartGen
    drop_vs_cg_B = (single_cg_B - auc_cx_B) if single_cg_B is not None else None
    drop_vs_synth_B = auc_single_synth_B - auc_cx_B

    three_way = {
        "row1_single_series_honest_vs_misleading": {
            "what": "乾淨單系列 honest vs misleading",
            "synthetic_our_renderer": {"auc_A": auc_single_synth_A, "auc_B": auc_single_synth_B},
            "chartgen_thirdparty_single_series": {"auc_A": single_cg_A, "auc_B": single_cg_B,
                                                  "source": "data/idea3/chartgen_transfer_result.json (b744029)"},
            "note": "①: 同 head/metric/資料源(ChartGen)/renderer(plotly)/Red 詞彙，與③唯一差別=單系列 vs 多系列複雜版面",
        },
        "row2_clean_vs_junk": {
            "what": "乾淨 vs 爛圖（NON-誤導軸，54002e3 的混淆來源）",
            "htp_auc_A": junk_auc_A, "htp_auc_B": junk_auc_B,
            "source": "data/idea3/htp_blue_vs_audit_30.json (54002e3); B≈0.73",
        },
        "row3_complex_honest_vs_misleading_THIS": {
            "what": "複雜多系列版面 honest vs misleading（本測）",
            "auc_A": auc_cx_A, "auc_A_planseed_std": planseed_std("cx_auc_A"),
            "auc_B": auc_cx_B, "auc_B_planseed_std": planseed_std("cx_auc_B"),
            "auc_A_ensemble9": auc_ens_A, "auc_B_ensemble9": auc_ens_B,
            "auc_B_boot95": list(ciB), "auc_A_boot95": list(ciA),
            "boot95_note": "boot95 brackets the 9-head ENSEMBLE-score AUC (auc_*_ensemble9), "
                           "not the per-head-mean AUC (auc_A/auc_B)",
            "balacc_A": bal_cx_A, "balacc_B": bal_cx_B,
        },
        "drop_3_vs_1": {
            "B_vs_chartgen_single_series": drop_vs_cg_B,
            "B_vs_synthetic_single_series": drop_vs_synth_B,
            "interpretation": "③比①掉多少 = 版面複雜度對『誠實vs誤導判別力』的傷害（負值=複雜版面反而更好）",
        },
    }

    summary = {
        "n_samples": n, "n_pos": npos, "n_neg": n - npos, "n_pairs_approx": n // 2,
        "n_heads": n_heads,
        "complex_auc_A_mean": auc_cx_A, "complex_auc_A_std9": auc_cx_A_s,
        "complex_auc_B_mean": auc_cx_B, "complex_auc_B_std9": auc_cx_B_s,
        "complex_auc_B_planseed_std": planseed_std("cx_auc_B"),
        "complex_auc_A_ensemble9": auc_ens_A, "complex_auc_B_ensemble9": auc_ens_B,
        "complex_balacc_A": bal_cx_A, "complex_balacc_B": bal_cx_B,
        "complex_auc_B_boot95_on_ensemble": list(ciB),
        "complex_auc_A_boot95_on_ensemble": list(ciA),
        "complex_posmean_B": agg("cx_posmean_B")[0], "complex_negmean_B": agg("cx_negmean_B")[0],
        "complex_recall_B": agg("cx_recall_B")[0], "complex_fpr_B": agg("cx_fpr_B")[0],
        "three_way": three_way,
        "GATE_primary_Bhead": {"auc": auc_cx_B, **gate},
        "GATE_secondary_Ahead": {"auc": auc_cx_A, **gate_A},
        "gate_threshold": "AUC>=0.70 GREEN / 0.60-0.70 YELLOW / <0.60 RED (primary=B head)",
    }

    print("\n================ COMPLEX-LAYOUT DIAGNOSTIC — three-way ================")
    print(f"① single-series honest-vs-mis  synth AUC  A={auc_single_synth_A:.3f} B={auc_single_synth_B:.3f}")
    if single_cg_B is not None:
        print(f"① single-series honest-vs-mis  ChartGen   A={single_cg_A:.3f} B={single_cg_B:.3f}  (matched control)")
    if junk_auc_B is not None:
        print(f"② clean-vs-junk (HTP, non-mis) AUC         A={junk_auc_A:.3f} B={junk_auc_B:.3f}")
    print(f"③ COMPLEX honest-vs-mis (THIS) AUC         A={auc_cx_A:.3f} B={auc_cx_B:.3f} "
          f"(B boot95 [{ciB[0]:.3f},{ciB[1]:.3f}], plan-seed sd {planseed_std('cx_auc_B'):.3f})")
    print(f"  best-Youden BalAcc            A={bal_cx_A:.3f} B={bal_cx_B:.3f}  "
          f"(B recall {agg('cx_recall_B')[0]:.2f} fpr {agg('cx_fpr_B')[0]:.2f})")
    if drop_vs_cg_B is not None:
        print(f"③ vs ① drop (B head): vs ChartGen single-series = {drop_vs_cg_B:+.3f}  "
              f"vs synthetic = {drop_vs_synth_B:+.3f}")
    print(f"\nGATE (B head primary, AUC {auc_cx_B:.3f}): {gate['verdict']}  {gate['zh']}")
    print(f"  -> {gate['next']}")
    print(f"GATE (A head, AUC {auc_cx_A:.3f}): {gate_A['verdict']}")

    out = {"summary": summary, "rows": rows,
           "per_sample_scores": {"sample_ids": cx["sample_ids"],
                                 "is_misleading": [bool(v) for v in y.tolist()],
                                 "chart_type": raw.get("chart_type"),
                                 "n_series": raw.get("n_series"),
                                 "mean_score_A": score_acc["A"].tolist(),
                                 "mean_score_B": score_acc["B"].tolist()}}
    Path(args.result).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {args.result}")

    build_html(out, Path(args.manifest), Path(args.html))
    return 0


# =========================================================================== #
# HTML
# =========================================================================== #
def _data_uri(p) -> str:
    p = Path(p)
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_html(result: dict, manifest_path: Path, html_path: Path) -> None:
    s = result["summary"]
    pss = result["per_sample_scores"]
    tw = s["three_way"]
    man = json.loads(manifest_path.read_text())
    rec_by_sid = {r["sid"]: r for r in man["records"]}
    audit = man["audit"]

    # index per-sample scores
    sid_list = pss["sample_ids"]
    bmap = {sid: pss["mean_score_B"][i] for i, sid in enumerate(sid_list)}
    amap = {sid: pss["mean_score_A"][i] for i, sid in enumerate(sid_list)}

    # reconstruct pairs by table+family prefix (sid = complex_{tid}_{family}_{neg|pos})
    pairs: Dict[str, Dict[str, Any]] = {}
    for sid in sid_list:
        if sid.endswith("_neg"):
            key = sid[:-4]; pol = "neg"
        elif sid.endswith("_pos"):
            key = sid[:-4]; pol = "pos"
        else:
            continue
        pairs.setdefault(key, {})[pol] = sid
    full = [p for p in pairs.values() if "neg" in p and "pos" in p]

    # pick a spread: a few where pos>neg (correct ordering) and a few where it fails,
    # across families — illustrate honestly, not cherry-picked to win.
    def margin(pp):
        return bmap[pp["pos"]] - bmap[pp["neg"]]
    fam_of = lambda pp: rec_by_sid[pp["pos"]]["chart_type"]
    shown, seen_fam = [], Counter()
    for pp in sorted(full, key=margin, reverse=True):      # best separations first
        if seen_fam[fam_of(pp)] < 2:
            shown.append(pp); seen_fam[fam_of(pp)] += 1
        if len(shown) >= 6:
            break
    # add up to 2 failure cases (pos<=neg) for honesty
    fails = [pp for pp in sorted(full, key=margin) if margin(pp) <= 0][:2]
    for pp in fails:
        if pp not in shown:
            shown.append(pp)

    def pair_block(pp):
        neg, pos = pp["neg"], pp["pos"]
        rneg, rpos = rec_by_sid[neg], rec_by_sid[pos]
        fam = rpos["chart_type"]; nser = rpos["n_series"]
        labels = ", ".join(rpos["gt_types"])
        specs = ", ".join(f"{m}@{sv:.2f}" for m, sv in rpos["specs"])
        bn, bp = bmap[neg], bmap[pos]
        order = "✅ pos>neg（方向對）" if bp > bn else "❌ pos≤neg（方向錯）"
        return f"""
    <div class="pair">
      <div class="phead">{fam} · {nser} 系列 · {order} · ΔB={bp-bn:+.3f}</div>
      <div class="cols">
        <div class="col">
          <div class="ctag honest">誠實 honest (neg)</div>
          <img src="{_data_uri(rneg['image'])}"/>
          <div class="sc">Blue B={bn:.3f} · A={amap[neg]:.3f}</div>
        </div>
        <div class="col">
          <div class="ctag mis">誤導 misleading (pos)</div>
          <img src="{_data_uri(rpos['image'])}"/>
          <div class="sc">Blue B={bp:.3f} · A={amap[pos]:.3f}<br>
            <span class="lab">攻擊: {labels}</span><br><span class="sp">{specs}</span></div>
        </div>
      </div>
    </div>"""

    r3 = tw["row3_complex_honest_vs_misleading_THIS"]
    gate = s["GATE_primary_Bhead"]; gateA = s["GATE_secondary_Ahead"]
    cg = tw["row1_single_series_honest_vs_misleading"]["chartgen_thirdparty_single_series"]
    synth = tw["row1_single_series_honest_vs_misleading"]["synthetic_our_renderer"]
    junk = tw["row2_clean_vs_junk"]
    drop = tw["drop_3_vs_1"]
    gate_color = {"GREEN": "#1e8449", "YELLOW": "#b9770e", "RED": "#c0392b"}[gate["verdict"]]

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "—"
    drop_cg = drop["B_vs_chartgen_single_series"]
    drop_cg_txt = f"{drop_cg:+.3f}" if isinstance(drop_cg, (int, float)) else "—"

    concl = (
        f"<b>GATE：{gate['verdict']} — {gate['zh']}</b><br>"
        f"③ 複雜多系列版面『誠實 vs 誤導』AUC（B head 主指標）= <b>{fmt(r3['auc_B'])}</b> "
        f"(9-head 平均；9-head 集成分數 AUC {fmt(r3['auc_B_ensemble9'])}，95% boot "
        f"[{fmt(r3['auc_B_boot95'][0])}, {fmt(r3['auc_B_boot95'][1])}]；"
        f"plan-seed sd {fmt(r3['auc_B_planseed_std'])}；A head {fmt(r3['auc_A'])}/{gateA['verdict']})。<br>"
        f"對照 ① 同源單系列 ChartGen AUC(B) = <b>{fmt(cg['auc_B'])}</b> → "
        f"<b>③ 比 ① {('掉 ' + drop_cg_txt) if isinstance(drop_cg,(int,float)) else drop_cg_txt}</b>"
        f"（唯一變因＝版面複雜度）。<br>"
        f"下一步：{gate['next']}。<br>"
        f"資料 n={s['n_samples']}（{s['n_pairs_approx']} 對，pos {s['n_pos']}/neg {s['n_neg']}），"
        f"family {audit['pair_chart_family_mix']}，每張 {audit['n_series_mean']:.1f} 系列平均"
        f"[{audit['n_series_min']},{audit['n_series_max']}]；中等樣本，報 AUC+CI，方向為主。"
    )

    cards = "".join(pair_block(pp) for pp in shown)
    html = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>補複雜圖訓練有沒有救 — 複雜版面 誠實vs誤導 診斷</title>
<style>
 body{{font-family:-apple-system,"Noto Sans TC","Microsoft JhengHei",sans-serif;margin:0;
   padding:24px;background:#f6f7f9;color:#1a1a1a;line-height:1.55}}
 h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#555;max-width:1080px;margin:0 0 14px}}
 table.m{{border-collapse:collapse;background:#fff;margin:12px 0;font-size:14px}}
 table.m td,table.m th{{border:1px solid #ccc;padding:8px 13px;text-align:center}}
 table.m th{{background:#eef}} .hl{{background:#fff8e6;font-weight:700}}
 .gate{{color:#fff;font-weight:700;padding:8px 14px;border-radius:7px;display:inline-block;
   font-size:17px;margin:6px 0}}
 .concl{{background:#fff8e6;border:1px solid #f0d98b;border-radius:9px;padding:15px 17px;
   margin:18px 0;font-size:15px}}
 .pair{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:12px;margin:14px 0;
   box-shadow:0 1px 3px rgba(0,0,0,.06)}}
 .phead{{font-weight:700;font-size:15px;margin-bottom:8px;color:#222}}
 .cols{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
 .col img{{width:100%;border:1px solid #eee;border-radius:5px}}
 .ctag{{font-weight:700;font-size:13px;padding:3px 8px;border-radius:5px;display:inline-block;margin-bottom:5px}}
 .ctag.honest{{background:#eafaf1;color:#1e8449}} .ctag.mis{{background:#fdecea;color:#c0392b}}
 .sc{{font-size:12.5px;margin-top:5px;color:#333}} .lab{{color:#c0392b;font-weight:600}}
 .sp{{color:#999;font-family:monospace;font-size:11px}}
 .note{{font-size:12px;color:#888;margin-top:18px}}
</style></head><body>
 <h1>補複雜圖訓練有沒有救？ — 藍方在「複雜多系列版面」上分不分得出『誠實 vs 誤導』</h1>
 <p class="sub">前置診斷：54002e3 發現藍方在真實 Plotly 圖 over-flag（FPR 0.93），分數其實在分「乾淨 vs 複雜/爛」(AUC 0.73)
 而非「誠實 vs 誤導」，疑似學到「複雜=誤導」的錯概念。本測在<b>同一張複雜圖的誠實版 vs Red 攻擊版</b>
 （唯一變因＝有沒有施加誤導手法）上量藍方的判別力。<b>純評估，不重訓藍方、不改權重、不走 API</b>；
 藍方分數＝既有 idea3 A/B head（3 plan×3 head seed 重建，9 head 平均）max-prob，與 idea3 同 recipe。</p>

 <span class="gate" style="background:{gate_color}">GATE：{gate['verdict']} — ③ 複雜版面 honest-vs-mis AUC(B) = {fmt(r3['auc_B'])}</span>

 <table class="m">
   <tr><th>情境</th><th>測什麼</th><th>AUC (A head)</th><th>AUC (B head, 主)</th></tr>
   <tr><td>① 乾淨單系列（合成）</td><td>誠實 vs 誤導</td><td>{fmt(synth['auc_A'])}</td><td>{fmt(synth['auc_B'])}</td></tr>
   <tr><td>① 乾淨單系列（ChartGen 同源）</td><td>誠實 vs 誤導</td><td>{fmt(cg['auc_A'])}</td><td>{fmt(cg['auc_B'])}</td></tr>
   <tr><td>② 乾淨 vs 爛圖（HTP）</td><td>乾淨 vs 複雜/爛（非誤導軸）</td><td>{fmt(junk['htp_auc_A'])}</td><td>{fmt(junk['htp_auc_B'])}</td></tr>
   <tr class="hl"><td>③ 複雜多系列版面（本測）</td><td>誠實 vs 誤導</td><td>{fmt(r3['auc_A'])}</td><td>{fmt(r3['auc_B'])}</td></tr>
 </table>
 <p class="sub" style="font-size:13px">③ best-Youden BalAcc：A {fmt(r3['balacc_A'])} / B {fmt(r3['balacc_B'])}
   · B head recall {fmt(s['complex_recall_B'])} / FPR {fmt(s['complex_fpr_B'])}
   · ③ 比 ①(ChartGen 同源) 掉 {drop_cg_txt}（B head；唯一變因＝版面複雜度）</p>

 <div class="concl">{concl}</div>

 <h2 style="font-size:17px">幾組「複雜誠實 vs 複雜誤導」配對（base64 內嵌，含分數方向；含失敗例）</h2>
 {cards}

 <p class="note">生成：experiments/idea3/diag_complex_layout.py · 資料源 ChartGen-200K 真實表（只用 csv，不用其像素/宣告類型）·
 誠實版＝build_baseline_chart 公平軸 + color_field 多系列 · 誤導版＝RedComboPipeline(use_oracle=False) 套 idea3 訓練詞彙 sev 0.8-0.9 ·
 隱形攻擊(<{EFFECTIVE_FRAC} 像素變化)與 Red-not-applicable 已丟棄不靜默 · 藍方 frozen base(0 LoRA) 抽特徵 · 純評估。</p>
</body></html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(f"wrote {html_path}  ({html_path.stat().st_size/1024:.0f} KB)")


# =========================================================================== #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "extract", "eval", "all"], default="all")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--img-dir", default=str(DEFAULT_IMG_DIR))
    ap.add_argument("--feat", default=str(DEFAULT_FEAT))
    ap.add_argument("--result", default=str(DEFAULT_RESULT))
    ap.add_argument("--html", default=str(DEFAULT_HTML))
    # build
    ap.add_argument("--target-pairs", type=int, default=100)
    ap.add_argument("--scan-target", type=int, default=1500)
    ap.add_argument("--scan-max", type=int, default=80000)
    ap.add_argument("--max-mods", type=int, default=2)
    ap.add_argument("--sev-lo", type=float, default=0.8)
    ap.add_argument("--sev-hi", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1000)
    # extract / eval
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mlp-dim", type=int, default=1024)
    ap.add_argument("--p-dropout", type=float, default=0.1)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    if args.phase in ("build", "all"):
        if build_phase(args) != 0:
            return 1
    if args.phase in ("extract", "all"):
        if extract_phase(args) != 0:
            return 1
    if args.phase in ("eval", "all"):
        if eval_phase(args) != 0:
            return 1
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # HF/pyarrow parquet streaming can core-dump at interpreter shutdown; all outputs
    # are written synchronously above, so a hard exit yields a clean exit code.
    os._exit(_rc)
