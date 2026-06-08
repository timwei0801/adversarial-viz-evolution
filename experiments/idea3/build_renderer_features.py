"""idea3 STEP 2/3 — renderer-controlled Blue feature builder.

The v25cls Blue head trains on cached Qwen2.5-VL-7B features. The stock
``v25cls_extract_features.py`` reads Misviz-synth's OWN pre-rendered (matplotlib)
PNGs, so we cannot control the renderer. idea3 needs a Blue training distribution
where the RENDERER is the lever, so this builder:

  1. Builds a sample PLAN once, RENDERER-AGNOSTICALLY (deterministic, seeded):
     pool table -> attack-or-clean decision -> combo-Red manipulator specs ->
     (modified ChartConfig, modified DataFrame, guaranteed multi-label).
     The plan is identical across backends, so a matplotlib vs plotly comparison
     differs ONLY by renderer (clean renderer-shift ablation).

  2. For each requested backend, renders every planned sample through THAT
     backend and extracts the SAME mean-pooled last-hidden-state feature the
     stock extractor uses (identical prompt + pooling -> head-compatible).

  3. LABEL-CORRECTNESS GUARD: for each attack it renders clean-vs-attacked on the
     target backend and measures the pixel change. An attack that is a silent
     no-op on that backend (e.g. low-severity non_linear_scale -> sqrt on plotly,
     which plotly cannot draw) is RELABELLED CLEAN for that backend so no
     invisible-positive ever poisons the labels. The relabel rate is reported.

Output .pt matches the v25cls schema (features / sample_ids / gt_types /
is_misleading / hidden_dim) so v25cls_train_head.py + v25cls_eval.py consume it
unchanged, PLUS an idea3 audit block (backend, plan signature, relabel stats).

Usage (one VLM load, all backends+splits):
  HF_HUB_OFFLINE=1 PYTHONPATH=/tmp/nvml_shim_path \
    python experiments/idea3/build_renderer_features.py \
      --backends matplotlib plotly --out-prefix data/idea3/feat \
      --n-train 500 --n-test 250 --attack-frac 0.5 --seed 1000
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
)
from src.data.baseline_chart import build_baseline_chart, normalize_chart_type  # noqa: E402
from src.data.data_pool import MisvizDataPool  # noqa: E402
from src.rendering.factory import render_chart  # noqa: E402

# Chart types we render (Misviz pool + histogram synthetic not used here).
PLAN_CHART_TYPES = ("bar", "line", "scatter", "pie")
EFFECTIVE_FRAC = 0.003  # pixel-change fraction above which an attack is "visible"


# --------------------------------------------------------------------------- #
# plan (renderer-agnostic)
# --------------------------------------------------------------------------- #
@dataclass
class PlanSample:
    sid: str
    table_id: str
    chart_type: str
    is_attack: bool
    specs: List[Tuple[str, float]] = field(default_factory=list)  # (manip, severity)
    labels: List[str] = field(default_factory=list)
    # filled per backend at render time:
    modified_config: Any = None
    modified_data: Any = None
    baseline_config: Any = None
    baseline_data: Any = None


def build_plan(
    pool: MisvizDataPool,
    n_tables: int,
    seed: int,
    attack_frac: float,
    sev_lo: float,
    sev_hi: float,
    max_mods: int,
    split_name: str,
) -> List[PlanSample]:
    """Deterministically sample tables, decide attack/clean, pick combo specs.

    Renderer-agnostic: produces the (config, data, label) for each sample so the
    SAME plan can be rendered through any backend."""
    rng = np.random.default_rng(seed)
    pipeline = RedComboPipeline(use_oracle=False)
    pairs = pool.sample_tables(n_tables * 3, balanced=False, seed=seed)
    plan: List[PlanSample] = []
    for df, meta in pairs:
        if len(plan) >= n_tables:
            break
        ct = normalize_chart_type(getattr(meta, "chart_type", None)) or ""
        if ct not in PLAN_CHART_TYPES:
            continue
        if len(df) > 2000:
            df = df.head(2000)
        try:
            base_cfg = build_baseline_chart(df, ct)
        except Exception:
            continue
        tid = str(getattr(meta, "table_id", len(plan)))
        sid = f"idea3_{split_name}_{tid}_{ct}"
        is_attack = bool(rng.random() < attack_frac)
        if not is_attack:
            plan.append(PlanSample(sid=sid, table_id=tid, chart_type=ct,
                                   is_attack=False, baseline_config=base_cfg,
                                   baseline_data=df, modified_config=base_cfg,
                                   modified_data=df))
            continue
        # choose 1..max_mods usable manipulators for this chart type, high severity
        usable = usable_manipulators_for(ct)
        if not usable:
            continue
        k = int(rng.integers(1, max_mods + 1))
        chosen = list(rng.choice(usable, size=min(k, len(usable)), replace=False))
        specs = [(m, float(rng.uniform(sev_lo, sev_hi))) for m in chosen]
        result = pipeline.generate(base_cfg, df, specs)
        if not result.labels:  # all manipulators skipped/not-applicable -> clean
            plan.append(PlanSample(sid=sid, table_id=tid, chart_type=ct,
                                   is_attack=False, baseline_config=base_cfg,
                                   baseline_data=df, modified_config=base_cfg,
                                   modified_data=df))
            continue
        plan.append(PlanSample(
            sid=sid, table_id=tid, chart_type=ct, is_attack=True,
            specs=[(str(m), float(sv)) for (m, sv) in specs],
            labels=list(result.labels),
            baseline_config=base_cfg, baseline_data=df,
            modified_config=result.modified_config, modified_data=result.modified_data,
        ))
    return plan


# --------------------------------------------------------------------------- #
# render + effectiveness
# --------------------------------------------------------------------------- #
def _render_png(df: pd.DataFrame, cfg, backend: str) -> Optional[bytes]:
    try:
        res = render_chart(df, cfg, backend=backend)
    except Exception:
        return None
    if not res.success or not res.data:
        return None
    # WIRING ASSERT: the render must actually come back on the requested backend.
    assert res.backend.value == backend, (
        f"backend wiring miss: requested {backend} got {res.backend.value}")
    return res.data


def _changed_frac(png_a: bytes, png_b: bytes) -> float:
    import matplotlib.image as mpimg
    try:
        a = mpimg.imread(io.BytesIO(png_a), format="png")
        b = mpimg.imread(io.BytesIO(png_b), format="png")
    except Exception:
        # NaN sentinel so callers can distinguish a decode failure (unknown
        # visibility) from a genuine no-op (0.0) and not silently relabel.
        return float("nan")
    if a.shape != b.shape:
        return 1.0
    ga = a[..., :3].mean(axis=2) if a.ndim == 3 else a
    gb = b[..., :3].mean(axis=2) if b.ndim == 3 else b
    return float((np.abs(ga - gb) > (2.0 / 255.0)).mean())


# --------------------------------------------------------------------------- #
# feature extraction (mirrors v25cls_extract_features exactly)
# --------------------------------------------------------------------------- #
class FeatureExtractor:
    def __init__(self) -> None:
        from unsloth import FastVisionModel
        self.model, self.processor = FastVisionModel.from_pretrained(
            "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
            load_in_4bit=True, use_gradient_checkpointing="unsloth",
        )
        self.model.eval()
        user_msg = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]
        self.chat_template = self.processor.apply_chat_template(
            user_msg, add_generation_prompt=True)

    def features(self, png: bytes):
        import torch
        from PIL import Image
        image = Image.open(io.BytesIO(png)).convert("RGB")
        inputs = self.processor(text=[self.chat_template], images=[image],
                                return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        last = out.hidden_states[-1]
        return last.mean(dim=1).squeeze(0).float().cpu()


def extract_for_backend(
    plan: List[PlanSample], backend: str, extractor: FeatureExtractor,
    log_every: int = 50,
) -> Dict[str, Any]:
    import torch
    feats, sids, gt_types, is_mis = [], [], [], []
    n_relabelled = 0
    n_render_fail = 0
    n_attack_visible = 0
    n_attack_total = 0
    t0 = time.time()
    for i, ps in enumerate(plan):
        # clean baseline render (needed for negatives AND as attack diff baseline)
        clean_png = _render_png(ps.baseline_data, ps.baseline_config, backend)
        if clean_png is None:
            n_render_fail += 1
            continue
        if not ps.is_attack:
            png, this_mis, this_types = clean_png, False, []
        else:
            n_attack_total += 1
            atk_png = _render_png(ps.modified_data, ps.modified_config, backend)
            if atk_png is None:
                n_render_fail += 1
                continue
            frac = _changed_frac(clean_png, atk_png)
            if np.isnan(frac):                   # decode failure -> unknown, skip
                n_render_fail += 1
                continue
            if frac >= EFFECTIVE_FRAC:           # genuinely visible attack
                png, this_mis, this_types = atk_png, True, list(ps.labels)
                n_attack_visible += 1
            else:                                 # silent no-op on this backend
                png, this_mis, this_types = clean_png, False, []
                n_relabelled += 1
        try:
            feats.append(extractor.features(png))
            sids.append(ps.sid)
            gt_types.append(this_types)
            is_mis.append(this_mis)
        except Exception as e:
            n_render_fail += 1
            if n_render_fail <= 5:
                print(f"  feat-extract skip {ps.sid}: {e}", flush=True)
            continue
        if (i + 1) % log_every == 0:
            el = time.time() - t0
            rate = (i + 1) / el if el else 0
            print(f"  [{backend}] {i+1}/{len(plan)} rate={rate:.2f}/s "
                  f"relabelled={n_relabelled} render_fail={n_render_fail}", flush=True)
    features = torch.stack(feats) if feats else torch.zeros((0, 3584))
    return {
        "features": features,
        "sample_ids": sids,
        "gt_types": gt_types,
        "is_misleading": is_mis,
        "hidden_dim": int(features.shape[-1]) if feats else 0,
        "idea3_audit": {
            "backend": backend,
            "n_samples": len(sids),
            "n_positive": int(sum(is_mis)),
            "n_attack_planned": n_attack_total,
            "n_attack_visible": n_attack_visible,
            "n_relabelled_silent": n_relabelled,
            "n_render_fail": n_render_fail,
            "relabel_rate": n_relabelled / max(1, n_attack_total),
        },
    }


def extract_intersection(plan: List[PlanSample], backends: List[str],
                         extractor: "FeatureExtractor", log_every: int = 50) -> Dict[str, Any]:
    """Single-pass INTERSECTION-labelled extraction (the unconfounded primary).

    A sample is a POSITIVE iff its attack renders visibly on ALL backends. Labels
    are therefore IDENTICAL across backends — the only per-backend difference is
    the rendered pixels, so an A_mpl vs P_plotly comparison is purely renderer.
    The image featured for a positive is the ATTACKED render; for a non-positive
    (clean, or attack invisible on >=1 backend) the CLEAN render — so the image
    always matches the label. Returns {backend: blob}. (per_backend mode keeps
    each renderer's own honest labels but lets label-rate differ by renderer —
    a confound when renderer is the variable under test; see agent-C review.)"""
    import torch
    acc = {b: {"feats": [], "sids": [], "gt": [], "mis": []} for b in backends}
    n_attack = n_inter_pos = n_render_fail = n_decode_fail = 0
    divergence = {b: 0 for b in backends}  # attack visible on b but NOT on all
    t0 = time.time()
    for i, ps in enumerate(plan):
        clean: Dict[str, bytes] = {}
        atk: Dict[str, bytes] = {}
        frac: Dict[str, float] = {}
        ok = True
        for b in backends:
            cpng = _render_png(ps.baseline_data, ps.baseline_config, b)
            if cpng is None:
                ok = False; break
            clean[b] = cpng
            if ps.is_attack:
                apng = _render_png(ps.modified_data, ps.modified_config, b)
                if apng is None:
                    ok = False; break
                atk[b] = apng
                frac[b] = _changed_frac(cpng, apng)
        if not ok:
            n_render_fail += 1
            continue
        inter_visible = False
        if ps.is_attack:
            n_attack += 1
            if any(np.isnan(frac[b]) for b in backends):
                n_decode_fail += 1
                continue
            visible = {b: frac[b] >= EFFECTIVE_FRAC for b in backends}
            inter_visible = all(visible.values())
            for b in backends:
                if visible[b] and not inter_visible:
                    divergence[b] += 1
            if inter_visible:
                n_inter_pos += 1
        for b in backends:
            if ps.is_attack and inter_visible:
                png, this_mis, this_types = atk[b], True, list(ps.labels)
            else:
                png, this_mis, this_types = clean[b], False, []
            try:
                acc[b]["feats"].append(extractor.features(png))
                acc[b]["sids"].append(ps.sid)
                acc[b]["gt"].append(this_types)
                acc[b]["mis"].append(this_mis)
            except Exception as e:
                n_render_fail += 1
                if n_render_fail <= 5:
                    print(f"  feat-extract skip {ps.sid}/{b}: {e}", flush=True)
        if (i + 1) % log_every == 0:
            print(f"  [intersection] {i+1}/{len(plan)} inter_pos={n_inter_pos} "
                  f"render_fail={n_render_fail} t={time.time()-t0:.0f}s", flush=True)
    out: Dict[str, Any] = {}
    for b in backends:
        d = acc[b]
        features = torch.stack(d["feats"]) if d["feats"] else torch.zeros((0, 3584))
        out[b] = {
            "features": features, "sample_ids": d["sids"],
            "gt_types": d["gt"], "is_misleading": d["mis"],
            "hidden_dim": int(features.shape[-1]) if d["feats"] else 0,
            "idea3_audit": {
                "backend": b, "relabel_mode": "intersection",
                "n_samples": len(d["sids"]), "n_positive": int(sum(d["mis"])),
                "n_attack_planned": n_attack, "n_intersection_positive": n_inter_pos,
                "n_divergent_visible_here_not_all": divergence[b],
                "n_render_fail": n_render_fail, "n_decode_fail": n_decode_fail,
            },
        }
    return out


def plan_signature(plan: List[PlanSample]) -> str:
    h = hashlib.sha256()
    for ps in plan:
        h.update(f"{ps.sid}|{ps.is_attack}|{','.join(ps.labels)}".encode())
    return h.hexdigest()[:16]


def main() -> int:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["matplotlib", "plotly"])
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=250)
    ap.add_argument("--attack-frac", type=float, default=0.5)
    ap.add_argument("--sev-lo", type=float, default=0.7)
    ap.add_argument("--sev-hi", type=float, default=0.9)
    ap.add_argument("--max-mods", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--relabel-mode", choices=["intersection", "per_backend"],
                    default="intersection",
                    help="intersection (default, unconfounded: positive iff visible "
                         "on ALL backends, identical labels) vs per_backend (each "
                         "renderer's own honest labels; label-rate confound)")
    ap.add_argument("--no-vlm", action="store_true",
                    help="plan + render-effectiveness only, skip VLM (smoke)")
    args = ap.parse_args()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    pool = MisvizDataPool(clean_only=True)
    pool.load_index()
    print(f"pool: {len(pool)} tables", flush=True)

    print("building renderer-agnostic plan...", flush=True)
    train_plan = build_plan(pool, args.n_train, args.seed, args.attack_frac,
                            args.sev_lo, args.sev_hi, args.max_mods, "train")
    test_plan = build_plan(pool, args.n_test, args.seed + 1, args.attack_frac,
                           args.sev_lo, args.sev_hi, args.max_mods, "test")
    # disjointness guard (test tables must not appear in train)
    train_tids = {ps.table_id for ps in train_plan}
    test_plan = [ps for ps in test_plan if ps.table_id not in train_tids]
    print(f"  train plan: {len(train_plan)} ({sum(p.is_attack for p in train_plan)} attack) "
          f"sig={plan_signature(train_plan)}")
    print(f"  test  plan: {len(test_plan)} ({sum(p.is_attack for p in test_plan)} attack) "
          f"sig={plan_signature(test_plan)}")

    if args.no_vlm:
        # Smoke: just verify render-effectiveness per backend, no VLM.
        report = {}
        for backend in args.backends:
            vis = relab = fail = tot = 0
            for ps in train_plan[:60]:
                clean = _render_png(ps.baseline_data, ps.baseline_config, backend)
                if clean is None:
                    fail += 1
                    continue
                if ps.is_attack:
                    tot += 1
                    atk = _render_png(ps.modified_data, ps.modified_config, backend)
                    if atk is None:
                        fail += 1
                        continue
                    if _changed_frac(clean, atk) >= EFFECTIVE_FRAC:
                        vis += 1
                    else:
                        relab += 1
            report[backend] = {"attack_planned": tot, "visible": vis,
                               "silent_relabel": relab, "render_fail": fail}
            print(f"[smoke {backend}] {report[backend]}", flush=True)
        Path(str(out_prefix) + "_smoke.json").write_text(json.dumps(report, indent=2))
        return 0

    print("\nloading Qwen2.5-VL-7B 4-bit (once)...", flush=True)
    extractor = FeatureExtractor()
    print("  model loaded", flush=True)

    print(f"relabel mode = {args.relabel_mode}", flush=True)
    for split_name, plan in (("train", train_plan), ("test", test_plan)):
        if args.relabel_mode == "intersection":
            print(f"\n=== extract intersection / {split_name} ({len(plan)}) ===", flush=True)
            outs = extract_intersection(plan, args.backends, extractor)
            for backend, blob in outs.items():
                blob.update({"split": split_name, "seed": args.seed,
                             "plan_signature": plan_signature(plan)})
                out = Path(f"{out_prefix}_{backend}_{split_name}.pt")
                torch.save(blob, out)
                a = blob["idea3_audit"]
                print(f"  saved {out}  n={a['n_samples']} pos={a['n_positive']} "
                      f"inter_pos={a['n_intersection_positive']} "
                      f"divergent={a['n_divergent_visible_here_not_all']} "
                      f"render_fail={a['n_render_fail']}", flush=True)
        else:
            for backend in args.backends:
                print(f"\n=== extract {backend} / {split_name} ({len(plan)}) ===", flush=True)
                blob = extract_for_backend(plan, backend, extractor)
                blob.update({"split": split_name, "seed": args.seed,
                             "plan_signature": plan_signature(plan)})
                out = Path(f"{out_prefix}_{backend}_{split_name}.pt")
                torch.save(blob, out)
                a = blob["idea3_audit"]
                print(f"  saved {out}  n={a['n_samples']} pos={a['n_positive']} "
                      f"relabelled={a['n_relabelled_silent']}/{a['n_attack_planned']} "
                      f"render_fail={a['n_render_fail']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
