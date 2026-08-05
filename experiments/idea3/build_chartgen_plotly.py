"""idea3 THIRD-PARTY PLOTLY re-test — build the ChartGen-Plotly eval set.

Background
----------
GATE 3 measured a renderer-shift of +6.9pp on Blue heads that contained plotly in
their training mix (build_renderer_features.py synthetic self-test). 8b53b57 then
found that shift transfers ~0% to Misviz-REAL — but both A/B heads collapsed to
over-flagger there (AUC 0.43 < chance, floor effect), so the memo pre-registered a
caveat: "whether a NON-collapsed Blue would show renderer transfer is untested".

This builder answers that caveat on a THIRD-PARTY CLEAN PLOTLY renderer we did not
participate in generating. It uses HuggingFace ``SD122025/ChartGen-200K`` purely as
a source of real-world DATA + chart-type distribution (third-party demo tables, not
our hand-picked Misviz pool). It does NOT use ChartGen's own pixels (that would mix
in its title/style as a confound). Instead, per the memo:

  1. STREAM-FILTER ChartGen rows whose ``code`` is a Plotly program (grep "plotly")
     and whose ``csv`` parses to a DataFrame with a chart-type in idea3's trained
     four families {bar, line, scatter, pie}. Every drop reason is counted + logged.
  2. For each kept table, render a PAIR through OUR ``render_chart(backend=plotly)``:
       - NEGATIVE (clean): build_baseline_chart(df, ct) -> render
       - POSITIVE (misleading): RedComboPipeline(use_oracle=False).generate(...) with
         manipulators drawn ONLY from idea3's trained ``usable_manipulators_for(ct)``
         (so the attack distribution matches the A/B heads' training; no untrained
         "wall ①" types) -> render.
     The ONLY difference between a paired neg and pos is the Red attack, so the eval
     isolates the attack as the single variable (memo's explicit goal).
  3. LABEL-CORRECTNESS GUARD (reused byte-identical from build_renderer_features):
     an attack whose plotly render differs from the clean render by < EFFECTIVE_FRAC
     pixels is a silent no-op on this renderer -> the POSITIVE is DROPPED + logged
     (never relabel an invisible attack as a positive). Red not-applicable (empty
     labels) -> POSITIVE dropped + logged. Decode/ render failures -> dropped + logged.

  kaleido NOTE: plotly->png needs kaleido. ``_render_png`` asserts the result really
  came back on the plotly backend (res.backend.value == "plotly"); render_chart with
  an explicit backend does NOT fall back to matplotlib, so a missing-kaleido env
  would surface as render failures (dropped), never as a silent matplotlib swap.

Phase ``extract`` then re-loads the rendered PNGs through the SAME frozen base VLM +
masked-mean/autocast recipe as extract_real_features.py (asserts 0 LoRA params; the
heads were trained on FROZEN-base features) and writes a v25cls-schema .pt that
load_cached() consumes unchanged.

Usage
-----
  # Phase 1 (CPU): stream + filter + render the paired eval set
  python experiments/idea3/build_chartgen_plotly.py --phase build \
      --target-pairs 400 --img-dir data/idea3/chartgen_images \
      --manifest data/idea3/chartgen_manifest.json

  # Phase 2 (GPU): extract frozen-base features
  CUDA_VISIBLE_DEVICES=1 python experiments/idea3/build_chartgen_plotly.py \
      --phase extract --manifest data/idea3/chartgen_manifest.json \
      --out data/idea3/chartgen_plotly_frozen.pt
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import re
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

# Single source of truth for render + label-correctness (byte-identical to the
# synthetic GATE-3 builder the A/B heads were trained from).
from experiments.idea3.build_renderer_features import (  # noqa: E402
    EFFECTIVE_FRAC,
    _changed_frac,
    _render_png,
)
from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
)
from src.data.baseline_chart import build_baseline_chart, normalize_chart_type  # noqa: E402

HF_DATASET = "SD122025/ChartGen-200K"
PLAN_CHART_FAMILIES = ("bar", "line", "scatter", "pie")  # idea3 PLAN_CHART_TYPES
BACKEND = "plotly"
_HEADER_CT = re.compile(r"ChartType\s*=\s*([^,\n]+)", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# chart-type inference
# --------------------------------------------------------------------------- #
def chart_family(ct_raw: Optional[str]) -> Optional[str]:
    """Collapse a (possibly variant) chart-type label to one of idea3's four
    trained families, or None if it falls outside them (3D/area/histogram/donut/
    heatmap/box/... are dropped so we never introduce an untrained 'wall ①' type)."""
    n = normalize_chart_type(ct_raw) or ""
    n = n.lower()
    if "bar" in n:
        return "bar"
    if "line" in n:
        return "line"
    if "scatter" in n or "bubble" in n:
        return "scatter"
    if "pie" in n:
        return "pie"
    return None


def infer_chart_type(code: str) -> Optional[str]:
    """Prefer ChartGen's '# Variation: ChartType=...' header; fall back to grepping
    the plotly call (px.bar / go.Bar / ...). Returns a trained-family token or None."""
    m = _HEADER_CT.search(code)
    if m:
        fam = chart_family(m.group(1))
        if fam:
            return fam
    low = code.lower()
    for fam, needles in (
        ("scatter", ("px.scatter", "go.scatter", "scatterpolar")),
        ("bar", ("px.bar", "go.bar")),
        ("line", ("px.line", "go.line")),
        ("pie", ("px.pie", "go.pie")),
    ):
        if any(nd in low for nd in needles):
            return fam
    return None


def parse_csv(csv_str: str) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(io.StringIO(csv_str))
    except Exception:
        return None
    if df is None or df.empty or df.shape[1] < 2 or df.shape[0] < 2:
        return None
    if len(df) > 2000:
        df = df.head(2000)
    return df


# --------------------------------------------------------------------------- #
# streaming filter -> candidate tables
# --------------------------------------------------------------------------- #
def stream_candidates(scan_max: int, need: int, drops: Counter) -> List[Dict[str, Any]]:
    """Stream ChartGen, keep rows that are (plotly code) AND (csv parses) AND
    (chart type in a trained family). Stops once `need` candidates are collected or
    `scan_max` rows are scanned. select_columns drops the heavy image/doctags so no
    PIL/arrow image-decode runs (reduces, but does not fully fix, the intermittent
    pyarrow at-exit core-dump — the os._exit(0) in __main__ is the real guard)."""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    ds = ds.select_columns(["id", "code", "csv"])
    # fail-fast schema probe: surface a column/format drift in seconds instead of
    # after a 60k-row scan silently returning 0 candidates.
    probe = next(iter(ds))
    print(f"[schema] columns={list(probe.keys())} "
          f"code[:80]={(probe.get('code') or '')[:80]!r}", flush=True)
    cands: List[Dict[str, Any]] = []
    n_scanned = 0
    it = iter(ds)
    t0 = time.time()
    try:
        while n_scanned < scan_max and len(cands) < need:
            try:
                ex = next(it)
            except StopIteration:
                drops["dataset_exhausted"] += 1
                break
            n_scanned += 1
            code = ex.get("code") or ""
            if "plotly" not in code.lower():
                drops["not_plotly"] += 1
                continue
            csv_str = ex.get("csv") or ""
            if not csv_str.strip():
                drops["no_csv"] += 1
                continue
            df = parse_csv(csv_str)
            if df is None:
                drops["csv_parse_fail"] += 1
                continue
            ct = infer_chart_type(code)
            if ct is None:
                drops["charttype_outside_families"] += 1
                continue
            cands.append({"id": str(ex.get("id")), "chart_type": ct, "df": df})
            if len(cands) % 100 == 0:
                print(f"  scanned={n_scanned} plotly_kept={len(cands)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    finally:
        # Help the parquet streaming generator finalize now rather than at
        # interpreter shutdown (where pyarrow can core-dump on cleanup).
        del it
        ds = None
        gc.collect()
    print(f"[stream] scanned={n_scanned} candidates={len(cands)} "
          f"(plotly+csv+trained-type)", flush=True)
    drops["scanned_total"] = n_scanned
    return cands


# --------------------------------------------------------------------------- #
# render the paired (clean, attacked) eval set
# --------------------------------------------------------------------------- #
def build_phase(args: argparse.Namespace) -> int:
    img_dir = Path(args.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    drops: Counter = Counter()

    cands = stream_candidates(args.scan_max, args.scan_target, drops)
    fam_hist = Counter(c["chart_type"] for c in cands)
    print(f"[stream] candidate chart-type mix: {dict(fam_hist)}", flush=True)

    pipeline = RedComboPipeline(use_oracle=False)
    manifest: List[Dict[str, Any]] = []
    n_pairs = 0
    pos_fam = Counter()
    type_hist = Counter()
    t0 = time.time()

    for c in cands:
        if n_pairs >= args.target_pairs:
            break
        df, ct, tid = c["df"], c["chart_type"], c["id"]

        # --- clean baseline (negative) ---
        try:
            base_cfg = build_baseline_chart(df, ct)
        except Exception:
            drops["baseline_build_fail"] += 1
            continue
        # build_baseline_chart DEGRADES the requested type when the parsed csv can't
        # satisfy it (e.g. a bar/pie table with no categorical column becomes a
        # HISTOGRAM — an untrained family the heads never saw). Drop any pair whose
        # actually-rendered type fell outside the four trained families, so we never
        # feed the heads an off-distribution chart and the audit mix reflects what was
        # truly rendered (not just what the header claimed).
        rfam = chart_family(base_cfg.chart_type)
        if rfam is None:
            drops["baseline_degraded_offfamily"] += 1
            continue
        rendered_ct = str(base_cfg.chart_type)
        clean_png = _render_png(df, base_cfg, BACKEND)
        if clean_png is None:
            drops["clean_render_fail"] += 1
            continue

        # --- Red attack (positive), trained vocabulary only ---
        # usable_manipulators_for never returns [] (bar-list fallback in combo_pipeline),
        # so this branch is defensive/never-fires given chart_family restricts ct to the
        # four trained families; kept for parity with build_renderer_features.
        usable = usable_manipulators_for(ct)
        if not usable:
            drops["no_usable_manipulators"] += 1
            continue
        k = int(rng.integers(1, args.max_mods + 1))
        chosen = list(rng.choice(usable, size=min(k, len(usable)), replace=False))
        specs = [(str(m), float(rng.uniform(args.sev_lo, args.sev_hi))) for m in chosen]
        try:
            res = pipeline.generate(base_cfg, df, specs)
        except Exception:
            drops["red_apply_error"] += 1
            continue
        if not res.labels:  # every chosen manipulator was not-applicable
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
        if frac < EFFECTIVE_FRAC:  # silent no-op on plotly -> never a positive
            drops["attack_invisible_on_plotly"] += 1
            continue

        # label-provenance invariant: every emitted label is a canonical MisleaderType
        # value (so load_cached's per-type multi-hot never silently drops it).
        assert all(lab in RedComboPipeline.TYPE_NAMES for lab in res.labels), res.labels

        # --- both sides valid: commit the matched pair ---
        sid_neg = f"chartgen_{tid}_{ct}_neg"
        sid_pos = f"chartgen_{tid}_{ct}_pos"
        (img_dir / f"{sid_neg}.png").write_bytes(clean_png)
        (img_dir / f"{sid_pos}.png").write_bytes(atk_png)
        manifest.append({"sid": sid_neg, "image": str(img_dir / f"{sid_neg}.png"),
                         "is_misleading": False, "gt_types": [],
                         "chart_type": ct, "rendered_chart_type": rendered_ct,
                         "table_id": tid, "specs": []})
        manifest.append({"sid": sid_pos, "image": str(img_dir / f"{sid_pos}.png"),
                         "is_misleading": True, "gt_types": list(res.labels),
                         "chart_type": ct, "rendered_chart_type": rendered_ct,
                         "table_id": tid, "specs": [[m, s] for (m, s) in specs],
                         "changed_frac": float(frac)})
        n_pairs += 1
        pos_fam[ct] += 1
        for lab in res.labels:
            type_hist[lab] += 1
        if n_pairs % 50 == 0:
            print(f"  pairs={n_pairs}/{args.target_pairs} "
                  f"({time.time()-t0:.0f}s) drops={dict(drops)}", flush=True)

    n_pos = sum(1 for m in manifest if m["is_misleading"])
    n_neg = len(manifest) - n_pos
    audit = {
        "dataset": HF_DATASET, "backend": BACKEND,
        "n_candidates_streamed": len(cands),
        "n_pairs": n_pairs, "n_samples": len(manifest),
        "n_positive": n_pos, "n_negative": n_neg,
        "target_pairs": args.target_pairs,
        "pos_chart_family_mix": dict(pos_fam),
        "candidate_chart_family_mix": dict(fam_hist),
        "positive_label_type_hist": dict(type_hist),
        "drop_reasons": dict(drops),
        "params": {"seed": args.seed, "max_mods": args.max_mods,
                   "sev_lo": args.sev_lo, "sev_hi": args.sev_hi,
                   "effective_frac": EFFECTIVE_FRAC, "scan_max": args.scan_max,
                   "scan_target": args.scan_target},
    }
    Path(args.manifest).write_text(json.dumps(
        {"audit": audit, "records": manifest}, indent=2))
    print("\n================ CHARTGEN-PLOTLY BUILD ================", flush=True)
    print(f"pairs={n_pairs}  samples={len(manifest)}  pos={n_pos} neg={n_neg}", flush=True)
    print(f"pos chart-family mix: {dict(pos_fam)}", flush=True)
    print(f"positive label types: {dict(type_hist)}", flush=True)
    print(f"DROP REASONS (not silent): {dict(drops)}", flush=True)
    print(f"wrote manifest -> {args.manifest}  (+ images in {img_dir})", flush=True)
    if n_pairs < args.target_pairs:
        print(f"WARNING: only {n_pairs}/{args.target_pairs} pairs "
              f"(scan_max={args.scan_max} or candidates exhausted)", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# extract frozen-base features (mirrors extract_real_features.py forward_features)
# --------------------------------------------------------------------------- #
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
    # assert TRULY frozen (no LoRA) — guards against the 06-04 adapter trap; the
    # A/B heads were trained on frozen-base features.
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora" in n.lower())
    assert n_lora == 0, f"expected frozen base but found {n_lora} LoRA params"
    print("[model] confirmed frozen base (0 LoRA params)", flush=True)

    # Mirrors extract_real_features.py (the recipe used for the 8b53b57 Misviz-real
    # comparison), so ChartGen numbers are directly comparable to that experiment.
    # vs the head-TRAINING extractor (build_renderer_features.FeatureExtractor): (i)
    # masked-mean vs plain-mean is neutral there (it ran batch=1 -> no padding) and
    # masked-mean is the correct batched generalization; (ii) autocast bf16 adds a
    # ~0.3pp uniform offset (step3 frozen-autocast control) that applies EQUALLY to
    # the A and B heads scoring these same features, so the B-A delta is unaffected.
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
        "hidden_dim": int(features.shape[-1]), "split": "chartgen_plotly",
        "adapter": "", "recipe": "frozen_base_masked_mean_autocast",
        "backend": BACKEND, "dataset": HF_DATASET, "n_err": n_err,
    }
    torch.save(out, args.out)
    print(f"\n[chartgen] saved {tuple(features.shape)} pos={kp} "
          f"neg={features.shape[0]-kp} err={n_err} -> {args.out} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    if n_err:
        print(f"WARNING: {n_err} image(s) failed extraction -> the saved set is no "
              f"longer guaranteed exactly 1:1 paired (build was). Cite pos={kp} "
              f"neg={features.shape[0]-kp} from the blob, not the build manifest.",
              flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "extract", "all"], default="all")
    ap.add_argument("--manifest", default="data/idea3/chartgen_manifest.json")
    ap.add_argument("--img-dir", default="data/idea3/chartgen_images")
    ap.add_argument("--out", default="data/idea3/chartgen_plotly_frozen.pt")
    ap.add_argument("--target-pairs", type=int, default=400)
    ap.add_argument("--scan-target", type=int, default=900,
                    help="candidate tables to stream before rendering (headroom for "
                         "render/attack drops)")
    ap.add_argument("--scan-max", type=int, default=60000,
                    help="hard cap on rows streamed (safety)")
    ap.add_argument("--max-mods", type=int, default=2)
    ap.add_argument("--sev-lo", type=float, default=0.7)
    ap.add_argument("--sev-hi", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    if args.phase in ("build", "all"):
        rc = build_phase(args)
        if rc != 0:
            return rc
    if args.phase in ("extract", "all"):
        rc = extract_phase(args)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    # Skip interpreter finalizers: the HF/pyarrow parquet streaming generator can
    # core-dump at shutdown (intermittent PyGILState_Release), masking a successful
    # run behind a signal exit code. All outputs are written synchronously above, so
    # a hard exit here is safe and yields a clean exit code.
    os._exit(_rc)
