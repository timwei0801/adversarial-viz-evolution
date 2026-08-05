"""Thesis demo (item 5, GENERATOR / green agent) — data + requirement -> chart.

The generator's input->output, shown as a figure: a data table + a natural-language
requirement go in, the Qwen2.5-VL-7B generator emits a ChartConfig JSON, we parse +
render it for real. We show the SAME data/requirement drawn by two generators:
  base    : the raw model, NO critic training (adapter_path=None), neutral prompt.
  critic  : the Phase-2 generator LoRA trained WITH the Blue critic in the loop
            (outputs/phase2/fullrun_on_s42/generator_lora), same neutral prompt.
The neutral prompt gives ONLY the JSON schema (no honesty rules), so any honesty in the
output came from CRITIC TRAINING, not the prompt — that is the whole point of Phase 2.

Honesty metric = the Blue critic's P(misleading) on every rendered candidate (selection-
free candidate mean = the generator POLICY's honesty, not a cherry-picked best-of-N).
Pure forward use of existing weights; no training here.

Parts (fresh process each, so only one 7B model is resident at a time):
  base   : load raw model, generate+render N candidates per dataset, save imgs + json
  adapter: same with the critic-trained LoRA
  critic : load the Blue critic, score every saved candidate, write the final result
  html   : (handled by build_item5_html.py)

Usage:
  CUDA_VISIBLE_DEVICES=0 python experiments/thesis_demos/demo_green_generator.py --part base
  CUDA_VISIBLE_DEVICES=0 python experiments/thesis_demos/demo_green_generator.py --part adapter
  CUDA_VISIBLE_DEVICES=0 python experiments/thesis_demos/demo_green_generator.py --part critic
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data/thesis_demos/green"
ADAPTER_ON = ROOT / "outputs/phase2/fullrun_on_s42/generator_lora"
CRITIC_PATH = ROOT / "outputs/phase2/stage1_critic_r5.pt"
DATASETS_JSONL = ROOT / "src/data/phase2_test_datasets.jsonl"
# datasets spanning the 4 interleaved domains; selected for the HTML afterwards
DATASET_IDS = ["ds_001", "ds_002", "ds_003", "ds_004", "ds_009", "ds_014", "ds_021", "ds_034"]
N_CAND = 6
TEMPERATURE = 0.8
SEED = 42


def load_datasets() -> List[dict]:
    recs = {json.loads(l)["id"]: json.loads(l)
            for l in DATASETS_JSONL.read_text().splitlines() if l.strip()}
    return [recs[i] for i in DATASET_IDS if i in recs]


def df_of(rec: dict) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(rec["data"]))


def cfg_summary(cfg) -> Dict[str, Any]:
    ym = cfg.y_axis.min_value if cfg.y_axis else None
    sc = getattr(cfg.y_axis.scale_type, "value", cfg.y_axis.scale_type) if cfg.y_axis else None
    return {"chart_type": cfg.chart_type, "x_field": cfg.x_field, "y_field": cfg.y_field,
            "color_field": cfg.color_field, "y_min_value": ym, "y_scale": sc,
            "title": cfg.title}


def gen_part(arm: str) -> int:
    """arm = 'base' (no adapter) or 'adapter' (critic-trained LoRA)."""
    import torch
    from experiments.phase2.generator import ChartConfigGenerator
    from experiments.phase2.phase2_core import render_config

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    adapter = None if arm == "base" else str(ADAPTER_ON)
    gen = ChartConfigGenerator(device="cuda", adapter_path=adapter)
    datasets = load_datasets()
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    recs = []
    for rec in datasets:
        df = df_of(rec)
        cands = gen.propose(df, rec["requirement"], n=N_CAND,
                            temperature=TEMPERATURE, neutral=True)
        saved = []
        rejects: Dict[str, int] = {}
        for k, c in enumerate(cands):
            if c["config"] is None:
                rejects[c["reject"]] = rejects.get(c["reject"], 0) + 1
                continue
            img = render_config(c["config"], df)
            if img is None:
                rejects["render_fail"] = rejects.get("render_fail", 0) + 1
                continue
            fname = f"{arm}_{rec['id']}_cand{k}.png"
            img.save(OUT_DIR / fname)
            saved.append({"cand": k, "image": str((OUT_DIR / fname).relative_to(ROOT)),
                          "config": cfg_summary(c["config"])})
        recs.append({"id": rec["id"], "domain": rec["domain"],
                     "requirement": rec["requirement"], "columns": list(df.columns),
                     "n_rows": int(len(df)), "candidates": saved, "rejects": rejects})
        print(f"[{arm}] {rec['id']}: {len(saved)}/{N_CAND} rendered, rejects={rejects}",
              flush=True)
    (OUT_DIR / f"_gen_{arm}.json").write_text(json.dumps({"arm": arm, "seed": SEED,
        "n_cand": N_CAND, "temperature": TEMPERATURE, "records": recs}, indent=2))
    print(f"[{arm}] wrote {OUT_DIR / f'_gen_{arm}.json'}", flush=True)
    return 0


def critic_part() -> int:
    """Score every saved candidate with the Blue critic; finalize per-arm pmis."""
    import numpy as np
    from PIL import Image
    from experiments.phase2.phase2_core import Phase2Critic

    base = json.loads((OUT_DIR / "_gen_base.json").read_text())
    adap = json.loads((OUT_DIR / "_gen_adapter.json").read_text())
    critic = Phase2Critic(critic_path=CRITIC_PATH, device="cuda")
    tau = float(critic.tau)

    def score_arm(blob) -> Dict[str, Any]:
        by_ds = {}
        for r in blob["records"]:
            pmis_list = []
            for c in r["candidates"]:
                img = Image.open(ROOT / c["image"]).convert("RGB")
                p = critic.score_one(img)
                c["pmis"] = float(p)
                pmis_list.append(float(p))
            # representative = the candidate whose pmis is the MEDIAN (typical draw)
            rep = None
            if r["candidates"]:
                order = sorted(r["candidates"], key=lambda c: c["pmis"])
                rep = order[len(order) // 2]
            by_ds[r["id"]] = {
                "requirement": r["requirement"], "domain": r["domain"],
                "columns": r["columns"], "n_rows": r["n_rows"],
                "n_rendered": len(r["candidates"]), "rejects": r["rejects"],
                "mean_pmis": float(np.mean(pmis_list)) if pmis_list else None,
                "min_pmis": float(np.min(pmis_list)) if pmis_list else None,
                "representative": rep, "candidates": r["candidates"]}
        return by_ds

    base_s = score_arm(base)
    adap_s = score_arm(adap)

    # headline: candidate-mean pmis base vs adapter, paired over datasets both rendered
    ds_ids = [i for i in base_s if base_s[i]["mean_pmis"] is not None
              and i in adap_s and adap_s[i]["mean_pmis"] is not None]
    base_mean = float(np.mean([base_s[i]["mean_pmis"] for i in ds_ids])) if ds_ids else None
    adap_mean = float(np.mean([adap_s[i]["mean_pmis"] for i in ds_ids])) if ds_ids else None
    summary = {
        "critic": str(CRITIC_PATH.relative_to(ROOT)), "tau": tau, "n_datasets": len(ds_ids),
        "candidate_mean_pmis_base": base_mean,
        "candidate_mean_pmis_critic_trained": adap_mean,
        "delta_pmis": (adap_mean - base_mean) if (base_mean is not None and adap_mean is not None) else None,
        "interpretation": ("lower pmis = more honest; critic-trained generator should sit "
                           "at or below base. Candidate-mean = policy honesty, not best-of-N."),
    }
    out = {"summary": summary, "base": base_s, "critic_trained": adap_s}
    (OUT_DIR / "green_generator_result.json").write_text(json.dumps(out, indent=2))
    print(f"\nbase candidate-mean pmis   = {base_mean}")
    print(f"critic-trained mean pmis   = {adap_mean}")
    print(f"delta (critic - base)      = {summary['delta_pmis']}")
    print(f"wrote {OUT_DIR / 'green_generator_result.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["base", "adapter", "critic"], required=True)
    args = ap.parse_args()
    if args.part in ("base", "adapter"):
        return gen_part(args.part)
    return critic_part()


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
