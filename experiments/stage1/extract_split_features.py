"""Stage 1 — leakage-safe split + frozen-base feature extraction for the scaled
complex adversarial-pair set.

Reads the big manifest produced by `diag_complex_layout.py --phase build` (records
carry an explicit `table_id`), splits the UNIQUE underlying ChartGen tables into
train/val/test, and extracts FROZEN-base VLM features per split — recipe byte-mirror
of `extract_real_features.py` (masked-mean of hidden_states[-1] under bf16 autocast,
asserts 0 LoRA params).

WHY split by table_id and not by sample
---------------------------------------
Each ChartGen table yields exactly ONE pair: a HONEST (neg) and a RED-ATTACKED (pos)
render of the SAME chart. If the honest half landed in train and the misleading half
in test, the head could memorise the chart's pixels and the complex-test AUC would be
spuriously inflated. Splitting on `table_id` keeps both halves of a chart on the same
side of the split, so train and test share NO underlying chart. (NB `table_id` contains
underscores, e.g. '12321_07', so it MUST be carried explicitly — it cannot be parsed
back out of the sample id.)

Outputs
-------
  data/stage1/complex_pairs_{train,val,test}.pt   (features + labels + table_id + meta)
  data/stage1/split_audit.json                    (table_id -> split map + per-split stats)

Usage
-----
  CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    python experiments/stage1/extract_split_features.py \
      --manifest data/stage1/complex_all_manifest.json --out-dir data/stage1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit"
USER_MSG = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Describe this chart."}]}]


def split_tables(records: List[dict], seed: int, frac_train: float,
                 frac_val: float) -> Dict[str, str]:
    """Deterministically assign each UNIQUE table_id to a split. Both records
    (neg+pos) of a table inherit the same split -> no chart crosses train/test."""
    tids = sorted({r["table_id"] for r in records})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tids))
    n = len(tids)
    n_tr = int(round(n * frac_train))
    n_va = int(round(n * frac_val))
    assign: Dict[str, str] = {}
    for rank, idx in enumerate(perm):
        if rank < n_tr:
            split = "train"
        elif rank < n_tr + n_va:
            split = "val"
        else:
            split = "test"
        assign[tids[idx]] = split
    return assign


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/stage1/complex_all_manifest.json")
    ap.add_argument("--out-dir", default="data/stage1")
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--frac-train", type=float, default=0.70)
    ap.add_argument("--frac-val", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blob = json.loads(Path(args.manifest).read_text())
    records = blob["records"]
    audit_in = blob.get("audit", {})
    n_pos = sum(r["is_misleading"] for r in records)
    print(f"[manifest] {len(records)} samples | pos={n_pos} neg={len(records)-n_pos} | "
          f"build pairs={audit_in.get('n_pairs')}", flush=True)

    # --- integrity: each table_id must host exactly one neg + one pos ---
    by_tid = defaultdict(list)
    for r in records:
        by_tid[r["table_id"]].append(r)
    bad = {t: [x["is_misleading"] for x in rs] for t, rs in by_tid.items()
           if sorted(x["is_misleading"] for x in rs) != [False, True]}
    if bad:
        print(f"WARNING: {len(bad)} table_id(s) are not a clean neg/pos pair "
              f"(e.g. {list(bad.items())[:3]}); they are kept but flagged.", flush=True)

    assign = split_tables(records, args.split_seed, args.frac_train, args.frac_val)
    # leakage assertion: no table_id maps to more than one split (by construction,
    # but assert anyway so a future refactor can't silently break it).
    assert len({(t, s) for t, s in assign.items()}) == len(assign), "table->split not a function"
    for r in records:
        r["split"] = assign[r["table_id"]]

    split_recs = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    # hard cross-split leakage check on the actual record partitions
    tid_sets = {s: {r["table_id"] for r in rs} for s, rs in split_recs.items()}
    assert not (tid_sets["train"] & tid_sets["test"]), "LEAK: table in train AND test"
    assert not (tid_sets["train"] & tid_sets["val"]), "LEAK: table in train AND val"
    assert not (tid_sets["val"] & tid_sets["test"]), "LEAK: table in val AND test"
    for s in ("train", "val", "test"):
        rs = split_recs[s]
        npos = sum(r["is_misleading"] for r in rs)
        fam = Counter(r["chart_type"] for r in rs)
        print(f"[split {s:5s}] tables={len(tid_sets[s])} samples={len(rs)} "
              f"pos={npos} neg={len(rs)-npos} fam={dict(fam)}", flush=True)

    # ----------------------------------------------------------------- model
    from unsloth import FastVisionModel
    from PIL import Image
    print(f"\n[model] loading FROZEN base {MODEL} (4-bit)", flush=True)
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

    def extract(recs: List[dict], split: str, out: Path):
        n_pos_s = sum(r["is_misleading"] for r in recs)
        print(f"\n[{split}] {len(recs)} images | pos={n_pos_s} neg={len(recs)-n_pos_s}", flush=True)
        feats, kept, n_err = [], [], 0
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(recs), args.batch_size):
                batch = recs[i:i + args.batch_size]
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
                if (i // args.batch_size) % 50 == 0:
                    print(f"  {len(kept)}/{len(recs)} ({time.time()-t0:.0f}s) err={n_err}",
                          flush=True)
        features = torch.cat(feats, 0)
        kp = sum(r["is_misleading"] for r in kept)
        torch.save({
            "features": features,
            "sample_ids": [r["sid"] for r in kept],
            "gt_types": [r["gt_types"] for r in kept],
            "is_misleading": [bool(r["is_misleading"]) for r in kept],
            "chart_type": [r["chart_type"] for r in kept],
            "n_series": [r["n_series"] for r in kept],
            "table_id": [r["table_id"] for r in kept],
            "hidden_dim": int(features.shape[-1]), "split": split,
            "adapter": "", "recipe": "frozen_base_masked_mean_autocast",
            "n_err": n_err,
        }, out)
        print(f"[{split}] saved {tuple(features.shape)} pos={kp} "
              f"neg={features.shape[0]-kp} err={n_err} -> {out} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        if n_err:
            print(f"WARNING: {n_err} image(s) failed in {split}; set no longer exactly "
                  f"1:1 paired. Cite pos={kp} neg={features.shape[0]-kp}.", flush=True)
        return {"split": split, "n_samples": int(features.shape[0]), "n_pos": int(kp),
                "n_neg": int(features.shape[0] - kp), "n_err": n_err,
                "n_tables": len({r["table_id"] for r in kept})}

    stats = {}
    for s in ("train", "val", "test"):
        stats[s] = extract(split_recs[s], s, out_dir / f"complex_pairs_{s}.pt")

    audit = {
        "manifest": str(args.manifest),
        "split_seed": args.split_seed,
        "frac_train": args.frac_train, "frac_val": args.frac_val,
        "n_tables_total": len(tid_sets["train"] | tid_sets["val"] | tid_sets["test"]),
        "split_stats": stats,
        "leakage_check": "PASS (table_id disjoint across train/val/test, asserted)",
        "table_split_map": assign,
        "build_audit": audit_in,
        "recipe": "frozen_base_masked_mean_autocast (mirror extract_real_features.py)",
    }
    (out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(f"\nwrote {out_dir/'split_audit.json'}", flush=True)
    print("================ STAGE-1 EXTRACT DONE ================", flush=True)
    for s in ("train", "val", "test"):
        st = stats[s]
        print(f"  {s:5s}: {st['n_samples']} samples ({st['n_tables']} tables) "
              f"pos={st['n_pos']} neg={st['n_neg']}", flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
