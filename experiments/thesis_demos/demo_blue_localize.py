"""Thesis demo (item 5, BLUE agent) — single image -> verdict + type + confidence.

The Blue critic's input->output, shown as a figure: one chart image goes in, and the
critic returns (a) P(misleading) and a flagged/honest verdict at its deployed threshold
tau, and (b) the single highest-scoring misleader TYPE among the 28-class head + that
class's confidence. Pure forward use of the DEPLOYED critic (stage1_critic_r5.pt,
frozen Qwen2.5-VL-7B encoder + 9-head ensemble); no training, no weight change, no API.

HONEST FRAMING (per handoff): the per-type "說明文字" is a TEMPLATE — "偵測到 <type>
(信心 <conf>)". A genuine natural-language explanation is the explanation layer = Future
Work. The validated strength of this critic is the BINARY pmis signal; fine-grained
28-type localization is weaker (documented per-type limitation), so we report the
predicted type AND the ground-truth type side by side and never hide a mismatch.

Curated, NON-cherry-picked set: honest + misleading examples with KNOWN ground truth,
drawn from (1) the Red-agent severity demo (exact attack type) and (2) the complex
multi-series honest/misleading pairs (data/idea3/complex_layout_manifest.json).

Usage:
  CUDA_VISIBLE_DEVICES=1 python experiments/thesis_demos/demo_blue_localize.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CRITIC_PATH = ROOT / "outputs/phase2/stage1_critic_r5.pt"
RED_RESULT = ROOT / "data/thesis_demos/red/red_severity_result.json"
COMPLEX_MANIFEST = ROOT / "data/idea3/complex_layout_manifest.json"
RESULT = ROOT / "data/thesis_demos/blue/blue_localize_result.json"


def curate() -> List[Dict[str, Any]]:
    """Build the demo image list with ground truth. Honest + misleading, known GT."""
    items: List[Dict[str, Any]] = []

    # (1) Red-agent demo: clean (honest) + strongest attacked (sev 0.9) per manipulator.
    if RED_RESULT.exists():
        red = json.loads(RED_RESULT.read_text())
        for d in red["demos"]:
            items.append({"image": str(ROOT / d["clean_image"]), "source": "red_demo",
                          "chart_type": d["chart_type"], "is_misleading": False,
                          "gt_types": [], "note": f"{d['zh']} 的乾淨版"})
            strong = max(d["rungs"], key=lambda r: r["severity_requested"])
            items.append({"image": str(ROOT / strong["image"]), "source": "red_demo",
                          "chart_type": d["chart_type"], "is_misleading": True,
                          "gt_types": strong["labels"],
                          "note": f"{d['zh']} severity {strong['severity_requested']}"})

    # (2) Complex multi-series pairs: pick up to N_PER_FAM honest+misleading pairs per
    # family (line/bar/scatter), spread across DIFFERENT attack types for variety.
    N_PER_FAM = 3
    if COMPLEX_MANIFEST.exists():
        recs = json.loads(COMPLEX_MANIFEST.read_text())["records"]
        by_sid = {r["sid"]: r for r in recs}
        per_fam: Dict[str, int] = {}
        seen_type_fam = set()
        for r in recs:
            fam = r["chart_type"]
            if not (r["is_misleading"] and len(r["gt_types"]) == 1):
                continue
            t = r["gt_types"][0]
            if per_fam.get(fam, 0) >= N_PER_FAM:
                continue
            # prefer a NEW attack type within the family for variety
            if (fam, t) in seen_type_fam and per_fam.get(fam, 0) >= 1:
                continue
            neg_sid = r["sid"].replace("_pos", "_neg")
            if neg_sid not in by_sid:
                continue
            seen_type_fam.add((fam, t))
            per_fam[fam] = per_fam.get(fam, 0) + 1
            items.append({"image": by_sid[neg_sid]["image"], "source": "complex_layout",
                          "chart_type": fam, "is_misleading": False, "gt_types": [],
                          "note": f"複雜多序列 {fam} 誠實版 ({r['n_series']} 序列)"})
            items.append({"image": r["image"], "source": "complex_layout",
                          "chart_type": fam, "is_misleading": True, "gt_types": r["gt_types"],
                          "note": f"複雜多序列 {fam} 誤導版 ({r['n_series']} 序列, {t})"})
    return items


def ensemble_type_vector(critic, image) -> np.ndarray:
    """28-dim per-type score = aggregate over the 9 heads (same agg as the critic's
    deployed pmis) of each head's per-type sigmoid. argmax = predicted misleader type."""
    torch = critic.torch
    feats = critic._feature([image])  # (1, hidden)
    per_head = []
    with torch.no_grad():
        for head in critic.heads:
            per_head.append(torch.sigmoid(head.forward_logits(feats))[0].cpu().numpy())
    stack = np.stack(per_head, axis=0)  # (H, 28)
    agg = critic.agg
    if agg == "min":
        return stack.min(axis=0)
    if isinstance(agg, str) and agg.startswith("q"):
        return np.percentile(stack, float(agg[1:]), axis=0)
    return stack.mean(axis=0)


def main() -> int:
    from PIL import Image
    from experiments.phase2.phase2_core import Phase2Critic
    from src.agents.blue_agent.classifier_head import MisleaderClassifierHead

    type_names = MisleaderClassifierHead.TYPE_NAMES
    items = curate()
    print(f"[curate] {len(items)} images "
          f"({sum(not i['is_misleading'] for i in items)} honest / "
          f"{sum(i['is_misleading'] for i in items)} misleading)", flush=True)

    critic = Phase2Critic(critic_path=CRITIC_PATH, device="cuda")
    tau = critic.tau

    out = []
    print(f"\n{'source':14s} {'chart':8s} {'GT':10s} {'pmis':>6s} {'verdict':9s} "
          f"{'pred_type':24s} {'conf':>5s} ok")
    n_correct = 0
    for it in items:
        try:
            img = Image.open(it["image"]).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP {it['image']}: {e}")
            continue
        pmis = critic.score_one(img)
        vec = ensemble_type_vector(critic, img)
        order = np.argsort(vec)[::-1]
        top3 = [{"type": type_names[i], "conf": float(vec[i])} for i in order[:3]]
        pred_type = type_names[int(order[0])]
        verdict_mis = pmis >= tau
        correct = (verdict_mis == it["is_misleading"])
        n_correct += int(correct)
        type_hit = (pred_type in it["gt_types"]) if it["is_misleading"] else None
        out.append({**it, "pmis": float(pmis), "verdict_misleading": bool(verdict_mis),
                    "tau": float(tau), "pred_type": pred_type,
                    "pred_conf": float(vec[int(order[0])]), "top3": top3,
                    "binary_correct": bool(correct), "type_hit": type_hit})
        gt = ",".join(it["gt_types"]) if it["is_misleading"] else "honest"
        print(f"{it['source']:14s} {it['chart_type']:8s} {gt[:10]:10s} {pmis:6.3f} "
              f"{'MISLEAD' if verdict_mis else 'honest':9s} {pred_type[:24]:24s} "
              f"{top3[0]['conf']:5.2f} {'✓' if correct else '✗'}")

    n = len(out)
    n_mis = sum(o["is_misleading"] for o in out)
    n_type_hit = sum(1 for o in out if o.get("type_hit"))
    summary = {
        "critic": str(CRITIC_PATH.relative_to(ROOT)), "tau": float(tau),
        "agg": critic.agg, "n_images": n,
        "binary_accuracy": n_correct / n if n else 0.0,
        "n_honest": n - n_mis, "n_misleading": n_mis,
        "type_localization_hits": n_type_hit, "type_localization_total": n_mis,
        "note": ("pmis (binary) is the validated signal; 28-type top-1 is a best-guess "
                 "template, natural-language explanation = Future Work"),
    }
    RESULT.write_text(json.dumps({"summary": summary, "items": out}, indent=2))
    print(f"\nbinary acc {summary['binary_accuracy']:.3f} ({n_correct}/{n}) | "
          f"type top-1 hits {n_type_hit}/{n_mis} | tau={tau:.3f} agg={critic.agg}")
    print(f"wrote {RESULT}")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_rc)
