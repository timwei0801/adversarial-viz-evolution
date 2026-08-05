"""Collect Claude-Code SUB-AGENT verdicts into a standard judge_*.json.

Why
---
The Max-plan route runs the external judge as Claude Code SUB-AGENTS (not API calls),
so there is no Python caller writing judge_<model>.json. Each sub-agent looks at a
batch of chart images and returns a small JSON array of verdicts. This tool merges
those arrays into the SAME schema the API path produces, so `demo_external_baseline.py
--part report` can build the four-way table (blue / opus / sonnet / llava) unchanged.

Sub-agent verdict item (what each agent must return, per image):
  {"sid": "...", "pred_misleading": true/false, "confidence": 0.0-1.0,
   "reason": "one short sentence"}

This tool joins those to the manifest (for group / is_misleading / gt) and computes
mis_score = confidence if misleading else 1-confidence (verdict-aligned, for AUC).

Usage
-----
  # one or more files, each a JSON array of verdict items from the sub-agents:
  python experiments/thesis_demos/agent_judge_collect.py \
      --judge opus --verdicts batch1.json batch2.json ...

  # or a single combined file:
  python experiments/thesis_demos/agent_judge_collect.py --judge opus --verdicts all.json

Then:
  python experiments/thesis_demos/demo_external_baseline.py --part report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/thesis_demos/external"
MANIFEST = OUT / "manifest.json"


def _load_verdicts(paths: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in paths:
        blob = json.loads(Path(p).read_text())
        # accept either a bare array, or {"verdicts": [...]} / {"preds": [...]}
        if isinstance(blob, dict):
            blob = blob.get("verdicts") or blob.get("preds") or blob.get("items") or []
        out.extend(blob)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True,
                    help="output tag, e.g. opus / claude / llava (-> judge_<tag>.json)")
    ap.add_argument("--model", default=None, help="model id to record (else = judge tag)")
    ap.add_argument("--verdicts", nargs="+", required=True,
                    help="one or more JSON files of sub-agent verdict arrays")
    args = ap.parse_args()

    man = {it["sid"]: it for it in json.loads(MANIFEST.read_text())["items"]}
    verdicts = _load_verdicts(args.verdicts)

    preds: List[Dict[str, Any]] = []
    seen = set()
    n_unknown = 0
    for v in verdicts:
        sid = v.get("sid")
        if sid not in man:
            n_unknown += 1
            continue
        if sid in seen:        # de-dup if batches overlap; first verdict wins
            continue
        seen.add(sid)
        it = man[sid]
        mis = v.get("pred_misleading")
        if isinstance(mis, str):
            mis = mis.strip().lower() in ("true", "yes", "misleading", "1")
        conf = v.get("confidence")
        conf = float(conf) if conf is not None else (0.85 if mis else 0.15)
        # The sub-agent prompt defines `confidence` as "how misleading the chart is"
        # (P_mis in [0,1]) directly — NOT "confidence in the yes/no verdict". So the
        # misleadingness score IS the confidence; do not flip it on negative verdicts
        # (flipping inverts honest charts' low scores to high and wrecks AUC).
        mscore = conf
        preds.append({"sid": sid, "group": it["group"],
                      "is_misleading": bool(it["is_misleading"]),
                      "pred_misleading": bool(mis), "confidence": conf,
                      "mis_score": mscore, "reason": v.get("reason"),
                      "raw": v.get("raw") or json.dumps(v, ensure_ascii=False)[:400]})

    missing = [s for s in man if s not in seen]
    out_path = OUT / f"judge_{args.judge}.json"
    out_path.write_text(json.dumps(
        {"judge": args.judge, "model": args.model or args.judge, "preds": preds},
        ensure_ascii=False, indent=2))
    print(f"[collect] {len(preds)} verdicts -> {out_path}")
    if n_unknown:
        print(f"[collect] WARNING {n_unknown} verdicts had sid not in manifest (skipped)")
    if missing:
        print(f"[collect] WARNING {len(missing)} manifest images have NO verdict yet:")
        for s in missing[:10]:
            print(f"            {s}")
        if len(missing) > 10:
            print(f"            ... +{len(missing)-10} more")
    else:
        print(f"[collect] all {len(man)} manifest images covered ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
