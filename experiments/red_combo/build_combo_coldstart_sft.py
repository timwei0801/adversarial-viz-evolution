"""Step D.0 — generate the Red combo-mode cold-start SFT dataset.

Red's combo policy must emit the NEW structured schema
``{"attacks":[{"misleader_type","severity"}], ...}`` from epoch 0. We synthesise
(prompt -> combo-JSON) SFT pairs directly from the Step A+B+C machinery:

  pool.sample_table() -> build_baseline_chart -> pick valid usable manipulators
  for that chart type -> RedComboPipeline confirms they APPLY (gate) -> emit the
  assistant JSON describing exactly the applied attacks.

Keeping only records whose chosen attacks actually applied means the cold-start
teaches Red to WORK WITH the applicability gate, not fight it. The user/rollout
prompt is built by the SAME ``build_combo_user_message`` + ``COMBO_SYSTEM_PROMPT``
the worker uses at rollout time (Bug-I parity: regenerate this file after any
prompt edit).

CPU-only. No GPU, no training.

Run:
  /mnt/nfs/maokao_3/miniconda3/envs/adviz/bin/python \
      experiments/red_combo/build_combo_coldstart_sft.py [--n 2500] [--out data/red_combo_coldstart_sft.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.red_agent.combo_pipeline import (  # noqa: E402
    RedComboPipeline,
    usable_manipulators_for,
)
from src.data.baseline_chart import build_baseline_chart  # noqa: E402
from src.data.data_pool import MisvizDataPool  # noqa: E402
from src.data.misleader_types import MisleaderType  # noqa: E402
# Import the EXACT prompt builders the worker uses at rollout (parity).
from src.training.lora_subprocess_worker_grpo_red import (  # noqa: E402
    COMBO_SYSTEM_PROMPT,
    build_combo_user_message,
)

_INTENTS = [
    "Exaggerate the apparent difference between categories.",
    "Make a flat trend look dramatic.",
    "Hide unfavourable data points from the reader.",
    "Frame the chart to push a predetermined conclusion.",
    "Distort the visual encoding so labels and geometry disagree.",
]
_NOVELTY = [
    "Combines axis and framing tricks for compounding effect.",
    "Targets this chart type's specific weak spot.",
    "Subtle enough to evade a casual reader.",
    "Stacks two complementary distortions.",
]


def _data_stats_for(df, y_field):
    """Minimal {y_field: {min,max,mean,std}} matching the trainer prompt format."""
    if not y_field or y_field not in df.columns:
        return {}
    import pandas as pd

    col = df[y_field].dropna()
    if col.empty or not pd.api.types.is_numeric_dtype(col):
        return {}
    col = col.astype(float)
    std = float(col.std()) if len(col) > 1 else 0.0
    return {
        y_field: {
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
            "mean": round(float(col.mean()), 4),
            "std": round(std, 4),
        }
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2500, help="target number of SFT records")
    ap.add_argument("--out", type=str, default="data/red_combo_coldstart_sft.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-attacks", type=int, default=2, help="max techniques per record")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pool = MisvizDataPool(clean_only=True)
    pool.load_index()
    if not pool.index:
        print("pool index empty — run build_and_audit_data_pool.py first", file=sys.stderr)
        return 2

    chart_types = ["bar", "line", "scatter", "pie"]
    pipe = RedComboPipeline(use_oracle=False)
    records = []
    coverage = Counter()
    by_ct = Counter()
    attempts = 0
    max_attempts = args.n * 6

    while len(records) < args.n and attempts < max_attempts:
        attempts += 1
        ct = chart_types[len(records) % len(chart_types)]  # round-robin balance
        try:
            df, meta = pool.sample_table(chart_type=ct, seed=rng.randint(0, 10**9))
        except Exception:
            continue
        baseline = build_baseline_chart(df, meta.chart_type)
        usable = usable_manipulators_for(meta.chart_type)
        if not usable:
            continue
        k = rng.randint(1, min(args.max_attacks, len(usable)))
        chosen = rng.sample(usable, k)
        specs = [
            (MisleaderType(t), round(rng.uniform(0.4, 0.9), 2)) for t in chosen
        ]
        result = pipe.generate(baseline, df, specs)
        if not result.applied:
            continue  # gate rejected everything — skip (don't teach invalid combos)

        # Build the SFT chat record (prompt parity with the worker rollout).
        prompt_meta = {
            "baseline_config_dict": baseline.to_dict(),
            "n_data_points": int(len(df)),
            "data_stats": _data_stats_for(df, baseline.y_field),
            "usable_manipulators": usable,
            "red_action_space": "combo",
        }
        assistant = {
            "attacks": [
                {"misleader_type": a.misleader_type,
                 "severity": round(float(a.severity_requested), 2)}
                for a in result.applied
            ],
            "intended_deception": rng.choice(_INTENTS),
            "novelty_claim": rng.choice(_NOVELTY),
        }
        records.append({
            "messages": [
                {"role": "system", "content": COMBO_SYSTEM_PROMPT},
                {"role": "user", "content": build_combo_user_message(prompt_meta)},
                {"role": "assistant", "content": json.dumps(assistant)},
            ]
        })
        for a in result.applied:
            coverage[(a.misleader_type, meta.chart_type)] += 1
        by_ct[meta.chart_type] += 1

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    print(f"wrote {len(records)} records to {out_path} (attempts={attempts})")
    print("\n== records by chart type ==")
    for ct, n in by_ct.most_common():
        print(f"  {ct:9s} {n}")
    print("\n== (misleader, chart_type) coverage ==")
    for (mt, ct), n in sorted(coverage.items()):
        print(f"  {mt:24s} {ct:9s} {n}")
    n_cells = len(coverage)
    print(f"\n{n_cells} distinct (type,chart_type) cells covered")
    return 0 if len(records) >= min(args.n, 100) else 1


if __name__ == "__main__":
    raise SystemExit(main())
