"""Build Blue SFT cold-start dataset from Misviz-synth labeled data.

Tier 3.2 (2026-05-26): Blue has never seen ground-truth Misviz labels.
This script samples balanced records from misviz_synth train_small split
and emits a JSONL in the same format as Active Attacks SFT — so the
existing `LoRAFinetuner.coldstart_finetune` infrastructure can ingest it.

Usage:
    python experiments/build_blue_misviz_sft.py \
        --output data/blue_misviz_synth_sft_v1.jsonl \
        --n-misleading 1500 \
        --n-valid 1500
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP
from src.training.lora_subprocess_worker_grpo_blue import (
    BLUE_SYSTEM_PROMPT,
    BLUE_USER_PROMPT,
)


MISVIZ_ROOT = PROJECT_ROOT / "data" / "external" / "Misviz" / "extracted"
MISVIZ_MANIFEST = MISVIZ_ROOT / "data" / "misviz_synth" / "misviz_synth.json"


def load_records(split: str) -> list:
    with open(MISVIZ_MANIFEST) as f:
        all_records = json.load(f)
    return [r for r in all_records if r.get("split") == split]


def build_record(misviz_record: dict) -> dict | None:
    """Convert a Misviz-synth record to Blue SFT format. None on failure."""
    image_rel = misviz_record.get("image_path", "")
    image_abs = MISVIZ_ROOT / image_rel
    if not image_abs.exists():
        return None

    raw_ml = misviz_record.get("misleader") or []
    mapped: list[str] = []
    for ms in raw_ml:
        mt = EXTERNAL_MISLEADER_MAP.get(ms)
        if mt is not None:
            mapped.append(mt.value)

    is_misleading = bool(raw_ml)
    if is_misleading and not mapped:
        # GT has misleader but none mapped — skip (can't supervise label)
        return None

    confidence = 0.9 if is_misleading else 0.1
    if is_misleading:
        explanation = f"Chart exhibits {', '.join(sorted(set(mapped)))}."
    else:
        explanation = "Chart shows no misleading design patterns."

    target = {
        "is_misleading": is_misleading,
        "confidence": confidence,
        "main_issues": sorted(set(mapped)),
        "explanation": explanation,
    }

    return {
        "messages": [
            {"role": "system", "content": BLUE_SYSTEM_PROMPT},
            {"role": "user", "content": BLUE_USER_PROMPT},
            {"role": "assistant", "content": json.dumps(target)},
        ],
        "chart_image_path": str(image_abs.resolve()),
    }


def sample_balanced(records: list, n_misleading: int, n_valid: int, seed: int = 42) -> list:
    """Sample balanced records: n_misleading total (stratified by type) + n_valid."""
    rng = random.Random(seed)

    valid_records = [r for r in records if not (r.get("misleader") or [])]
    misleading_records = [r for r in records if (r.get("misleader") or [])]

    # Stratify misleading by first misleader type
    by_type: dict[str, list] = defaultdict(list)
    for r in misleading_records:
        ml = r.get("misleader") or []
        if ml:
            by_type[ml[0]].append(r)

    # Per-type quota
    n_types = len(by_type)
    per_type = max(1, n_misleading // n_types)
    sampled_mis: list = []
    for t, recs in sorted(by_type.items()):
        rng.shuffle(recs)
        take = min(per_type, len(recs))
        sampled_mis.extend(recs[:take])

    # If under-quota, top up from remaining
    if len(sampled_mis) < n_misleading:
        remaining = [r for r in misleading_records if r not in sampled_mis]
        rng.shuffle(remaining)
        sampled_mis.extend(remaining[: n_misleading - len(sampled_mis)])

    # If over, trim
    sampled_mis = sampled_mis[:n_misleading]

    # Valid
    rng.shuffle(valid_records)
    sampled_valid = valid_records[: min(n_valid, len(valid_records))]

    out = sampled_mis + sampled_valid
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument(
        "--split", default="train_small", choices=("train_small", "train", "val", "dev")
    )
    ap.add_argument("--n-misleading", type=int, default=1500)
    ap.add_argument("--n-valid", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Loading Misviz-synth {args.split} split...")
    records = load_records(args.split)
    print(f"  {len(records)} records loaded")

    sampled = sample_balanced(
        records, n_misleading=args.n_misleading, n_valid=args.n_valid, seed=args.seed
    )
    print(f"  {len(sampled)} sampled (target {args.n_misleading} mis + {args.n_valid} valid)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    type_counts: Counter = Counter()
    skipped_no_image = 0
    skipped_no_map = 0
    with open(out_path, "w") as f:
        for r in sampled:
            sft = build_record(r)
            if sft is None:
                ml = r.get("misleader") or []
                if not ml:
                    skipped_no_image += 1
                else:
                    raw = ml[0]
                    if any(EXTERNAL_MISLEADER_MAP.get(m) is not None for m in ml):
                        skipped_no_image += 1
                    else:
                        skipped_no_map += 1
                continue
            f.write(json.dumps(sft) + "\n")
            n_written += 1
            # Track which labels we wrote
            target = json.loads(sft["messages"][-1]["content"])
            if target["main_issues"]:
                for t in target["main_issues"]:
                    type_counts[t] += 1
            else:
                type_counts["__valid__"] += 1

    print(f"  Wrote {n_written} records to {out_path}")
    print(f"  Skipped: {skipped_no_image} (missing image), {skipped_no_map} (unmapped misleader)")
    print()
    print("Label distribution in output:")
    for t, c in type_counts.most_common():
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
