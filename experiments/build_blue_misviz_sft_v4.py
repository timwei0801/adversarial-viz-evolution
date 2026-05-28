"""Build V25 Plan B SFT cold-start dataset from Misviz-synth labeled data.

Replaces v3's bimodal-confidence schema with a 28-dim continuous-score
schema. Key innovation: **30% of records are borderline cases** designed
to inject training signal in the [0.3, 0.6] score range — closing the
gap that locked v17-v24 LoRAs into bimodal confidence outputs.

Variant mix (all percentages of total dataset):
  35% standard misleading: target type ∈ U(0.7, 0.9), others ∈ U(0.0, 0.15)
  10% ambiguous misleading: target type ∈ U(0.4, 0.6), others ∈ U(0.05, 0.20)
  10% multi-misleader: 2-3 types each ∈ U(0.3, 0.55), others ∈ U(0.0, 0.15)
  35% standard clean: all types ∈ U(0.0, 0.12)
  10% near-miss clean: 1-2 types ∈ U(0.2, 0.4), rest ∈ U(0.0, 0.1)

Result: ~30% of records have at least one score in [0.2, 0.6] — the
"missing middle" of bimodal v3 SFT data.

Splits 50/50 misleading vs clean (50% mis + 10% multi + 10% ambig vs 35% clean + 10% near-miss; sums 65%/45% — rebalance via sampling).

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/build_blue_misviz_sft_v4.py \\
        --output data/blue_sft_v25_misviz.jsonl \\
        --n-records 2000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.v25_prompts import (
    TYPES_28,
    V25_USER_PROMPT,
    build_v25_assistant_target,
    build_v25_system_prompt,
)
from src.evaluation.benchmarks.base import EXTERNAL_MISLEADER_MAP

MISVIZ_ROOT = PROJECT_ROOT / "data/external/Misviz/extracted"
MANIFEST_PATH = (
    PROJECT_ROOT
    / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
)

# Variant probability distribution
VARIANT_WEIGHTS = {
    "std_misleading": 0.35,
    "ambig_misleading": 0.10,
    "multi_misleader": 0.10,
    "std_clean": 0.35,
    "near_miss_clean": 0.10,
}
assert abs(sum(VARIANT_WEIGHTS.values()) - 1.0) < 1e-6

# Score ranges per variant + position
SCORE_RANGES = {
    "std_misleading": {"target": (0.7, 0.9), "other": (0.0, 0.15)},
    "ambig_misleading": {"target": (0.4, 0.6), "other": (0.05, 0.20)},
    "multi_misleader": {"target_each": (0.30, 0.55), "other": (0.0, 0.15)},
    "std_clean": {"other": (0.0, 0.12)},
    "near_miss_clean": {"distractor": (0.20, 0.40), "other": (0.0, 0.10)},
}


def _map_misleaders(raw_misleaders: list[str]) -> list[str]:
    """Map raw misleader strings to MisleaderType enum values."""
    mapped: list[str] = []
    for raw in raw_misleaders:
        mt = EXTERNAL_MISLEADER_MAP.get(raw)
        if mt is not None:
            mapped.append(mt.value)
    return list(dict.fromkeys(mapped))  # dedup, preserve order


def _round(x: float) -> float:
    return round(x, 3)


def _build_scores_std_misleading(targets: list[str], rng: random.Random) -> dict[str, float]:
    scores = {}
    target_set = set(targets)
    for t in TYPES_28:
        if t in target_set:
            lo, hi = SCORE_RANGES["std_misleading"]["target"]
        else:
            lo, hi = SCORE_RANGES["std_misleading"]["other"]
        scores[t] = _round(rng.uniform(lo, hi))
    return scores


def _build_scores_ambig_misleading(targets: list[str], rng: random.Random) -> dict[str, float]:
    scores = {}
    target_set = set(targets)
    for t in TYPES_28:
        if t in target_set:
            lo, hi = SCORE_RANGES["ambig_misleading"]["target"]
        else:
            lo, hi = SCORE_RANGES["ambig_misleading"]["other"]
        scores[t] = _round(rng.uniform(lo, hi))
    return scores


def _build_scores_multi_misleader(
    targets: list[str], rng: random.Random
) -> tuple[dict[str, float], list[str]]:
    """Picks 2-3 "near miss" type IDs and gives them medium scores.

    For multi-misleader, we keep the GT target type(s) at medium-high (0.4-0.6)
    AND add 1-2 plausible distractor types at medium (0.3-0.5). This simulates
    "this chart has multiple potential issues" — the model has to learn to
    distribute confidence across types rather than collapse to one.
    """
    n_extra = rng.choice([1, 2])
    target_set = set(targets)
    candidates = [t for t in TYPES_28 if t not in target_set]
    distractors = rng.sample(candidates, n_extra)
    medium_set = target_set | set(distractors)
    scores = {}
    for t in TYPES_28:
        if t in medium_set:
            lo, hi = SCORE_RANGES["multi_misleader"]["target_each"]
        else:
            lo, hi = SCORE_RANGES["multi_misleader"]["other"]
        scores[t] = _round(rng.uniform(lo, hi))
    return scores, sorted(medium_set)


def _build_scores_std_clean(rng: random.Random) -> dict[str, float]:
    lo, hi = SCORE_RANGES["std_clean"]["other"]
    return {t: _round(rng.uniform(lo, hi)) for t in TYPES_28}


def _build_scores_near_miss_clean(
    rng: random.Random,
) -> tuple[dict[str, float], list[str]]:
    """Clean chart but 1-2 types get medium scores (simulating ambiguity)."""
    n_distractors = rng.choice([1, 2])
    distractors = rng.sample(TYPES_28, n_distractors)
    distractor_set = set(distractors)
    scores = {}
    for t in TYPES_28:
        if t in distractor_set:
            lo, hi = SCORE_RANGES["near_miss_clean"]["distractor"]
        else:
            lo, hi = SCORE_RANGES["near_miss_clean"]["other"]
        scores[t] = _round(rng.uniform(lo, hi))
    return scores, sorted(distractor_set)


def _make_explanation(variant: str, targets: list[str], distractors: list[str]) -> str:
    if variant == "std_misleading":
        ts = ", ".join(targets) if targets else "misleader"
        return f"Chart clearly exhibits {ts}."
    if variant == "ambig_misleading":
        ts = ", ".join(targets) if targets else "a misleading pattern"
        return f"Chart has a partially-present {ts} — moderately suspicious."
    if variant == "multi_misleader":
        ds = ", ".join(distractors) if distractors else "multiple issues"
        return f"Multiple potential issues co-occur: {ds}."
    if variant == "std_clean":
        return "Chart shows no misleading techniques."
    if variant == "near_miss_clean":
        ds = ", ".join(distractors) if distractors else "minor visual feature"
        return f"Chart is clean but {ds} could be misread; not actually misleading."
    return "Generic chart analysis."


def build_record(
    misviz_record: dict,
    variant: str,
    rng: random.Random,
) -> dict | None:
    """Build a single SFT record for one (chart, variant) pair."""
    image_rel = misviz_record.get("image_path", "")
    image_abs = MISVIZ_ROOT / image_rel
    if not image_abs.exists():
        return None

    raw_ml = misviz_record.get("misleader") or []
    mapped = _map_misleaders(raw_ml)
    is_misleading_gt = bool(raw_ml) and bool(mapped)

    # Variant must match GT (misleading vs clean)
    is_mis_variant = variant in {"std_misleading", "ambig_misleading", "multi_misleader"}
    if is_mis_variant != is_misleading_gt:
        return None  # caller will resample

    if variant == "std_misleading":
        scores = _build_scores_std_misleading(mapped, rng)
        explanation = _make_explanation(variant, mapped, [])
    elif variant == "ambig_misleading":
        scores = _build_scores_ambig_misleading(mapped, rng)
        explanation = _make_explanation(variant, mapped, [])
    elif variant == "multi_misleader":
        scores, all_medium = _build_scores_multi_misleader(mapped, rng)
        explanation = _make_explanation(variant, mapped, all_medium)
    elif variant == "std_clean":
        scores = _build_scores_std_clean(rng)
        explanation = _make_explanation(variant, [], [])
    elif variant == "near_miss_clean":
        scores, distractors = _build_scores_near_miss_clean(rng)
        explanation = _make_explanation(variant, [], distractors)
    else:
        return None

    target_str = build_v25_assistant_target(scores, explanation)
    return {
        "messages": [
            {"role": "system", "content": build_v25_system_prompt()},
            {"role": "user", "content": V25_USER_PROMPT},
            {"role": "assistant", "content": target_str},
        ],
        "chart_image_path": str(image_abs.resolve()),
        "_variant": variant,
        "_is_misleading_gt": is_misleading_gt,
        "_gt_types": mapped,
    }


def load_records(split: str = "train_small") -> list[dict]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    all_recs = json.loads(MANIFEST_PATH.read_text())
    if split == "train_small":
        train_recs = [r for r in all_recs if r.get("split") == "train"]
        # train_small is the first 5000 train records (matches v3 behavior)
        return train_recs[:5000]
    return [r for r in all_recs if r.get("split") == split]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--split", default="train_small", choices=("train_small", "train", "val", "dev")
    )
    ap.add_argument("--n-records", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print(f"Loading Misviz-synth {args.split} split...")
    pool = load_records(args.split)
    print(f"  pool size: {len(pool)}")

    # Pre-split pool by GT
    mis_pool = [r for r in pool if r.get("misleader") and _map_misleaders(r.get("misleader") or [])]
    clean_pool = [r for r in pool if not r.get("misleader")]
    print(f"  misleading pool: {len(mis_pool)}, clean pool: {len(clean_pool)}")

    # Plan variant counts to hit n_records
    n = args.n_records
    plan = {v: round(w * n) for v, w in VARIANT_WEIGHTS.items()}
    # Adjust for rounding
    diff = n - sum(plan.values())
    plan["std_misleading"] += diff
    print(f"  variant plan: {plan}")
    print(f"  target borderline % (ambig+multi+near_miss): "
          f"{100*(plan['ambig_misleading']+plan['multi_misleader']+plan['near_miss_clean'])/n:.1f}%")

    # Stratified sampling within each category
    rng.shuffle(mis_pool)
    rng.shuffle(clean_pool)
    mis_iter = iter(mis_pool)
    clean_iter = iter(clean_pool)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    variant_counts: Counter = Counter()
    n_written = 0
    score_buckets = Counter()
    middle_records_count = 0  # has ≥1 score in [0.2, 0.7)

    with open(out_path, "w") as f:
        for variant, count in plan.items():
            is_mis = variant in {"std_misleading", "ambig_misleading", "multi_misleader"}
            for _ in range(count):
                # Pick the right pool
                source = mis_iter if is_mis else clean_iter
                rec = None
                for _attempt in range(20):
                    try:
                        cand = next(source)
                    except StopIteration:
                        # Refresh by reshuffling and re-iterating
                        pool_ref = mis_pool if is_mis else clean_pool
                        rng.shuffle(pool_ref)
                        if is_mis:
                            mis_iter = iter(pool_ref)
                            source = mis_iter
                        else:
                            clean_iter = iter(pool_ref)
                            source = clean_iter
                        cand = next(source)
                    rec = build_record(cand, variant, rng)
                    if rec is not None:
                        break
                if rec is None:
                    print(f"  warning: could not build {variant} after 20 attempts")
                    continue
                # Strip private fields before writing
                public = {k: v for k, v in rec.items() if not k.startswith("_")}
                f.write(json.dumps(public) + "\n")
                variant_counts[variant] += 1
                n_written += 1

                # Score distribution audit
                target_text = rec["messages"][-1]["content"]
                try:
                    parsed = json.loads(target_text)
                    score_vals = list(parsed["scores"].values())
                    has_middle = any(0.2 <= v < 0.7 for v in score_vals)
                    if has_middle:
                        middle_records_count += 1
                    for v in score_vals:
                        bucket = int(v * 10) / 10  # bin to 0.0, 0.1, ..., 1.0
                        score_buckets[bucket] += 1
                except Exception:
                    pass

    print(f"\nWrote {n_written} records to {out_path}")
    print(f"Variant counts: {dict(variant_counts)}")
    print(f"Records with at least one score in [0.2, 0.7): "
          f"{middle_records_count}/{n_written} = "
          f"{100*middle_records_count/max(1,n_written):.1f}% (target ≥30%)")
    print(f"Score distribution (per 0.1 bin):")
    for b in sorted(score_buckets):
        bar = "█" * int(score_buckets[b] / max(score_buckets.values()) * 50)
        print(f"  {b:.1f}: {score_buckets[b]:>6d} {bar}")


if __name__ == "__main__":
    main()
