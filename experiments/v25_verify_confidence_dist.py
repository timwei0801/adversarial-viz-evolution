"""V25 Plan B — Step 1d: verify confidence distribution after SFT.

Loads a v25 adapter, runs it on a validation set of Misviz test samples,
collects all per-type scores, and reports:
  - Per-type score histogram (28 distributions)
  - Aggregate score histogram (all 28*N values)
  - Per-sample max-score distribution
  - Bimodality test: how much mass falls in [0.2, 0.7) (middle range)
  - PASS if at least 15% of aggregate scores or 30% of records have a
    middle-range max score

Usage:
    PYTHONPATH=/tmp/nvml_shim_path python experiments/v25_verify_confidence_dist.py \\
        --adapter blue-v25f-final \\
        --n-samples 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.blue_agent.v25_prompts import (
    TYPES_28,
    V25_USER_PROMPT,
    build_v25_system_prompt,
    parse_v25_response,
)
from src.llm.vllm_client import VLLMClient


async def run_one(client: VLLMClient, image_path: Path, adapter: str) -> Optional[dict]:
    try:
        resp = await asyncio.wait_for(
            client.generate_with_vision(
                prompt=V25_USER_PROMPT,
                images=[image_path],
                system_prompt=build_v25_system_prompt(),
                temperature=0.0,
                max_tokens=1024,
                model=adapter,
            ),
            timeout=60,
        )
    except Exception as e:
        return {"error": f"vllm: {e}"}
    scores, reason = parse_v25_response(resp.content)
    if scores is None:
        return {"error": f"parse: {reason}", "raw": resp.content[:200]}
    return {"scores": scores, "reason": reason}


def histogram(values: list[float], n_bins: int = 10) -> dict[int, int]:
    """Bin values into ``n_bins`` equal-width buckets over [0, 1]."""
    arr = np.array(values)
    bins = np.linspace(0, 1, n_bins + 1)
    counts, _ = np.histogram(arr, bins=bins)
    return {i: int(counts[i]) for i in range(n_bins)}


def is_bimodal(values: list[float]) -> tuple[bool, dict[str, float]]:
    """Heuristic bimodality test.

    Returns (is_bimodal, stats). Considered bimodal when the [0.2, 0.7)
    middle range has <10% of mass (very narrow waist between two peaks).
    """
    arr = np.array(values)
    n = len(arr)
    if n == 0:
        return True, {"middle_frac": 0.0}
    middle_frac = float(((arr >= 0.2) & (arr < 0.7)).sum() / n)
    low_frac = float((arr < 0.2).sum() / n)
    high_frac = float((arr >= 0.7).sum() / n)
    return middle_frac < 0.10, {
        "low_frac": low_frac,
        "middle_frac": middle_frac,
        "high_frac": high_frac,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


async def main(adapter: str, n_samples: int, seed: int) -> None:
    # Load Misviz test samples (NOT seen in training)
    manifest = json.loads(
        (
            PROJECT_ROOT
            / "data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json"
        ).read_text()
    )
    img_root = PROJECT_ROOT / "data/external/Misviz/extracted"
    test_recs = [r for r in manifest if r.get("split") == "test"]
    # Stratify: half misleading, half clean
    mis = [r for r in test_recs if r.get("misleader")]
    clean = [r for r in test_recs if not r.get("misleader")]
    import random
    rng = random.Random(seed)
    rng.shuffle(mis)
    rng.shuffle(clean)
    n_mis = n_samples // 2
    n_clean = n_samples - n_mis
    sample_recs = mis[:n_mis] + clean[:n_clean]
    rng.shuffle(sample_recs)
    print(f"Sampled {len(sample_recs)} validation records: {n_mis} mis + {n_clean} clean")

    client = VLLMClient(base_url="http://localhost:8001", model="Qwen/Qwen2.5-VL-7B-Instruct")

    all_scores: list[float] = []  # all 28 * N values
    per_type_scores: dict[str, list[float]] = {t: [] for t in TYPES_28}
    max_scores: list[float] = []  # one per sample
    n_ok = 0
    n_fail = 0
    fail_reasons = Counter()

    for i, r in enumerate(sample_recs):
        img_path = img_root / r.get("image_path", "")
        if not img_path.exists():
            continue
        result = await run_one(client, img_path, adapter)
        if "scores" not in result:
            n_fail += 1
            err = result.get("error", "unknown")
            fail_reasons[err.split(":")[0][:30]] += 1
            continue
        n_ok += 1
        s = result["scores"]
        for t, v in s.items():
            all_scores.append(v)
            per_type_scores[t].append(v)
        max_scores.append(max(s.values()))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(sample_recs)} ok={n_ok} fail={n_fail}", flush=True)

    print(f"\n=== STEP 1d RESULTS — confidence distribution ===")
    print(f"Adapter: {adapter}")
    print(f"Validation samples: {len(sample_recs)} (ok={n_ok}, fail={n_fail})")
    if fail_reasons:
        print(f"Failure reasons: {dict(fail_reasons)}")
    if n_ok == 0:
        print("FAIL: no successful inferences.")
        return

    print(f"\nAGGREGATE score distribution (all {len(all_scores)} per-type values):")
    h = histogram(all_scores, n_bins=10)
    for b, c in sorted(h.items()):
        bar = "█" * int(c / max(h.values()) * 50)
        print(f"  [{b/10:.1f}, {(b+1)/10:.1f}): {c:>6d} {bar}")

    is_bm_all, stats_all = is_bimodal(all_scores)
    print(f"\nAGGREGATE: low(<0.2)={stats_all['low_frac']:.3f} "
          f"middle[0.2,0.7)={stats_all['middle_frac']:.3f} "
          f"high(>=0.7)={stats_all['high_frac']:.3f}")
    print(f"  mean={stats_all['mean']:.4f}  std={stats_all['std']:.4f}")
    print(f"  bimodal? {is_bm_all}  ({'FAIL' if is_bm_all else 'PASS'})")

    print(f"\nMAX-SCORE distribution (one per sample, {len(max_scores)} values):")
    h_max = histogram(max_scores, n_bins=10)
    for b, c in sorted(h_max.items()):
        bar = "█" * int(c / max(h_max.values()) * 50)
        print(f"  [{b/10:.1f}, {(b+1)/10:.1f}): {c:>6d} {bar}")

    is_bm_max, stats_max = is_bimodal(max_scores)
    print(f"\nMAX-SCORES: low={stats_max['low_frac']:.3f} "
          f"middle={stats_max['middle_frac']:.3f} "
          f"high={stats_max['high_frac']:.3f}")
    print(f"  mean={stats_max['mean']:.4f}  std={stats_max['std']:.4f}")
    print(f"  bimodal? {is_bm_max}  ({'FAIL' if is_bm_max else 'PASS'})")

    # Per-type ranges
    print(f"\nPer-type fired counts (score >= 0.5 across {n_ok} samples):")
    fired = [(t, sum(1 for v in scores if v >= 0.5)) for t, scores in per_type_scores.items()]
    fired_nonzero = [(t, n) for t, n in fired if n > 0]
    for t, n in sorted(fired_nonzero, key=lambda x: -x[1])[:15]:
        print(f"  {t}: {n}/{n_ok} ({100*n/n_ok:.0f}%)")

    # Pass criteria for Step 1
    print(f"\n=== PASS CRITERIA ===")
    middle_ok = stats_all["middle_frac"] >= 0.10
    max_middle_ok = stats_max["middle_frac"] >= 0.15
    print(f"  Aggregate middle [0.2,0.7) >= 10%? {middle_ok} ({stats_all['middle_frac']:.3f})")
    print(f"  Max-score middle  [0.2,0.7) >= 15%? {max_middle_ok} ({stats_max['middle_frac']:.3f})")
    final = (not is_bm_all) and middle_ok and max_middle_ok
    print(f"\n*** STEP 1 VERDICT: {'PASS — bimodality broken' if final else 'FAIL — still bimodal'} ***")

    # Write full results
    out = {
        "adapter": adapter,
        "n_samples": len(sample_recs),
        "n_ok": n_ok,
        "n_fail": n_fail,
        "aggregate_stats": stats_all,
        "max_score_stats": stats_max,
        "aggregate_histogram": h,
        "max_score_histogram": h_max,
        "verdict": "PASS" if final else "FAIL",
    }
    out_path = Path("experiments/results/v25f_confidence_dist.json")
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nFull stats: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="blue-v25f-final")
    ap.add_argument("--n-samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(main(args.adapter, args.n_samples, args.seed))
