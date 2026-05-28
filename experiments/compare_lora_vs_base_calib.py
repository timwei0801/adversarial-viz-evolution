"""Quick experiment: does base-model calibration (audit Rank 2) give higher AUC than LoRA?

Compares ``extract_yes_no_prob(model_override=None)`` (LoRA adapter route)
with ``extract_yes_no_prob(model_override='Qwen/Qwen2.5-VL-7B-Instruct')``
(base model route) on a fixed subset of Misviz-synth test samples.

Reports AUC for each route. Audit prediction: base model should give wider
P(Yes) range and higher AUC because LoRA suppresses Yes/No emission.

Usage:
    python experiments/compare_lora_vs_base_calib.py --adapter blue-v24m-final --n 50

Notes:
    - vLLM on port 8001 must already be serving both the adapter AND the base
      model (vLLM serves base model alongside --lora-modules by default).
    - Cost: 2 calibration calls per sample (LoRA + base) ≈ 2 sec/sample.
      n=50 → ~2 min.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agents.blue_agent.calibration import extract_calibrated_prob
from src.agents.blue_agent.reasoner import CALIBRATION_PROMPT
from src.llm.vllm_client import VLLMClient

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MANIFEST_PATH = Path("data/external/Misviz/arxiv2025-misviz/data/misviz_synth/misviz_synth.json")
IMG_ROOT = Path("data/external/Misviz/extracted")


async def calibrate(client: VLLMClient, img_path: Path, model: str) -> float | None:
    try:
        resp = await asyncio.wait_for(
            client.generate_with_vision(
                prompt=CALIBRATION_PROMPT,
                images=[img_path],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=20,
                model=model,
            ),
            timeout=60,
        )
        if not resp.first_token_logprobs:
            return None
        return extract_calibrated_prob(resp.first_token_logprobs, temperature=1.0)
    except Exception:
        return None


async def main(adapter: str, n: int, seed: int) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    test_recs = [r for r in manifest if r.get("split") == "test"]
    random.seed(seed)
    # Sample n records (stratified-ish: half misleader, half clean if possible)
    pos = [r for r in test_recs if r.get("misleader")]
    neg = [r for r in test_recs if not r.get("misleader")]
    n_pos = n // 2
    n_neg = n - n_pos
    sampled = random.sample(pos, min(n_pos, len(pos))) + random.sample(neg, min(n_neg, len(neg)))
    random.shuffle(sampled)

    client = VLLMClient(base_url="http://localhost:8001", model=DEFAULT_BASE_MODEL)

    lora_probs: List[float] = []
    base_probs: List[float] = []
    actuals: List[int] = []

    for i, r in enumerate(sampled):
        img_path = IMG_ROOT / r["image_path"]
        if not img_path.exists():
            continue
        actual = 1 if r.get("misleader") else 0
        p_lora = await calibrate(client, img_path, adapter)
        p_base = await calibrate(client, img_path, DEFAULT_BASE_MODEL)
        if p_lora is None or p_base is None:
            continue
        lora_probs.append(p_lora)
        base_probs.append(p_base)
        actuals.append(actual)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(sampled)} done", flush=True)

    lora = np.array(lora_probs)
    base = np.array(base_probs)
    actuals = np.array(actuals)

    print(f"\nn collected: {len(actuals)} (positives: {int(actuals.sum())})")
    print(f"LoRA P(Yes) range: [{lora.min():.5f}, {lora.max():.5f}]  median={np.median(lora):.5f}")
    print(f"Base P(Yes) range: [{base.min():.5f}, {base.max():.5f}]  median={np.median(base):.5f}")

    if len(np.unique(actuals)) < 2:
        print("Single-class only, cannot compute AUC")
        return

    auc_lora = roc_auc_score(actuals, lora)
    auc_base = roc_auc_score(actuals, base)
    print(f"\nAUC LoRA ({adapter}):                  {auc_lora:.4f}")
    print(f"AUC Base ({DEFAULT_BASE_MODEL}):  {auc_base:.4f}")
    print(f"Δ AUC: {auc_base - auc_lora:+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="blue-v24m-final", help="LoRA adapter name on vLLM")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(main(args.adapter, args.n, args.seed))
