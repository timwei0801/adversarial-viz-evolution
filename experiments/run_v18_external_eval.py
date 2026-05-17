#!/usr/bin/env python3
"""v18 External Benchmark Evaluation — MisleadingChartQA (305 samples).

Targets the v18 binary-policy validation work in
``project_exp18_full_pass.md`` and ``project_exp18_multiseed.md``.

Replaces ``experiments/run_benchmark_eval.py`` (which uses the legacy
Ollama path and is incompatible with v15+ LoRA adapter dirs).

Usage:
    # Quick smoke test on 5 samples with v18 seed-42 adapter:
    python experiments/run_v18_external_eval.py \
        --adapter blue-v18 --max-samples 5

    # Full eval on 305 samples:
    python experiments/run_v18_external_eval.py --adapter blue-v17
    python experiments/run_v18_external_eval.py --adapter blue-v18

Prereq: vLLM server running on port 8001 with BOTH adapters loaded via
``--lora-modules blue-v17=PATH blue-v18=PATH``.  Without that, requests
for those model names will 404.

Output: JSON report in experiments/results/ named after the adapter +
timestamp.  Mirrors the schema used by transfer_test.py so existing
plotting / aggregation code keeps working.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure project root on sys.path before src imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger  # noqa: E402

from PIL import Image  # noqa: E402

from src.agents.blue_agent import BlueAgent  # noqa: E402
from src.evaluation.benchmarks.base import BenchmarkSample  # noqa: E402
from src.evaluation.benchmarks.misleading_chartqa import (  # noqa: E402
    MisleadingChartQADataset,
)
from src.evaluation.transfer_test import (  # noqa: E402
    evaluate_on_benchmark,
)
from src.llm.vllm_client import VLLMClient  # noqa: E402


# MisleadingChartQA images are up to 3420x2784, which Qwen2.5-VL's image
# tokenizer turns into ~12k tokens — exceeds our vLLM max_model_len=8192.
# Resize so the long edge is at most _MAX_IMG_EDGE pixels before sending.
# 1024 px keeps chart axis labels readable while staying well under the
# token budget (empirically ~3500 image tokens at 1024×768).
_MAX_IMG_EDGE = 1024


def _resize_sample(sample: BenchmarkSample) -> None:
    """Mutate `sample.image` in place to fit vLLM's max_model_len."""
    if sample.image is None and sample.image_path and sample.image_path.exists():
        sample.image = Image.open(sample.image_path).convert("RGB")
    img = sample.image
    if img is None:
        return
    w, h = img.size
    longest = max(w, h)
    if longest <= _MAX_IMG_EDGE:
        return
    scale = _MAX_IMG_EDGE / longest
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    sample.image = img.resize(new_size, Image.LANCZOS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        required=True,
        help=(
            "Adapter name to evaluate (must match a --lora-modules entry "
            "on the running vLLM, e.g. 'blue-v17' or 'blue-v18')."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap on samples evaluated (default: all 305).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/external/MisleadingChartQA"),
        help="MisleadingChartQA root dir.",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://localhost:8001",
        help="vLLM server base URL.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/results"),
        help="Where to write the JSON result file.",
    )
    parser.add_argument(
        "--per-sample-timeout",
        type=int,
        default=120,
        help="Per-sample timeout in seconds (default 120).",
    )
    args = parser.parse_args()

    # --- vLLM client routed to the chosen LoRA adapter ---
    # VLLMClient sends `model=self.model` in chat completion requests.
    # When the adapter is loaded as --lora-modules <name>=<path>, vLLM
    # routes that model name through the LoRA layers.
    llm_client = VLLMClient(
        base_url=args.vllm_url,
        model=args.adapter,
        timeout=120,
    )
    logger.info(
        f"VLLMClient configured for adapter '{args.adapter}' at "
        f"{args.vllm_url}"
    )

    # --- BlueAgent ---
    blue_agent = BlueAgent()
    blue_agent.set_llm_client(llm_client)
    logger.info("BlueAgent constructed; LLM client wired.")

    # --- Dataset ---
    if not args.dataset_root.exists():
        logger.error(f"Dataset root not found: {args.dataset_root}")
        return 1
    dataset = MisleadingChartQADataset(root_dir=str(args.dataset_root))

    logger.info(
        f"Starting eval: adapter={args.adapter}, "
        f"max_samples={args.max_samples or 'ALL'} "
        f"(images pre-resized to <= {_MAX_IMG_EDGE}px long edge)"
    )

    # Pre-resize all images so they fit max_model_len = 8192.  This mutates
    # the dataset samples in place — evaluate_on_benchmark then calls
    # sample.load_image() which returns the already-loaded image.
    dataset.load()
    n_resized = 0
    samples = list(dataset)
    for s in samples[: args.max_samples] if args.max_samples else samples:
        before = s.image.size if s.image else None
        _resize_sample(s)
        after = s.image.size if s.image else None
        if before != after:
            n_resized += 1
    logger.info(f"Pre-resized {n_resized} images")

    t0 = time.time()
    result = evaluate_on_benchmark(
        blue_agent=blue_agent,
        dataset=dataset,
        max_samples=args.max_samples,
        per_sample_timeout=args.per_sample_timeout,
    )
    elapsed = time.time() - t0

    # --- Build output ---
    m = result.metrics
    out = {
        "adapter": args.adapter,
        "dataset": "MisleadingChartQA",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(elapsed, 1),
        "n_samples_total": result.n_samples,
        "n_samples_with_image": result.n_with_image,
        "accuracy": round(m.accuracy, 4),
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "f1_score": round(m.f1_score, 4),
        "confusion_matrix": {
            "true_positives": m.true_positives,
            "true_negatives": m.true_negatives,
            "false_positives": m.false_positives,
            "false_negatives": m.false_negatives,
        },
        "per_type_accuracy": {
            k: round(v, 4) for k, v in m.per_type_accuracy.items()
        },
        "per_type_recall": {
            k: round(v, 4) for k, v in m.per_type_recall.items()
        },
        "per_severity_recall": {
            k: round(v, 4) for k, v in m.per_severity_recall.items()
        },
        "max_samples_arg": args.max_samples,
        "vllm_url": args.vllm_url,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    n_tag = f"n{args.max_samples}" if args.max_samples else "full"
    out_path = (
        args.out_dir / f"exp18_external_eval_{args.adapter}_{n_tag}_{ts}.json"
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    logger.info(f"Wrote {out_path}")

    # --- Print summary ---
    print("\n=== External Eval Summary ===")
    print(f"Adapter            : {args.adapter}")
    print(f"Dataset            : MisleadingChartQA")
    print(f"Samples evaluated  : {result.n_with_image} / {result.n_samples}")
    print(f"Duration           : {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    print(f"Accuracy           : {m.accuracy:.4f}")
    print(f"Precision          : {m.precision:.4f}")
    print(f"Recall             : {m.recall:.4f}")
    print(f"F1                 : {m.f1_score:.4f}")
    print(
        f"Confusion          : TP={m.true_positives} TN={m.true_negatives} "
        f"FP={m.false_positives} FN={m.false_negatives}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
