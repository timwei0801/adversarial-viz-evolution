#!/usr/bin/env python3
"""
External Benchmark Evaluation Script (Issue #28)

Evaluates trained Blue Agent on external benchmarks to validate
genuine detection ability vs memorized Red Agent patterns.

Benchmarks:
- MisleadingChartQA (305 samples, 20 misleading types)
- Misviz (2,604 samples, real-world misleading charts)

Usage:
    # Quick test (5 samples)
    python experiments/run_benchmark_eval.py --max-samples 5 --datasets chartqa

    # Full evaluation
    python experiments/run_benchmark_eval.py --datasets all

    # Specific checkpoint and dataset
    python experiments/run_benchmark_eval.py \
        --checkpoint checkpoints/exp1_baseline/phase1_epoch_20/blue_agent \
        --datasets misviz --misviz-split test
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger  # noqa: E402

from src.agents.blue_agent import BlueAgent  # noqa: E402
from src.evaluation.benchmarks.htp import HTPDataset  # noqa: E402
from src.evaluation.benchmarks.misleading_chartqa import (  # noqa: E402
    MisleadingChartQADataset,
)
from src.evaluation.benchmarks.misviz import MisvizDataset  # noqa: E402
from src.evaluation.transfer_test import (  # noqa: E402
    TransferTestReport,
    evaluate_on_benchmark,
)
from src.llm.ollama_client import OllamaClient  # noqa: E402


def find_best_checkpoint() -> Path:
    """Find the best available Blue Agent checkpoint."""
    checkpoints_dir = Path("checkpoints")
    if not checkpoints_dir.exists():
        raise FileNotFoundError("No checkpoints directory found")

    # Prefer exp1_baseline, epoch 20 (closest to best_epoch=16)
    preferred = [
        checkpoints_dir / "exp1_baseline" / "phase1_epoch_20" / "blue_agent",
        checkpoints_dir / "exp1_baseline" / "phase1_epoch_30" / "blue_agent",
        checkpoints_dir / "exp1_baseline" / "phase1_epoch_10" / "blue_agent",
    ]

    for path in preferred:
        if path.exists():
            return path

    # Fallback: find any blue_agent checkpoint
    for ckpt in sorted(checkpoints_dir.rglob("blue_agent")):
        if ckpt.is_file():
            return ckpt

    raise FileNotFoundError("No Blue Agent checkpoint found")


def init_blue_agent(checkpoint_path: Path) -> BlueAgent:
    """Initialize Blue Agent with checkpoint and LLM client."""
    llm_client = OllamaClient(
        base_url="http://localhost:11434",
        text_model="qwen2.5:14b",
        vision_model="llava:13b",
        timeout=120,
    )

    blue_agent = BlueAgent()
    blue_agent.set_llm_client(llm_client)

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    blue_agent.load_checkpoint(checkpoint_path)

    logger.info(f"Thresholds: {blue_agent.get_threshold_summary()}")
    logger.info(f"Fusion weights: {blue_agent.get_fusion_weight_summary()}")

    return blue_agent


def build_results_dict(
    checkpoint_path: Path,
    results: dict,
    report: TransferTestReport | None,
    start_time: float,
) -> dict:
    """Build the full results dictionary for JSON output."""
    output = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "checkpoint": str(checkpoint_path),
        "total_duration_seconds": round(time.time() - start_time, 1),
        "datasets": {},
    }

    for name, result in results.items():
        metrics = result.metrics
        output["datasets"][name] = {
            "n_samples": result.n_samples,
            "n_with_image": result.n_with_image,
            "accuracy": round(metrics.accuracy, 4),
            "precision": round(metrics.precision, 4),
            "recall": round(metrics.recall, 4),
            "f1_score": round(metrics.f1_score, 4),
            "confusion_matrix": {
                "true_positives": metrics.true_positives,
                "true_negatives": metrics.true_negatives,
                "false_positives": metrics.false_positives,
                "false_negatives": metrics.false_negatives,
            },
            "per_type_accuracy": {
                k: round(v, 4) for k, v in metrics.per_type_accuracy.items()
            },
            "per_type_recall": {
                k: round(v, 4) for k, v in metrics.per_type_recall.items()
            },
            "per_severity_recall": {
                k: round(v, 4) for k, v in metrics.per_severity_recall.items()
            },
        }

    if report is not None:
        output["generalization_gap"] = report.generalization_gap
        output["transfer_test_summary"] = report.to_dict()

    # Add internal baseline from training state for reference
    output["internal_baseline"] = {
        "note": "From Phase 1 training state (exp1_baseline epoch 20)",
        "win_rate": round(965 / (965 + 84), 4),  # From checkpoint state
        "total_episodes": 1049,
    }

    return output


def build_text_report(output: dict) -> str:
    """Build human-readable text report."""
    lines = [
        "=" * 60,
        "External Benchmark Evaluation Report",
        f"Timestamp: {output['timestamp']}",
        f"Checkpoint: {output['checkpoint']}",
        f"Duration: {output['total_duration_seconds']}s",
        "=" * 60,
        "",
    ]

    for ds_name, ds_data in output["datasets"].items():
        lines.append(f"--- {ds_name} ---")
        lines.append(
            f"  Samples: {ds_data['n_samples']} total, "
            f"{ds_data['n_with_image']} with image"
        )
        lines.append(f"  Accuracy:  {ds_data['accuracy']:.4f}")
        lines.append(f"  Precision: {ds_data['precision']:.4f}")
        lines.append(f"  Recall:    {ds_data['recall']:.4f}")
        lines.append(f"  F1 Score:  {ds_data['f1_score']:.4f}")

        cm = ds_data["confusion_matrix"]
        lines.append(
            f"  Confusion: TP={cm['true_positives']}, "
            f"TN={cm['true_negatives']}, "
            f"FP={cm['false_positives']}, "
            f"FN={cm['false_negatives']}"
        )

        if ds_data["per_type_accuracy"]:
            lines.append("  Per-type accuracy:")
            for mtype, acc in sorted(
                ds_data["per_type_accuracy"].items(), key=lambda x: -x[1]
            ):
                lines.append(f"    {mtype:40s} {acc:.4f}")

        if ds_data["per_severity_recall"]:
            lines.append("  Per-severity recall:")
            for sev, recall in ds_data["per_severity_recall"].items():
                lines.append(f"    {sev:10s} {recall:.4f}")

        lines.append("")

    # Generalization gap
    internal = output.get("internal_baseline", {})
    if internal:
        lines.append(f"Internal Baseline Win Rate: {internal.get('win_rate', 'N/A')}")
        lines.append(
            f"  (from {internal.get('total_episodes', '?')} training episodes)"
        )

    gap = output.get("generalization_gap")
    if gap is not None:
        lines.append(f"\nGeneralization Gap: {gap:+.4f}")
        if abs(gap) < 0.1:
            lines.append("  -> Good generalization (gap < 0.1)")
        elif abs(gap) < 0.2:
            lines.append("  -> Moderate generalization (gap < 0.2)")
        else:
            lines.append("  -> Poor generalization (gap >= 0.2)")

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Blue Agent on external benchmarks"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Blue Agent checkpoint path (auto-detect if not specified)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples per dataset (None = all)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        choices=["chartqa", "misviz", "htp", "all"],
        help="Which datasets to evaluate (htp = negative samples for FP rate)",
    )
    parser.add_argument(
        "--misviz-split",
        type=str,
        default=None,
        choices=["dev", "val", "test"],
        help="Misviz split to use (None = all)",
    )
    parser.add_argument(
        "--htp-samples",
        type=int,
        default=500,
        help="Number of HTP negative samples to evaluate (default: 500)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/benchmark_results",
        help="Output directory for results",
    )
    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    start_time = time.time()

    # Find checkpoint
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        checkpoint_path = find_best_checkpoint()
    logger.info(f"Using checkpoint: {checkpoint_path}")

    # Initialize Blue Agent
    blue_agent = init_blue_agent(checkpoint_path)

    # Prepare datasets
    datasets = []
    if args.datasets in ("chartqa", "all"):
        chartqa = MisleadingChartQADataset(root_dir="data/external/MisleadingChartQA")
        datasets.append(chartqa)

    if args.datasets in ("misviz", "all"):
        misviz = MisvizDataset(
            root_dir="data/external/arxiv2025-misviz",
            split=args.misviz_split,
        )
        datasets.append(misviz)

    # Issue #41: HTP negative samples for false positive rate evaluation
    if args.datasets in ("htp", "all"):
        htp = HTPDataset(
            root_dir="data/external/HTP",
            n_samples=args.htp_samples,
            image_extracted=True,
        )
        datasets.append(htp)

    # Run evaluation
    results = {}
    for dataset in datasets:
        dataset.load()
        stats = dataset.get_stats()
        logger.info(
            f"Evaluating {dataset.name}: "
            f"{stats['total_samples']} samples, "
            f"{stats['n_with_image']} with images"
        )

        result = evaluate_on_benchmark(blue_agent, dataset, args.max_samples)
        results[dataset.name] = result

        logger.info(
            f"  {dataset.name}: "
            f"Acc={result.metrics.accuracy:.3f}, "
            f"Recall={result.metrics.recall:.3f}, "
            f"F1={result.metrics.f1_score:.3f}, "
            f"Evaluated={result.n_with_image}/{result.n_samples}"
        )

    # Build transfer test report if we have multiple datasets
    report = None
    if len(results) >= 2:
        report = TransferTestReport()
        for result in results.values():
            report.results.append(result)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output = build_results_dict(checkpoint_path, results, report, start_time)

    json_path = output_dir / f"benchmark_eval_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"JSON results saved to: {json_path}")

    text_report = build_text_report(output)
    txt_path = output_dir / f"benchmark_eval_{timestamp}.txt"
    with open(txt_path, "w") as f:
        f.write(text_report)
    logger.info(f"Text report saved to: {txt_path}")

    # Print report to console
    print("\n" + text_report)


if __name__ == "__main__":
    main()
