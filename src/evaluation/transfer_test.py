"""
Transfer Test Framework

Tests whether Blue Agent has learned genuine detection ability
or merely memorized patterns from a specific Red Agent.

Approach:
1. Internal test: Evaluate on Red-generated charts (should perform well)
2. Cross-Red test: Evaluate on a DIFFERENT Red Agent's charts (generalization)
3. External test: Evaluate on external benchmarks (ultimate validation)

This directly addresses Advisor Review #3:
"Blue Agent trained by Red, evaluated by Red = self-evaluation"
"""

import signal
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from src.agents.blue_agent import BlueAgent
from src.agents.blue_agent.agent import DetectionResult
from src.evaluation.benchmarks.base import BenchmarkDataset
from src.evaluation.metrics import DetectionMetrics, MetricsCalculator


@dataclass
class TransferTestResult:
    """Result of a transfer test evaluation."""

    source_name: str
    metrics: DetectionMetrics
    n_samples: int
    n_with_image: int
    per_type_results: Dict[str, DetectionMetrics] = field(default_factory=dict)
    per_sample_data: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class TransferTestReport:
    """Aggregated report comparing performance across sources."""

    results: List[TransferTestResult] = field(default_factory=list)

    @property
    def generalization_gap(self) -> Optional[float]:
        """Compute the gap between internal and external accuracy."""
        if len(self.results) < 2:
            return None
        internal = self.results[0].metrics.accuracy
        best_external = max(r.metrics.accuracy for r in self.results[1:])
        return internal - best_external

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "generalization_gap": self.generalization_gap,
            "sources": [],
        }
        for r in self.results:
            result["sources"].append(
                {
                    "source": r.source_name,
                    "n_samples": r.n_samples,
                    "n_with_image": r.n_with_image,
                    "accuracy": r.metrics.accuracy,
                    "precision": r.metrics.precision,
                    "recall": r.metrics.recall,
                    "f1_score": r.metrics.f1_score,
                }
            )
        return result

    def summary(self) -> str:
        """Generate a human-readable summary."""
        lines = ["=== Transfer Test Report ===\n"]

        for r in self.results:
            lines.append(f"Source: {r.source_name}")
            lines.append(f"  Samples: {r.n_samples} (with image: {r.n_with_image})")
            lines.append(f"  Accuracy:  {r.metrics.accuracy:.3f}")
            lines.append(f"  Precision: {r.metrics.precision:.3f}")
            lines.append(f"  Recall:    {r.metrics.recall:.3f}")
            lines.append(f"  F1:        {r.metrics.f1_score:.3f}")
            lines.append("")

        gap = self.generalization_gap
        if gap is not None:
            lines.append(f"Generalization Gap: {gap:+.3f}")
            if abs(gap) < 0.1:
                lines.append("  -> Good generalization (gap < 0.1)")
            elif abs(gap) < 0.2:
                lines.append("  -> Moderate generalization (gap < 0.2)")
            else:
                lines.append("  -> Poor generalization (gap >= 0.2)")
                lines.append("  -> Blue Agent may have memorized Red's patterns")

        return "\n".join(lines)


class _SampleTimeout(Exception):
    """Raised when a single sample exceeds the time limit."""


def _timeout_handler(signum: int, frame: object) -> None:
    raise _SampleTimeout("Sample evaluation timed out")


def evaluate_on_benchmark(
    blue_agent: BlueAgent,
    dataset: BenchmarkDataset,
    max_samples: Optional[int] = None,
    per_sample_timeout: int = 300,
) -> TransferTestResult:
    """
    Evaluate Blue Agent on an external benchmark dataset.

    Args:
        blue_agent: The Blue Agent to evaluate
        dataset: External benchmark dataset
        max_samples: Maximum samples to evaluate (None = all)
        per_sample_timeout: Max seconds per sample (default 300s)

    Returns:
        TransferTestResult with detection metrics
    """
    dataset.load()
    calculator = MetricsCalculator()
    n_with_image = 0
    n_timeout = 0

    samples = list(dataset)
    if max_samples:
        samples = samples[:max_samples]

    start_time = time.time()

    for i, sample in enumerate(samples):
        image = sample.load_image()
        if image is None:
            continue

        n_with_image += 1

        try:
            # Set per-sample alarm timeout
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(per_sample_timeout)

            detection: DetectionResult = blue_agent.detect(chart_image=image)

            signal.alarm(0)  # Cancel alarm
            signal.signal(signal.SIGALRM, old_handler)

            detected_type_enums = [issue.issue_type for issue in detection.issues]

            def _safe_float(x: Any) -> Optional[float]:
                if x is None:
                    return None
                try:
                    v = float(x)
                except (TypeError, ValueError):
                    return None
                return v if v == v else None  # NaN → None

            per_issue_conf = {
                issue.issue_type.value: _safe_float(issue.confidence)
                for issue in detection.issues
            }

            explanation_capped = (
                detection.explanation[:1000] if detection.explanation else None
            )

            calculator.record_detection(
                predicted_misleading=detection.is_misleading,
                actual_misleading=sample.is_misleading,
                misleader_type=(
                    sample.misleader_types[0] if sample.misleader_types else None
                ),
                severity=sample.severity,
                detected_types=detected_type_enums,
                confidence=_safe_float(detection.confidence),
                sample_id=sample.sample_id,
                gt_misleader_types=sample.misleader_types,
                per_issue_confidence=per_issue_conf,
                explanation=explanation_capped,
                # Q3 (2026-05-24) — pass through calibrated probability if present
                calibrated_confidence=getattr(
                    detection, "calibrated_confidence", None
                ),
            )
        except _SampleTimeout:
            signal.alarm(0)
            n_timeout += 1
            logger.warning(
                f"Timeout for {sample.sample_id} after {per_sample_timeout}s, skipping"
            )
            continue
        except Exception as e:
            signal.alarm(0)
            logger.warning(f"Detection failed for {sample.sample_id}: {e}")
            continue

        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = n_with_image / elapsed if elapsed > 0 else 0
            logger.info(
                f"  Progress {i + 1}/{len(samples)} "
                f"(evaluated: {n_with_image}, timeouts: {n_timeout}, "
                f"rate: {rate:.2f} samples/s)"
            )

    metrics = calculator.calculate_detection_metrics()

    logger.info(
        f"Evaluation complete: {n_with_image} samples evaluated, "
        f"{n_timeout} timeouts"
    )

    return TransferTestResult(
        source_name=dataset.name,
        metrics=metrics,
        n_samples=len(samples),
        n_with_image=n_with_image,
        per_sample_data=list(calculator.detection_results),
    )


def run_transfer_test(
    blue_agent: BlueAgent,
    datasets: List[BenchmarkDataset],
    max_samples_per_dataset: Optional[int] = None,
) -> TransferTestReport:
    """
    Run transfer tests across multiple benchmark datasets.

    The first dataset is considered the "internal" baseline (e.g., Red-generated),
    and subsequent datasets are "external" benchmarks.

    Args:
        blue_agent: The trained Blue Agent
        datasets: List of benchmark datasets (first = internal baseline)
        max_samples_per_dataset: Max samples per dataset

    Returns:
        TransferTestReport comparing performance across sources
    """
    report = TransferTestReport()

    for dataset in datasets:
        logger.info(f"Evaluating on: {dataset.name}...")
        result = evaluate_on_benchmark(blue_agent, dataset, max_samples_per_dataset)
        report.results.append(result)

        logger.info(
            f"  {dataset.name}: "
            f"Acc={result.metrics.accuracy:.3f}, "
            f"F1={result.metrics.f1_score:.3f}, "
            f"Samples={result.n_with_image}/{result.n_samples}"
        )

    logger.info(f"\n{report.summary()}")
    return report
