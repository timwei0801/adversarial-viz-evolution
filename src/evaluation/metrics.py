"""
Evaluation Metrics

Implements comprehensive metrics for evaluating:
- Blue Agent detection performance
- Generator chart quality
- Adversarial training dynamics
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..data.misleader_types import MisleaderType


@dataclass
class DetectionMetrics:
    """Metrics for Blue Agent detection performance."""

    # Basic metrics
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0

    # Confusion matrix components
    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    # Per-misleader type metrics
    per_type_accuracy: Dict[str, float] = field(default_factory=dict)
    per_type_recall: Dict[str, float] = field(default_factory=dict)

    # Per-severity metrics
    per_severity_recall: Dict[str, float] = field(default_factory=dict)

    # Timing
    avg_detection_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "per_type_accuracy": self.per_type_accuracy,
            "per_type_recall": self.per_type_recall,
            "per_severity_recall": self.per_severity_recall,
            "avg_detection_time_ms": self.avg_detection_time_ms,
        }


@dataclass
class GenerationMetrics:
    """Metrics for Generator performance."""

    # Quality metrics
    avg_quality_score: float = 0.0
    critic_approval_rate: float = 0.0
    avg_iterations_to_approval: float = 0.0

    # Dimension breakdown
    avg_no_misleading: float = 0.0
    avg_chart_type_fit: float = 0.0
    avg_visual_clarity: float = 0.0
    avg_data_ink_ratio: float = 0.0
    avg_aesthetic: float = 0.0
    avg_accessibility: float = 0.0

    # Diversity
    chart_type_distribution: Dict[str, float] = field(default_factory=dict)

    # Efficiency
    avg_generation_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "avg_quality_score": self.avg_quality_score,
            "critic_approval_rate": self.critic_approval_rate,
            "avg_iterations_to_approval": self.avg_iterations_to_approval,
            "dimension_breakdown": {
                "no_misleading": self.avg_no_misleading,
                "chart_type_fit": self.avg_chart_type_fit,
                "visual_clarity": self.avg_visual_clarity,
                "data_ink_ratio": self.avg_data_ink_ratio,
                "aesthetic": self.avg_aesthetic,
                "accessibility": self.avg_accessibility,
            },
            "chart_type_distribution": self.chart_type_distribution,
            "avg_generation_time_ms": self.avg_generation_time_ms,
        }


@dataclass
class AdversarialMetrics:
    """Metrics for adversarial training dynamics."""

    # Win rates
    red_win_rate: float = 0.0
    blue_win_rate: float = 0.0
    draw_rate: float = 0.0

    # Evolution tracking
    red_sophistication_level: float = 0.0
    blue_sensitivity_level: float = 0.0

    # Nash equilibrium proximity
    nash_distance: float = 0.0

    # Diversity of attacks
    attack_type_distribution: Dict[str, float] = field(default_factory=dict)
    severity_distribution: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "red_win_rate": self.red_win_rate,
            "blue_win_rate": self.blue_win_rate,
            "draw_rate": self.draw_rate,
            "red_sophistication_level": self.red_sophistication_level,
            "blue_sensitivity_level": self.blue_sensitivity_level,
            "nash_distance": self.nash_distance,
            "attack_type_distribution": self.attack_type_distribution,
            "severity_distribution": self.severity_distribution,
        }


class MetricsCalculator:
    """
    Calculator for all evaluation metrics.

    Aggregates results from training/evaluation episodes
    and computes comprehensive metrics.
    """

    def __init__(self):
        """Initialize metrics calculator."""
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated data."""
        # Detection tracking
        self.detection_results: List[Dict[str, Any]] = []

        # Generation tracking
        self.generation_results: List[Dict[str, Any]] = []

        # Adversarial tracking
        self.adversarial_results: List[Dict[str, Any]] = []

    def record_detection(
        self,
        predicted_misleading: bool,
        actual_misleading: bool,
        misleader_type: Optional[MisleaderType] = None,
        severity: Optional[float] = None,
        detection_time_ms: Optional[float] = None,
        detected_types: Optional[List[MisleaderType]] = None,
        confidence: Optional[float] = None,
        sample_id: Optional[str] = None,
        gt_misleader_types: Optional[List[MisleaderType]] = None,
        per_issue_confidence: Optional[Dict[str, float]] = None,
        explanation: Optional[str] = None,
        calibrated_confidence: Optional[float] = None,
    ) -> None:
        """
        Record a detection result.

        Args:
            predicted_misleading: Whether Blue Agent predicted misleading
            actual_misleading: Whether chart was actually misleading
            misleader_type: Type of misleading (if applicable)
            severity: Severity of misleading (if applicable)
            detection_time_ms: Time taken for detection
            detected_types: Types detected by Blue Agent
            confidence: Blue's overall P(misleading) in [0, 1] — required for
                threshold-sweep ROC analysis.
            sample_id: Stable per-sample identifier for downstream analysis.
            gt_misleader_types: Full multi-label ground-truth type list.
            per_issue_confidence: Map of detected_type → Blue's per-issue
                confidence (for per-type AUROC scoring).
            explanation: Blue's free-text reasoning (kept for qualitative audit).
        """
        self.detection_results.append(
            {
                "predicted": predicted_misleading,
                "actual": actual_misleading,
                "misleader_type": misleader_type.value if misleader_type else None,
                "severity": severity,
                "detection_time_ms": detection_time_ms,
                "detected_types": (
                    [t.value for t in detected_types] if detected_types else []
                ),
                "confidence": confidence,
                "sample_id": sample_id,
                "gt_misleader_types": (
                    [t.value for t in gt_misleader_types]
                    if gt_misleader_types
                    else []
                ),
                "per_issue_confidence": per_issue_confidence or {},
                "explanation": explanation,
                # Q3 (2026-05-24): real Yes/No softmax probability for
                # ROC / Brier / ECE analysis. None when reasoner did not
                # return logprobs (fallback path, non-vLLM backend).
                "calibrated_confidence": calibrated_confidence,
            }
        )

    def record_generation(
        self,
        quality_score: float,
        dimension_scores: Dict[str, float],
        iterations: int,
        approved: bool,
        chart_type: str,
        generation_time_ms: Optional[float] = None,
    ) -> None:
        """
        Record a generation result.

        Args:
            quality_score: Overall quality score
            dimension_scores: Per-dimension scores
            iterations: Number of refinement iterations
            approved: Whether approved by Critic
            chart_type: Type of chart generated
            generation_time_ms: Time taken for generation
        """
        self.generation_results.append(
            {
                "quality_score": quality_score,
                "dimension_scores": dimension_scores,
                "iterations": iterations,
                "approved": approved,
                "chart_type": chart_type,
                "generation_time_ms": generation_time_ms,
            }
        )

    def record_adversarial(
        self,
        red_won: bool,
        blue_won: bool,
        attack_type: Optional[MisleaderType] = None,
        severity: Optional[float] = None,
    ) -> None:
        """
        Record an adversarial episode result.

        Args:
            red_won: Whether Red Agent won (undetected)
            blue_won: Whether Blue Agent won (detected)
            attack_type: Type of attack used
            severity: Severity of attack
        """
        self.adversarial_results.append(
            {
                "red_won": red_won,
                "blue_won": blue_won,
                "draw": not red_won and not blue_won,
                "attack_type": attack_type.value if attack_type else None,
                "severity": severity,
            }
        )

    def calculate_detection_metrics(self) -> DetectionMetrics:
        """Calculate detection metrics from accumulated results."""
        if not self.detection_results:
            return DetectionMetrics()

        metrics = DetectionMetrics()

        # Basic confusion matrix
        for result in self.detection_results:
            if result["actual"] and result["predicted"]:
                metrics.true_positives += 1
            elif not result["actual"] and not result["predicted"]:
                metrics.true_negatives += 1
            elif result["predicted"] and not result["actual"]:
                metrics.false_positives += 1
            else:
                metrics.false_negatives += 1

        total = len(self.detection_results)

        # Accuracy
        metrics.accuracy = (
            ((metrics.true_positives + metrics.true_negatives) / total)
            if total > 0
            else 0
        )

        # Precision
        if metrics.true_positives + metrics.false_positives > 0:
            metrics.precision = metrics.true_positives / (
                metrics.true_positives + metrics.false_positives
            )

        # Recall
        if metrics.true_positives + metrics.false_negatives > 0:
            metrics.recall = metrics.true_positives / (
                metrics.true_positives + metrics.false_negatives
            )

        # F1 Score
        if metrics.precision + metrics.recall > 0:
            metrics.f1_score = (
                2
                * metrics.precision
                * metrics.recall
                / (metrics.precision + metrics.recall)
            )

        # Per-type metrics
        type_results = defaultdict(lambda: {"correct": 0, "total": 0})
        for result in self.detection_results:
            if result["misleader_type"]:
                mtype = result["misleader_type"]
                type_results[mtype]["total"] += 1
                if result["predicted"] == result["actual"]:
                    type_results[mtype]["correct"] += 1

        for mtype, data in type_results.items():
            if data["total"] > 0:
                metrics.per_type_accuracy[mtype] = data["correct"] / data["total"]

        # Per-severity metrics
        severity_buckets = {
            "low": (0.0, 0.33),
            "medium": (0.33, 0.66),
            "high": (0.66, 1.0),
        }

        for bucket_name, (low, high) in severity_buckets.items():
            bucket_results = [
                r
                for r in self.detection_results
                if r["severity"] is not None and low <= r["severity"] < high
            ]
            if bucket_results:
                detected = sum(
                    1 for r in bucket_results if r["predicted"] and r["actual"]
                )
                total_actual = sum(1 for r in bucket_results if r["actual"])
                if total_actual > 0:
                    metrics.per_severity_recall[bucket_name] = detected / total_actual

        # Timing
        times = [
            r["detection_time_ms"]
            for r in self.detection_results
            if r["detection_time_ms"]
        ]
        if times:
            metrics.avg_detection_time_ms = sum(times) / len(times)

        return metrics

    def calculate_generation_metrics(self) -> GenerationMetrics:
        """Calculate generation metrics from accumulated results."""
        if not self.generation_results:
            return GenerationMetrics()

        metrics = GenerationMetrics()
        n = len(self.generation_results)

        # Quality
        metrics.avg_quality_score = (
            sum(r["quality_score"] for r in self.generation_results) / n
        )

        # Approval
        metrics.critic_approval_rate = (
            sum(1 for r in self.generation_results if r["approved"]) / n
        )

        # Iterations
        metrics.avg_iterations_to_approval = (
            sum(r["iterations"] for r in self.generation_results) / n
        )

        # Dimension breakdown
        dimension_sums = defaultdict(float)
        for result in self.generation_results:
            for dim, score in result.get("dimension_scores", {}).items():
                dimension_sums[dim] += score

        metrics.avg_no_misleading = dimension_sums.get("no_misleading", 0) / n
        metrics.avg_chart_type_fit = dimension_sums.get("chart_type_fit", 0) / n
        metrics.avg_visual_clarity = dimension_sums.get("visual_clarity", 0) / n
        metrics.avg_data_ink_ratio = dimension_sums.get("data_ink_ratio", 0) / n
        metrics.avg_aesthetic = dimension_sums.get("aesthetic", 0) / n
        metrics.avg_accessibility = dimension_sums.get("accessibility", 0) / n

        # Chart type distribution
        type_counts = defaultdict(int)
        for result in self.generation_results:
            type_counts[result["chart_type"]] += 1

        for chart_type, count in type_counts.items():
            metrics.chart_type_distribution[chart_type] = count / n

        # Timing
        times = [
            r["generation_time_ms"]
            for r in self.generation_results
            if r["generation_time_ms"]
        ]
        if times:
            metrics.avg_generation_time_ms = sum(times) / len(times)

        return metrics

    def calculate_adversarial_metrics(self) -> AdversarialMetrics:
        """Calculate adversarial training metrics."""
        if not self.adversarial_results:
            return AdversarialMetrics()

        metrics = AdversarialMetrics()
        n = len(self.adversarial_results)

        # Win rates
        metrics.red_win_rate = (
            sum(1 for r in self.adversarial_results if r["red_won"]) / n
        )

        metrics.blue_win_rate = (
            sum(1 for r in self.adversarial_results if r["blue_won"]) / n
        )

        metrics.draw_rate = sum(1 for r in self.adversarial_results if r["draw"]) / n

        # Attack type distribution
        type_counts = defaultdict(int)
        for result in self.adversarial_results:
            if result["attack_type"]:
                type_counts[result["attack_type"]] += 1

        total_attacks = sum(type_counts.values())
        if total_attacks > 0:
            for attack_type, count in type_counts.items():
                metrics.attack_type_distribution[attack_type] = count / total_attacks

        # Severity distribution
        severity_buckets = {"low": 0, "medium": 0, "high": 0}
        for result in self.adversarial_results:
            if result["severity"] is not None:
                if result["severity"] < 0.33:
                    severity_buckets["low"] += 1
                elif result["severity"] < 0.66:
                    severity_buckets["medium"] += 1
                else:
                    severity_buckets["high"] += 1

        total_sev = sum(severity_buckets.values())
        if total_sev > 0:
            for bucket, count in severity_buckets.items():
                metrics.severity_distribution[bucket] = count / total_sev

        # Nash equilibrium distance (ideal: 50-50)
        metrics.nash_distance = abs(metrics.red_win_rate - 0.5)

        # Sophistication levels (based on severity success)
        high_sev_attacks = [
            r
            for r in self.adversarial_results
            if r["severity"] and r["severity"] >= 0.7
        ]
        if high_sev_attacks:
            metrics.red_sophistication_level = sum(
                1 for r in high_sev_attacks if r["red_won"]
            ) / len(high_sev_attacks)

        # Blue sensitivity (detecting low severity)
        low_sev_attacks = [
            r
            for r in self.adversarial_results
            if r["severity"] and r["severity"] <= 0.3
        ]
        if low_sev_attacks:
            metrics.blue_sensitivity_level = sum(
                1 for r in low_sev_attacks if r["blue_won"]
            ) / len(low_sev_attacks)

        return metrics

    def get_all_metrics(self) -> Dict[str, Any]:
        """Get all calculated metrics."""
        return {
            "detection": self.calculate_detection_metrics().to_dict(),
            "generation": self.calculate_generation_metrics().to_dict(),
            "adversarial": self.calculate_adversarial_metrics().to_dict(),
        }
