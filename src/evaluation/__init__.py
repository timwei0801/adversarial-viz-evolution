"""
Evaluation Module

Contains evaluation metrics, benchmarking tools, and external benchmark loaders.
"""

from .benchmark import Benchmark, BenchmarkResult, BenchmarkSuite
from .benchmarks import (
    BenchmarkDataset,
    BenchmarkSample,
    HTPDataset,
    MisleadingChartQADataset,
    MisvizDataset,
)
from .metrics import (
    AdversarialMetrics,
    DetectionMetrics,
    GenerationMetrics,
    MetricsCalculator,
)
from .transfer_test import (
    TransferTestReport,
    TransferTestResult,
    evaluate_on_benchmark,
    run_transfer_test,
)

__all__ = [
    "MetricsCalculator",
    "DetectionMetrics",
    "GenerationMetrics",
    "AdversarialMetrics",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkSuite",
    "BenchmarkDataset",
    "BenchmarkSample",
    "MisvizDataset",
    "MisleadingChartQADataset",
    "HTPDataset",
    "TransferTestResult",
    "TransferTestReport",
    "evaluate_on_benchmark",
    "run_transfer_test",
]
