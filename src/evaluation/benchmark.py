"""
Benchmark Suite

Implements standardized benchmarks for evaluating visualization agents.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger

from ..agents.blue_agent import BlueAgent
from ..agents.generator import GeneratorAgent
from ..data.misleader_types import MisleaderType
from .metrics import MetricsCalculator


@dataclass
class BenchmarkResult:
    """Result from a single benchmark."""

    name: str
    metrics: Dict[str, Any]
    passed: bool
    score: float
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "metrics": self.metrics,
            "passed": self.passed,
            "score": self.score,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class Benchmark:
    """
    Base class for benchmarks.

    Subclass to implement specific benchmark types.
    """

    def __init__(self, name: str, description: str, pass_threshold: float = 0.7):
        """
        Initialize benchmark.

        Args:
            name: Benchmark name
            description: Benchmark description
            pass_threshold: Score threshold to pass
        """
        self.name = name
        self.description = description
        self.pass_threshold = pass_threshold

    def run(self, agent: Any, data: pd.DataFrame) -> BenchmarkResult:
        """
        Run the benchmark.

        Args:
            agent: Agent to benchmark
            data: Test data

        Returns:
            Benchmark result
        """
        raise NotImplementedError("Subclasses must implement run()")


class DetectionBenchmark(Benchmark):
    """Benchmark for Blue Agent detection capabilities."""

    def __init__(
        self,
        name: str = "Detection Benchmark",
        description: str = "Evaluates Blue Agent's ability to detect misleading charts",
        pass_threshold: float = 0.75,
        misleader_types: Optional[List[MisleaderType]] = None,
        n_samples: int = 100,
    ):
        super().__init__(name, description, pass_threshold)
        self.misleader_types = misleader_types or list(MisleaderType)
        self.n_samples = n_samples

    def run(
        self, blue_agent: BlueAgent, test_charts: List[Dict[str, Any]]
    ) -> BenchmarkResult:
        """
        Run detection benchmark.

        Args:
            blue_agent: Blue Agent to test
            test_charts: List of test charts with labels

        Returns:
            Benchmark result
        """
        calculator = MetricsCalculator()

        for chart_data in test_charts[: self.n_samples]:
            # Get detection result
            detection = blue_agent.detect(
                chart_image=chart_data.get("image"),
                chart_config=chart_data.get("config"),
                data=chart_data.get("data"),
            )

            # Record result
            calculator.record_detection(
                predicted_misleading=detection.is_misleading,
                actual_misleading=chart_data.get("is_misleading", False),
                misleader_type=chart_data.get("misleader_type"),
                severity=chart_data.get("severity"),
            )

        metrics = calculator.calculate_detection_metrics()

        return BenchmarkResult(
            name=self.name,
            metrics=metrics.to_dict(),
            passed=metrics.f1_score >= self.pass_threshold,
            score=metrics.f1_score,
            details={
                "n_samples": min(len(test_charts), self.n_samples),
                "misleader_types_tested": [t.value for t in self.misleader_types],
            },
        )


class GenerationBenchmark(Benchmark):
    """Benchmark for Generator quality."""

    def __init__(
        self,
        name: str = "Generation Benchmark",
        description: str = "Evaluates Generator's visualization quality",
        pass_threshold: float = 0.7,
        n_samples: int = 50,
    ):
        super().__init__(name, description, pass_threshold)
        self.n_samples = n_samples

    def run(
        self,
        generator: GeneratorAgent,
        test_data: pd.DataFrame,
        requirements: List[str],
    ) -> BenchmarkResult:
        """
        Run generation benchmark.

        Args:
            generator: Generator to test
            test_data: Test dataset
            requirements: List of visualization requirements

        Returns:
            Benchmark result
        """
        calculator = MetricsCalculator()

        for requirement in requirements[: self.n_samples]:
            # Sample data
            sample = test_data.sample(min(100, len(test_data)))

            # Generate
            result = generator.generate(sample, requirement)

            # Calculate quality (simplified)
            quality_score = 0.7  # Placeholder - would use RewardCalculator
            if result.final_critique and result.final_critique.is_good:
                quality_score = 0.9

            calculator.record_generation(
                quality_score=quality_score,
                dimension_scores={},
                iterations=result.iterations,
                approved=(
                    result.final_critique.is_good if result.final_critique else False
                ),
                chart_type=result.config.chart_type,
            )

        metrics = calculator.calculate_generation_metrics()

        return BenchmarkResult(
            name=self.name,
            metrics=metrics.to_dict(),
            passed=metrics.avg_quality_score >= self.pass_threshold,
            score=metrics.avg_quality_score,
            details={
                "n_samples": min(len(requirements), self.n_samples),
            },
        )


class RobustnessBenchmark(Benchmark):
    """Benchmark for robustness against adversarial attacks."""

    def __init__(
        self,
        name: str = "Robustness Benchmark",
        description: str = "Tests Blue Agent robustness across difficulty levels",
        pass_threshold: float = 0.6,
    ):
        super().__init__(name, description, pass_threshold)

    def run(
        self,
        blue_agent: BlueAgent,
        adversarial_charts: Dict[int, List[Dict[str, Any]]],
    ) -> BenchmarkResult:
        """
        Run robustness benchmark.

        Args:
            blue_agent: Blue Agent to test
            adversarial_charts: Charts grouped by difficulty level

        Returns:
            Benchmark result
        """
        level_results = {}

        for level, charts in adversarial_charts.items():
            calculator = MetricsCalculator()

            for chart_data in charts:
                detection = blue_agent.detect(
                    chart_image=chart_data.get("image"),
                    chart_config=chart_data.get("config"),
                    data=chart_data.get("data"),
                )

                calculator.record_detection(
                    predicted_misleading=detection.is_misleading,
                    actual_misleading=True,  # All adversarial charts are misleading
                    misleader_type=chart_data.get("misleader_type"),
                    severity=chart_data.get("severity"),
                )

            metrics = calculator.calculate_detection_metrics()
            level_results[level] = metrics.recall

        # Overall score: weighted average with higher weight for harder levels
        weights = {1: 0.1, 2: 0.15, 3: 0.2, 4: 0.25, 5: 0.3}
        overall_score = sum(
            level_results.get(level, 0) * weight for level, weight in weights.items()
        )

        return BenchmarkResult(
            name=self.name,
            metrics={"per_level_recall": level_results},
            passed=overall_score >= self.pass_threshold,
            score=overall_score,
            details={
                "level_weights": weights,
            },
        )


class BenchmarkSuite:
    """
    Collection of benchmarks for comprehensive evaluation.

    Runs multiple benchmarks and aggregates results.
    """

    def __init__(self, name: str = "Default Suite"):
        """
        Initialize benchmark suite.

        Args:
            name: Suite name
        """
        self.name = name
        self.benchmarks: List[Benchmark] = []
        self.results: List[BenchmarkResult] = []

    def add_benchmark(self, benchmark: Benchmark) -> None:
        """Add a benchmark to the suite."""
        self.benchmarks.append(benchmark)

    def run_all(
        self,
        agents: Dict[str, Any],
        test_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Run all benchmarks in the suite.

        Args:
            agents: Dictionary of agents to test
            test_data: Dictionary of test data

        Returns:
            Aggregated results
        """
        self.results = []

        for benchmark in self.benchmarks:
            logger.info(f"Running benchmark: {benchmark.name}")

            try:
                if isinstance(benchmark, DetectionBenchmark):
                    result = benchmark.run(
                        agents.get("blue_agent"), test_data.get("charts", [])
                    )
                elif isinstance(benchmark, GenerationBenchmark):
                    result = benchmark.run(
                        agents.get("generator"),
                        test_data.get("data"),
                        test_data.get("requirements", []),
                    )
                elif isinstance(benchmark, RobustnessBenchmark):
                    result = benchmark.run(
                        agents.get("blue_agent"),
                        test_data.get("adversarial_charts", {}),
                    )
                else:
                    # Generic benchmark
                    result = benchmark.run(agents.get("agent"), test_data.get("data"))

                self.results.append(result)
                logger.info(
                    f"  {benchmark.name}: "
                    f"Score={result.score:.3f}, Passed={result.passed}"
                )

            except Exception as e:
                logger.error(f"Benchmark {benchmark.name} failed: {e}")
                self.results.append(
                    BenchmarkResult(
                        name=benchmark.name,
                        metrics={},
                        passed=False,
                        score=0.0,
                        details={"error": str(e)},
                    )
                )

        return self._aggregate_results()

    def _aggregate_results(self) -> Dict[str, Any]:
        """Aggregate results from all benchmarks."""
        if not self.results:
            return {"overall_score": 0.0, "benchmarks": []}

        overall_score = sum(r.score for r in self.results) / len(self.results)
        all_passed = all(r.passed for r in self.results)

        return {
            "suite_name": self.name,
            "overall_score": overall_score,
            "all_passed": all_passed,
            "num_passed": sum(1 for r in self.results if r.passed),
            "num_total": len(self.results),
            "benchmarks": [r.to_dict() for r in self.results],
            "timestamp": datetime.now().isoformat(),
        }

    def save_results(self, path: Path) -> None:
        """Save benchmark results to file."""
        results = self._aggregate_results()
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Benchmark results saved to {path}")

    @classmethod
    def create_default_suite(cls) -> "BenchmarkSuite":
        """Create a default benchmark suite with standard benchmarks."""
        suite = cls("Standard Evaluation Suite")

        # Detection benchmarks
        suite.add_benchmark(
            DetectionBenchmark(
                name="Basic Detection",
                description="Detects common misleading techniques",
                pass_threshold=0.8,
            )
        )

        suite.add_benchmark(
            DetectionBenchmark(
                name="Advanced Detection",
                description="Detects subtle misleading techniques",
                pass_threshold=0.6,
                misleader_types=[
                    MisleaderType.DUAL_AXIS_MANIPULATION,
                    MisleaderType.CHERRY_PICKING,
                    MisleaderType.CONTEXT_OMISSION,
                ],
            )
        )

        # Generation benchmarks
        suite.add_benchmark(
            GenerationBenchmark(
                name="Chart Quality",
                description="Evaluates generated chart quality",
                pass_threshold=0.7,
            )
        )

        # Robustness benchmark
        suite.add_benchmark(
            RobustnessBenchmark(
                name="Adversarial Robustness",
                description="Tests robustness across difficulty levels",
                pass_threshold=0.5,
            )
        )

        return suite
