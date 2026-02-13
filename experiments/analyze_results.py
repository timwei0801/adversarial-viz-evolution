#!/usr/bin/env python
"""
Experiment Results Analyzer

Analyzes and visualizes results from Phase 1 adversarial training experiments.

Usage:
    python analyze_results.py --exp 1                    # Analyze experiment 1 results
    python analyze_results.py --exp 2 --compare          # Compare curriculum variants
    python analyze_results.py --exp 4 --top 5            # Show top 5 hyperparameter configs
    python analyze_results.py --all --report             # Generate full report

Issue #14: Phase 1 實驗與調優
"""

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np  # noqa: E402


@dataclass
class ExperimentResult:
    """Structured experiment result."""

    name: str
    variant: Optional[str]
    timestamp: str
    duration: float
    epochs: List[int]
    blue_accuracy: List[float]
    red_win_rate: List[float]
    curriculum_level: List[Optional[int]]
    config: Dict[str, Any]
    raw_data: Dict[str, Any]
    seed: Optional[int] = None


@dataclass
class MultiSeedResult:
    """Aggregated result from multiple seed runs."""

    name: str
    variant: Optional[str]
    seeds: List[int]
    n_runs: int
    runs: List[ExperimentResult]
    raw_data: Dict[str, Any]


class ResultsAnalyzer:
    """
    Analyzer for experiment results.

    Provides:
    - Training curve visualization
    - Statistical comparisons
    - Hyperparameter analysis
    - Report generation
    """

    def __init__(self, results_dir: Optional[Path] = None):
        """
        Initialize the analyzer.

        Args:
            results_dir: Directory containing result JSON files
        """
        self.results_dir = results_dir or Path(__file__).parent / "results"
        self.output_dir = Path(__file__).parent / "analysis"
        self.output_dir.mkdir(exist_ok=True)

    def load_results(self, pattern: str = "*.json") -> List[ExperimentResult]:
        """Load all results matching the pattern."""
        results = []

        for result_file in self.results_dir.glob(pattern):
            try:
                with open(result_file, "r") as f:
                    data = json.load(f)

                result = self._parse_result(data)
                if result:
                    results.append(result)
            except Exception as e:
                logger.warning(f"Failed to load {result_file}: {e}")

        logger.info(f"Loaded {len(results)} result files")
        return results

    def _parse_result(self, data: Dict[str, Any]) -> Optional[ExperimentResult]:
        """Parse raw JSON data into ExperimentResult."""
        try:
            results_data = data.get("results", {})

            return ExperimentResult(
                name=data.get("experiment", "unknown"),
                variant=data.get("variant"),
                timestamp=data.get("start_time", ""),
                duration=data.get("duration_seconds", 0),
                epochs=results_data.get("epochs", []),
                blue_accuracy=results_data.get("blue_accuracy", []),
                red_win_rate=results_data.get("red_win_rate", []),
                curriculum_level=results_data.get("curriculum_level", []),
                config=data.get("config", {}),
                raw_data=data,
                seed=data.get("seed"),
            )
        except Exception as e:
            logger.warning(f"Failed to parse result: {e}")
            return None

    def load_multi_seed_results(
        self, pattern: str = "*_multiseed_*.json"
    ) -> List[MultiSeedResult]:
        """Load multi-seed aggregated result files.

        Args:
            pattern: Glob pattern for multi-seed files.

        Returns:
            List of MultiSeedResult objects.
        """
        results = []

        for result_file in self.results_dir.glob(pattern):
            try:
                with open(result_file, "r") as f:
                    data = json.load(f)

                if "runs" not in data or "seeds" not in data:
                    continue

                runs = []
                for run_data in data["runs"]:
                    parsed = self._parse_result(run_data)
                    if parsed:
                        runs.append(parsed)

                if runs:
                    ms_result = MultiSeedResult(
                        name=data.get("experiment", "unknown"),
                        variant=data.get("variant"),
                        seeds=data.get("seeds", []),
                        n_runs=data.get("n_runs", len(runs)),
                        runs=runs,
                        raw_data=data,
                    )
                    results.append(ms_result)
            except Exception as e:
                logger.warning(f"Failed to load multi-seed {result_file}: {e}")

        logger.info(f"Loaded {len(results)} multi-seed result files")
        return results

    def plot_training_curves(
        self,
        results: List[ExperimentResult],
        title: str = "Training Curves",
        save_path: Optional[Path] = None,
    ) -> None:
        """
        Plot training curves for multiple experiments.

        Args:
            results: List of experiment results
            title: Plot title
            save_path: Path to save the figure
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed. Skipping plot.")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Blue Accuracy
        ax1 = axes[0, 0]
        for result in results:
            label = f"{result.name}"
            if result.variant:
                label += f" ({result.variant})"
            ax1.plot(
                result.epochs,
                result.blue_accuracy,
                label=label,
                marker="o",
                markersize=3,
            )
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Blue Accuracy")
        ax1.set_title("Blue Agent Accuracy")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1.05])

        # Red Win Rate
        ax2 = axes[0, 1]
        for result in results:
            label = f"{result.name}"
            if result.variant:
                label += f" ({result.variant})"
            ax2.plot(
                result.epochs,
                result.red_win_rate,
                label=label,
                marker="o",
                markersize=3,
            )
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Red Win Rate")
        ax2.set_title("Red Agent Win Rate")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])

        # Curriculum Level
        ax3 = axes[1, 0]
        for result in results:
            if result.curriculum_level and any(
                level is not None for level in result.curriculum_level
            ):
                label = f"{result.name}"
                if result.variant:
                    label += f" ({result.variant})"
                levels = [lv if lv is not None else 0 for lv in result.curriculum_level]
                ax3.plot(result.epochs, levels, label=label, marker="s", markersize=3)
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Curriculum Level")
        ax3.set_title("Curriculum Progression")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 6])

        # Summary metrics as bar chart
        ax4 = axes[1, 1]
        names = []
        final_accuracies = []
        final_win_rates = []

        for result in results:
            name = result.name
            if result.variant:
                name += f"\n({result.variant})"
            names.append(name)
            final_accuracies.append(
                result.blue_accuracy[-1] if result.blue_accuracy else 0
            )
            final_win_rates.append(
                result.red_win_rate[-1] if result.red_win_rate else 0
            )

        x = range(len(names))
        width = 0.35
        ax4.bar(
            [i - width / 2 for i in x], final_accuracies, width, label="Blue Accuracy"
        )
        ax4.bar(
            [i + width / 2 for i in x], final_win_rates, width, label="Red Win Rate"
        )
        ax4.set_ylabel("Score")
        ax4.set_title("Final Metrics Comparison")
        ax4.set_xticks(x)
        ax4.set_xticklabels(names, rotation=45, ha="right")
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis="y")

        plt.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Plot saved to {save_path}")

        plt.close()

    def compare_experiments(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """
        Compare multiple experiment results.

        Args:
            results: List of experiment results to compare

        Returns:
            Comparison statistics
        """
        comparison = {
            "experiments": [],
            "summary": {},
        }

        for result in results:
            exp_summary = {
                "name": result.name,
                "variant": result.variant,
                "epochs": len(result.epochs),
                "duration": result.duration,
                "final_blue_accuracy": (
                    result.blue_accuracy[-1] if result.blue_accuracy else 0
                ),
                "final_red_win_rate": (
                    result.red_win_rate[-1] if result.red_win_rate else 0
                ),
                "max_blue_accuracy": (
                    max(result.blue_accuracy) if result.blue_accuracy else 0
                ),
                "min_red_win_rate": (
                    min(result.red_win_rate) if result.red_win_rate else 0
                ),
                "avg_blue_accuracy": (
                    sum(result.blue_accuracy) / len(result.blue_accuracy)
                    if result.blue_accuracy
                    else 0
                ),
                "convergence_epoch": self._find_convergence_epoch(result),
                "final_curriculum_level": (
                    result.curriculum_level[-1]
                    if result.curriculum_level and result.curriculum_level[-1]
                    else None
                ),
            }
            comparison["experiments"].append(exp_summary)

        # Calculate overall summary
        if comparison["experiments"]:
            comparison["summary"] = {
                "best_final_accuracy": max(
                    e["final_blue_accuracy"] for e in comparison["experiments"]
                ),
                "best_experiment": max(
                    comparison["experiments"], key=lambda e: e["final_blue_accuracy"]
                )["name"],
                "avg_duration": (
                    sum(e["duration"] for e in comparison["experiments"])
                    / len(comparison["experiments"])
                ),
            }

        return comparison

    def _find_convergence_epoch(
        self, result: ExperimentResult, threshold: float = 0.8
    ) -> Optional[int]:
        """Find the epoch where accuracy first exceeds threshold."""
        for i, acc in enumerate(result.blue_accuracy):
            if acc >= threshold:
                return result.epochs[i] if i < len(result.epochs) else i
        return None

    def statistical_test(
        self, results1: List[float], results2: List[float], test_type: str = "t_test"
    ) -> Dict[str, Any]:
        """
        Perform statistical test between two result sets.

        Args:
            results1: First set of results
            results2: Second set of results
            test_type: Type of test (t_test, wilcoxon, mann_whitney)

        Returns:
            Test results including p-value
        """
        try:
            from scipy import stats
        except ImportError:
            logger.warning("scipy not installed. Skipping statistical test.")
            return {"error": "scipy not installed"}

        if len(results1) < 2 or len(results2) < 2:
            return {"error": "Insufficient data for statistical test"}

        if test_type == "t_test":
            statistic, p_value = stats.ttest_ind(results1, results2)
            test_name = "Independent t-test"
        elif test_type == "wilcoxon":
            if len(results1) != len(results2):
                return {"error": "Wilcoxon test requires equal length samples"}
            statistic, p_value = stats.wilcoxon(results1, results2)
            test_name = "Wilcoxon signed-rank test"
        elif test_type == "mann_whitney":
            statistic, p_value = stats.mannwhitneyu(results1, results2)
            test_name = "Mann-Whitney U test"
        else:
            return {"error": f"Unknown test type: {test_type}"}

        return {
            "test": test_name,
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant_at_005": p_value < 0.05,
            "significant_at_001": p_value < 0.01,
        }

    def analyze_hyperparameters(
        self, results: List[ExperimentResult], top_n: int = 5
    ) -> Dict[str, Any]:
        """
        Analyze hyperparameter search results.

        Args:
            results: List of experiment results from hyperparameter search
            top_n: Number of top configurations to return

        Returns:
            Analysis including top configurations and parameter importance
        """
        # Sort by final blue accuracy
        sorted_results = sorted(
            results,
            key=lambda r: r.blue_accuracy[-1] if r.blue_accuracy else 0,
            reverse=True,
        )

        # Top N configurations
        top_configs = []
        for i, result in enumerate(sorted_results[:top_n]):
            config_summary = {
                "rank": i + 1,
                "name": result.name,
                "variant": result.variant,
                "final_blue_accuracy": (
                    result.blue_accuracy[-1] if result.blue_accuracy else 0
                ),
                "final_red_win_rate": (
                    result.red_win_rate[-1] if result.red_win_rate else 0
                ),
                "config": result.config,
            }
            top_configs.append(config_summary)

        # Parameter importance (simplified correlation analysis)
        param_importance = self._calculate_param_importance(results)

        return {
            "top_configurations": top_configs,
            "parameter_importance": param_importance,
            "total_trials": len(results),
        }

    def _calculate_param_importance(
        self, results: List[ExperimentResult]
    ) -> Dict[str, float]:
        """Calculate simplified parameter importance scores."""
        # This is a placeholder for more sophisticated analysis
        # In practice, you might use correlation or SHAP values

        importance = {}

        # Check if curriculum was used
        curriculum_results = [
            r.blue_accuracy[-1]
            for r in results
            if r.config.get("use_curriculum", True) and r.blue_accuracy
        ]
        no_curriculum_results = [
            r.blue_accuracy[-1]
            for r in results
            if not r.config.get("use_curriculum", True) and r.blue_accuracy
        ]

        if curriculum_results and no_curriculum_results:
            avg_with = sum(curriculum_results) / len(curriculum_results)
            avg_without = sum(no_curriculum_results) / len(no_curriculum_results)
            importance["use_curriculum"] = avg_with - avg_without

        return importance

    def generate_report(
        self,
        results: List[ExperimentResult],
        output_file: Optional[Path] = None,
    ) -> str:
        """
        Generate a comprehensive analysis report.

        Args:
            results: List of experiment results
            output_file: Optional path to save the report

        Returns:
            Report content as string
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        report_lines = [
            "# Phase 1 Experiment Analysis Report",
            f"\nGenerated: {timestamp}",
            f"\nTotal experiments analyzed: {len(results)}",
            "\n---\n",
        ]

        # Summary statistics
        report_lines.append("## Summary Statistics\n")

        comparison = self.compare_experiments(results)

        report_lines.append(
            "| Experiment | Variant | Final Accuracy | Final Win Rate | Convergence Epoch |"
        )
        report_lines.append(
            "|------------|---------|----------------|----------------|-------------------|"
        )

        for exp in comparison["experiments"]:
            report_lines.append(
                f"| {exp['name']} | {exp['variant'] or '-'} | "
                f"{exp['final_blue_accuracy']:.3f} | "
                f"{exp['final_red_win_rate']:.3f} | "
                f"{exp['convergence_epoch'] or 'N/A'} |"
            )

        report_lines.append("\n---\n")

        # Best configuration
        if comparison["summary"]:
            report_lines.append("## Best Configuration\n")
            report_lines.append(
                f"- **Best Experiment**: {comparison['summary']['best_experiment']}"
            )
            report_lines.append(
                f"- **Best Final Accuracy**: {comparison['summary']['best_final_accuracy']:.3f}"
            )
            report_lines.append(
                f"- **Average Duration**: {comparison['summary']['avg_duration']:.2f} seconds"
            )
            report_lines.append("\n---\n")

        # Individual experiment details
        report_lines.append("## Experiment Details\n")

        for result in results:
            report_lines.append(f"### {result.name}")
            if result.variant:
                report_lines.append(f"**Variant**: {result.variant}")
            report_lines.append(f"\n- Duration: {result.duration:.2f} seconds")
            report_lines.append(f"- Epochs: {len(result.epochs)}")

            if result.blue_accuracy:
                report_lines.append(
                    f"- Final Blue Accuracy: {result.blue_accuracy[-1]:.3f}"
                )
                report_lines.append(
                    f"- Max Blue Accuracy: {max(result.blue_accuracy):.3f}"
                )

            if result.red_win_rate:
                report_lines.append(
                    f"- Final Red Win Rate: {result.red_win_rate[-1]:.3f}"
                )
                report_lines.append(
                    f"- Min Red Win Rate: {min(result.red_win_rate):.3f}"
                )

            if result.curriculum_level and any(
                level is not None for level in result.curriculum_level
            ):
                final_level = [lv for lv in result.curriculum_level if lv is not None][
                    -1
                ]
                report_lines.append(f"- Final Curriculum Level: {final_level}")

            report_lines.append("")

        report_content = "\n".join(report_lines)

        # Save report
        if output_file is None:
            output_file = (
                self.output_dir
                / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            )

        with open(output_file, "w") as f:
            f.write(report_content)

        logger.info(f"Report saved to {output_file}")
        return report_content

    # ========== Multi-Seed Analysis Methods ==========

    def plot_multi_seed_curves(
        self,
        multi_seed_results: List[MultiSeedResult],
        title: str = "Multi-Seed Training Curves",
        save_path: Optional[Path] = None,
    ) -> None:
        """Plot training curves with shaded area (mean ± std) for multi-seed runs.

        Args:
            multi_seed_results: List of MultiSeedResult objects.
            title: Plot title.
            save_path: Path to save the figure.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed. Skipping plot.")
            return

        from experiments.analysis.statistical_tests import aggregate_training_curves

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        colors = plt.cm.tab10.colors

        for idx, ms_result in enumerate(multi_seed_results):
            label = ms_result.name
            if ms_result.variant:
                label += f" ({ms_result.variant})"
            label += f" (n={ms_result.n_runs})"

            color = colors[idx % len(colors)]

            # Aggregate curves from raw run data
            run_dicts = ms_result.raw_data.get("runs", [])
            curves = aggregate_training_curves(run_dicts)

            for metric_idx, metric in enumerate(["blue_accuracy", "red_win_rate"]):
                ax = axes[metric_idx]
                if metric in curves:
                    data = curves[metric]
                    epochs = data["epochs"]
                    mean = np.array(data["mean"])
                    std = np.array(data["std"])

                    ax.plot(epochs, mean, label=label, color=color, linewidth=2)
                    ax.fill_between(
                        epochs,
                        mean - std,
                        mean + std,
                        alpha=0.2,
                        color=color,
                    )

        # Format axes
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Blue Accuracy")
        axes[0].set_title("Blue Agent Accuracy (mean ± std)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1.05])

        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Red Win Rate")
        axes[1].set_title("Red Agent Win Rate (mean ± std)")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim([0, 1.05])

        plt.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Multi-seed plot saved to {save_path}")

        plt.close()

    def plot_box_comparison(
        self,
        multi_seed_results: List[MultiSeedResult],
        metric: str = "blue_accuracy",
        title: str = "Configuration Comparison",
        save_path: Optional[Path] = None,
    ) -> None:
        """Plot box plot comparing final metric across configurations.

        Args:
            multi_seed_results: List of MultiSeedResult objects.
            metric: Which metric to compare.
            title: Plot title.
            save_path: Path to save the figure.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed. Skipping plot.")
            return

        labels = []
        data_groups = []

        for ms_result in multi_seed_results:
            label = ms_result.name
            if ms_result.variant:
                label += f"\n({ms_result.variant})"
            labels.append(label)

            # Extract final metric from each run
            values = []
            for run in ms_result.runs:
                metric_list = getattr(run, metric, [])
                if metric_list:
                    values.append(metric_list[-1])
            data_groups.append(values)

        fig, ax = plt.subplots(figsize=(10, 6))

        bp = ax.boxplot(
            data_groups,
            labels=labels,
            patch_artist=True,
            showmeans=True,
            meanline=True,
        )

        # Color boxes
        colors = plt.cm.tab10.colors
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(colors[i % len(colors)])
            patch.set_alpha(0.6)

        # Add individual data points
        for i, values in enumerate(data_groups):
            x = np.random.normal(i + 1, 0.04, len(values))
            ax.scatter(x, values, alpha=0.7, s=30, zorder=5, color="black")

        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(
            f"{title} (n={multi_seed_results[0].n_runs if multi_seed_results else '?'} seeds)"
        )
        ax.grid(True, alpha=0.3, axis="y")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Box plot saved to {save_path}")

        plt.close()

    def generate_multi_seed_report(
        self,
        multi_seed_results: List[MultiSeedResult],
        output_file: Optional[Path] = None,
    ) -> str:
        """Generate a statistical report for multi-seed experiments.

        Args:
            multi_seed_results: List of MultiSeedResult objects.
            output_file: Optional path to save the report.

        Returns:
            Report content as string.
        """
        from experiments.analysis.statistical_tests import (
            aggregate_multi_seed_results,
            generate_statistical_report,
        )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "# Multi-Seed Experiment Analysis Report",
            f"\nGenerated: {timestamp}",
            f"\nConfigurations analyzed: {len(multi_seed_results)}",
            "",
        ]

        # Per-configuration summary
        lines.append("## Configuration Summary\n")
        lines.append(
            "| Configuration | Blue Accuracy (mean±std) | 95% CI | "
            "Red Win Rate (mean±std) | Seeds |"
        )
        lines.append(
            "|---------------|-------------------------|--------|"
            "-------------------------|-------|"
        )

        for ms_result in multi_seed_results:
            run_dicts = ms_result.raw_data.get("runs", [])
            agg = aggregate_multi_seed_results(run_dicts)

            name = ms_result.name
            if ms_result.variant:
                name += f" ({ms_result.variant})"

            blue = agg.get("blue_accuracy")
            red = agg.get("red_win_rate")

            blue_str = f"{blue.mean:.4f} ± {blue.std:.4f}" if blue else "N/A"
            blue_ci = f"[{blue.ci_lower:.4f}, {blue.ci_upper:.4f}]" if blue else "N/A"
            red_str = f"{red.mean:.4f} ± {red.std:.4f}" if red else "N/A"

            lines.append(
                f"| {name} | {blue_str} | {blue_ci} | "
                f"{red_str} | {ms_result.n_runs} |"
            )

        lines.append("")

        # Statistical comparison (if multiple configs)
        if len(multi_seed_results) >= 2:
            groups = {}
            for ms_result in multi_seed_results:
                group_name = ms_result.name
                if ms_result.variant:
                    group_name += f" ({ms_result.variant})"
                groups[group_name] = ms_result.raw_data.get("runs", [])

            stat_report = generate_statistical_report(groups, metric="blue_accuracy")
            lines.append(stat_report)
            lines.append("")

        report_content = "\n".join(lines)

        if output_file is None:
            output_file = (
                self.output_dir
                / f"multiseed_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            )

        with open(output_file, "w") as f:
            f.write(report_content)

        logger.info(f"Multi-seed report saved to {output_file}")
        return report_content


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Analyze Phase 1 experiment results")
    parser.add_argument(
        "--exp",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Analyze specific experiment (1-5)",
    )
    parser.add_argument(
        "--multi-seed",
        action="store_true",
        help="Analyze multi-seed experiment results",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze all experiments",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare variants (for exp 2 and 3)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of top configurations to show (for exp 4)",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate comprehensive report",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate training curve plots",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for report",
    )

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",
    )

    # Initialize analyzer
    analyzer = ResultsAnalyzer()

    # Load results
    if args.exp:
        pattern = f"exp{args.exp}_*.json"
    else:
        pattern = "*.json"

    results = analyzer.load_results(pattern)

    if not results:
        logger.warning("No results found to analyze")
        return

    # Perform analysis
    if args.compare and args.exp in [2, 3]:
        comparison = analyzer.compare_experiments(results)
        print(json.dumps(comparison, indent=2))

    if args.exp == 4:
        hp_analysis = analyzer.analyze_hyperparameters(results, top_n=args.top)
        print("\nTop Configurations:")
        for config in hp_analysis["top_configurations"]:
            print(
                f"  #{config['rank']}: {config['variant']} - Accuracy: {config['final_blue_accuracy']:.3f}"
            )

    if args.plot:
        plot_path = (
            analyzer.output_dir
            / f"training_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        analyzer.plot_training_curves(results, save_path=plot_path)

    if args.report or args.all:
        output_path = Path(args.output) if args.output else None
        report = analyzer.generate_report(results, output_file=output_path)
        print("\n" + "=" * 60)
        print(report)

    # Multi-seed analysis
    if args.multi_seed:
        if args.exp:
            ms_pattern = f"exp*{args.exp}*_multiseed_*.json"
        else:
            ms_pattern = "*_multiseed_*.json"

        ms_results = analyzer.load_multi_seed_results(ms_pattern)

        if ms_results:
            # Generate report
            ms_report = analyzer.generate_multi_seed_report(ms_results)
            print("\n" + "=" * 60)
            print(ms_report)

            if args.plot:
                # Shaded area training curves
                curve_path = (
                    analyzer.output_dir
                    / f"multiseed_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                )
                analyzer.plot_multi_seed_curves(ms_results, save_path=curve_path)

                # Box plot comparison
                box_path = (
                    analyzer.output_dir
                    / f"multiseed_boxplot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                )
                analyzer.plot_box_comparison(ms_results, save_path=box_path)
        else:
            logger.warning("No multi-seed results found")

    logger.info("Analysis completed!")


if __name__ == "__main__":
    main()
