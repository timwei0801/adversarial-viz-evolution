"""
Statistical Tests for Multi-Seed Experiment Analysis

Provides rigorous statistical analysis including:
- Descriptive statistics with confidence intervals
- Paired comparisons (t-test / Wilcoxon) with effect sizes
- Multi-group comparisons (ANOVA / Kruskal-Wallis) with post-hoc tests
- Multi-seed result aggregation

Issue #32: 實驗統計嚴謹度強化
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class DescriptiveStats:
    """Descriptive statistics for a set of values."""

    metric: str
    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    n: int
    values: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "mean": self.mean,
            "std": self.std,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "n": self.n,
        }

    def format(self) -> str:
        """Format as 'mean ± std [CI_lower, CI_upper]'."""
        return (
            f"{self.mean:.4f} ± {self.std:.4f} "
            f"[{self.ci_lower:.4f}, {self.ci_upper:.4f}]"
        )


@dataclass
class ComparisonResult:
    """Result of a statistical comparison between two groups."""

    comparison: str
    test: str
    statistic: float
    p_value: float
    significant: bool
    cohens_d: float
    effect_size: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "comparison": self.comparison,
            "test": self.test,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 4),
            "significant": self.significant,
            "cohens_d": round(self.cohens_d, 4),
            "effect_size": self.effect_size,
        }

    def format_p(self) -> str:
        """Format p-value with significance stars."""
        if self.p_value < 0.001:
            return f"{self.p_value:.4f}***"
        elif self.p_value < 0.01:
            return f"{self.p_value:.4f}**"
        elif self.p_value < 0.05:
            return f"{self.p_value:.4f}*"
        return f"{self.p_value:.4f}"


@dataclass
class MultiGroupResult:
    """Result of a multi-group statistical comparison."""

    test: str
    statistic: float
    p_value: float
    significant: bool
    groups: Dict[str, DescriptiveStats]
    post_hoc: Optional[List[ComparisonResult]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "test": self.test,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 4),
            "significant": self.significant,
            "groups": {name: s.to_dict() for name, s in self.groups.items()},
        }
        if self.post_hoc:
            result["post_hoc"] = [c.to_dict() for c in self.post_hoc]
        return result


def report_with_ci(
    values: List[float], name: str, confidence: float = 0.95
) -> DescriptiveStats:
    """Report mean ± std with confidence interval.

    Args:
        values: List of metric values from multiple seeds.
        name: Name of the metric.
        confidence: Confidence level for CI (default 0.95).

    Returns:
        DescriptiveStats with mean, std, and CI bounds.
    """
    from scipy import stats

    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n > 1:
        se = std / np.sqrt(n)
        ci = stats.t.interval(confidence, df=n - 1, loc=mean, scale=se)
        ci_lower, ci_upper = float(ci[0]), float(ci[1])
    else:
        ci_lower, ci_upper = mean, mean

    return DescriptiveStats(
        metric=name,
        mean=round(mean, 4),
        std=round(std, 4),
        ci_lower=round(ci_lower, 4),
        ci_upper=round(ci_upper, 4),
        n=n,
        values=values,
    )


def paired_comparison(
    group_a: List[float],
    group_b: List[float],
    name_a: str,
    name_b: str,
) -> ComparisonResult:
    """Paired comparison of two groups with automatic test selection.

    Uses Shapiro-Wilk to check normality:
    - Normal → paired t-test
    - Non-normal → Wilcoxon signed-rank

    Also computes Cohen's d for effect size.

    Args:
        group_a: Values from group A.
        group_b: Values from group B.
        name_a: Label for group A.
        name_b: Label for group B.

    Returns:
        ComparisonResult with test details and effect size.
    """
    from scipy import stats

    a = np.array(group_a, dtype=float)
    b = np.array(group_b, dtype=float)

    if len(a) != len(b):
        raise ValueError(
            f"Groups must have equal length for paired test: " f"{len(a)} vs {len(b)}"
        )

    if len(a) < 3:
        # Too few samples for normality test, use t-test as default
        t_stat, p_value = stats.ttest_rel(a, b)
        test_name = "paired t-test (n<3, no normality check)"
    else:
        # Shapiro-Wilk normality test on differences
        diff = a - b
        _, p_normal = stats.shapiro(diff)

        if p_normal > 0.05:
            t_stat, p_value = stats.ttest_rel(a, b)
            test_name = "paired t-test"
        else:
            t_stat, p_value = stats.wilcoxon(a, b)
            test_name = "Wilcoxon signed-rank"

    # Cohen's d
    diff = a - b
    diff_std = float(np.std(diff, ddof=1)) if len(diff) > 1 else 1.0
    cohens_d = float(np.mean(diff) / diff_std) if diff_std > 0 else 0.0

    return ComparisonResult(
        comparison=f"{name_a} vs {name_b}",
        test=test_name,
        statistic=round(float(t_stat), 4),
        p_value=round(float(p_value), 4),
        significant=float(p_value) < 0.05,
        cohens_d=round(cohens_d, 4),
        effect_size=_interpret_cohens_d(cohens_d),
    )


def independent_comparison(
    group_a: List[float],
    group_b: List[float],
    name_a: str,
    name_b: str,
) -> ComparisonResult:
    """Independent (unpaired) comparison of two groups.

    Uses Shapiro-Wilk to check normality:
    - Normal → independent t-test
    - Non-normal → Mann-Whitney U

    Args:
        group_a: Values from group A.
        group_b: Values from group B.
        name_a: Label for group A.
        name_b: Label for group B.

    Returns:
        ComparisonResult with test details and effect size.
    """
    from scipy import stats

    a = np.array(group_a, dtype=float)
    b = np.array(group_b, dtype=float)

    if len(a) < 3 or len(b) < 3:
        t_stat, p_value = stats.ttest_ind(a, b)
        test_name = "independent t-test (n<3, no normality check)"
    else:
        _, p_normal_a = stats.shapiro(a)
        _, p_normal_b = stats.shapiro(b)

        if p_normal_a > 0.05 and p_normal_b > 0.05:
            t_stat, p_value = stats.ttest_ind(a, b)
            test_name = "independent t-test"
        else:
            t_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
            test_name = "Mann-Whitney U"

    # Cohen's d (pooled)
    pooled_std = float(
        np.sqrt(
            ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
            / (len(a) + len(b) - 2)
        )
    )
    cohens_d = float((np.mean(a) - np.mean(b)) / pooled_std) if pooled_std > 0 else 0.0

    return ComparisonResult(
        comparison=f"{name_a} vs {name_b}",
        test=test_name,
        statistic=round(float(t_stat), 4),
        p_value=round(float(p_value), 4),
        significant=float(p_value) < 0.05,
        cohens_d=round(cohens_d, 4),
        effect_size=_interpret_cohens_d(cohens_d),
    )


def multi_group_comparison(
    groups: Dict[str, List[float]],
) -> MultiGroupResult:
    """Multi-group comparison with automatic test selection.

    Uses Shapiro-Wilk to check normality of all groups:
    - All normal → one-way ANOVA
    - Any non-normal → Kruskal-Wallis

    If significant and > 2 groups, performs pairwise post-hoc comparisons.

    Args:
        groups: Dict mapping group names to value lists.

    Returns:
        MultiGroupResult with omnibus test and optional post-hoc.
    """
    from scipy import stats

    if len(groups) < 2:
        raise ValueError("Need at least 2 groups for comparison")

    values_list = list(groups.values())
    names = list(groups.keys())

    # Check normality for all groups
    all_normal = True
    for vals in values_list:
        if len(vals) >= 3:
            _, p_normal = stats.shapiro(vals)
            if p_normal <= 0.05:
                all_normal = False
                break
        # If too few samples, assume normal

    if all_normal:
        f_stat, p_value = stats.f_oneway(*values_list)
        test_name = "one-way ANOVA"
    else:
        f_stat, p_value = stats.kruskal(*values_list)
        test_name = "Kruskal-Wallis"

    # Descriptive stats for each group
    group_stats = {name: report_with_ci(vals, name) for name, vals in groups.items()}

    result = MultiGroupResult(
        test=test_name,
        statistic=round(float(f_stat), 4),
        p_value=round(float(p_value), 4),
        significant=float(p_value) < 0.05,
        groups=group_stats,
    )

    # Post-hoc pairwise comparisons if significant and > 2 groups
    if result.significant and len(groups) > 2:
        post_hoc = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                comp = independent_comparison(
                    groups[names[i]], groups[names[j]], names[i], names[j]
                )
                post_hoc.append(comp)
        result.post_hoc = post_hoc

    return result


def aggregate_multi_seed_results(
    runs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate results from multiple seed runs.

    Extracts key metrics from each run and computes descriptive statistics.

    Args:
        runs: List of result dicts from individual seed runs.

    Returns:
        Dict with aggregated statistics for each metric.
    """
    if not runs:
        return {}

    # Extract final metrics from each run
    final_metrics: Dict[str, List[float]] = {
        "blue_accuracy": [],
        "red_win_rate": [],
        "blue_precision": [],
        "blue_recall": [],
        "convergence_epoch": [],
        "total_epochs": [],
    }

    for run in runs:
        results = run.get("results", {})

        # Final blue accuracy
        blue_acc = results.get("blue_accuracy", [])
        if blue_acc:
            final_metrics["blue_accuracy"].append(blue_acc[-1])

        # Final red win rate
        red_wr = results.get("red_win_rate", [])
        if red_wr:
            final_metrics["red_win_rate"].append(red_wr[-1])

        # Final blue precision
        precision = results.get("blue_precision", [])
        if precision:
            final_metrics["blue_precision"].append(precision[-1])

        # Final blue recall
        recall = results.get("blue_recall", [])
        if recall:
            final_metrics["blue_recall"].append(recall[-1])

        # Convergence epoch (first epoch where accuracy >= 0.8)
        for i, acc in enumerate(blue_acc):
            if acc >= 0.8:
                final_metrics["convergence_epoch"].append(float(i))
                break

        # Total epochs trained
        epochs = results.get("epochs", [])
        if epochs:
            final_metrics["total_epochs"].append(float(len(epochs)))

    # Compute descriptive stats for each metric
    aggregated = {}
    for metric_name, values in final_metrics.items():
        if values:
            aggregated[metric_name] = report_with_ci(values, metric_name)

    return aggregated


def aggregate_training_curves(
    runs: List[Dict[str, Any]],
) -> Dict[str, Dict[str, List[float]]]:
    """Aggregate training curves across seeds for mean ± std plotting.

    Aligns curves to the shortest run's epoch count.

    Args:
        runs: List of result dicts from individual seed runs.

    Returns:
        Dict with 'epochs', 'mean', 'std', 'upper', 'lower' for each metric.
    """
    if not runs:
        return {}

    metrics_to_aggregate = ["blue_accuracy", "red_win_rate"]
    result = {}

    for metric in metrics_to_aggregate:
        curves = []
        for run in runs:
            values = run.get("results", {}).get(metric, [])
            if values:
                curves.append(values)

        if not curves:
            continue

        # Align to shortest curve
        min_len = min(len(c) for c in curves)
        aligned = np.array([c[:min_len] for c in curves])

        mean_curve = np.mean(aligned, axis=0).tolist()
        std_curve = (
            np.std(aligned, axis=0, ddof=1).tolist()
            if len(curves) > 1
            else [0.0] * min_len
        )

        result[metric] = {
            "epochs": list(range(min_len)),
            "mean": mean_curve,
            "std": std_curve,
            "upper": (np.array(mean_curve) + np.array(std_curve)).tolist(),
            "lower": (np.array(mean_curve) - np.array(std_curve)).tolist(),
        }

    return result


def _interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size magnitude.

    Args:
        d: Cohen's d value.

    Returns:
        Human-readable effect size label.
    """
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def generate_statistical_report(
    groups: Dict[str, List[Dict[str, Any]]],
    metric: str = "blue_accuracy",
    baseline_name: Optional[str] = None,
) -> str:
    """Generate a formatted statistical comparison report.

    Args:
        groups: Dict mapping group names to lists of run results.
        metric: Which metric to compare (default: blue_accuracy).
        baseline_name: Name of the baseline group for pairwise comparisons.

    Returns:
        Markdown-formatted report string.
    """
    lines = [
        f"## Statistical Analysis: {metric}",
        "",
        f"| Configuration | {metric} (mean±std) | 95% CI | vs Baseline p | Effect Size |",
        "|---------------|---------------------|--------|---------------|-------------|",
    ]

    # Extract final metric values per group
    group_values: Dict[str, List[float]] = {}
    for name, runs in groups.items():
        values = []
        for run in runs:
            metric_list = run.get("results", {}).get(metric, [])
            if metric_list:
                values.append(metric_list[-1])
        if values:
            group_values[name] = values

    if not group_values:
        return "No data available for statistical analysis."

    # Determine baseline
    if baseline_name is None:
        baseline_name = list(group_values.keys())[0]

    baseline_values = group_values.get(baseline_name, [])

    for name, values in group_values.items():
        stats = report_with_ci(values, name)

        if name == baseline_name:
            p_str = "—"
            effect_str = "—"
        elif baseline_values and len(values) >= 2 and len(baseline_values) >= 2:
            comp = independent_comparison(values, baseline_values, name, baseline_name)
            p_str = comp.format_p()
            effect_str = f"{comp.cohens_d:.2f} ({comp.effect_size})"
        else:
            p_str = "N/A"
            effect_str = "N/A"

        lines.append(
            f"| {name} | {stats.mean:.4f} ± {stats.std:.4f} | "
            f"[{stats.ci_lower:.4f}, {stats.ci_upper:.4f}] | "
            f"{p_str} | {effect_str} |"
        )

    lines.append("")

    # Omnibus test if > 2 groups
    if len(group_values) > 2:
        omni = multi_group_comparison(group_values)
        lines.append(
            f"**Omnibus test**: {omni.test}, "
            f"statistic={omni.statistic:.4f}, "
            f"p={omni.p_value:.4f}"
        )
        if omni.significant:
            lines.append("  → Significant difference across groups")
        else:
            lines.append("  → No significant difference across groups")

    return "\n".join(lines)
