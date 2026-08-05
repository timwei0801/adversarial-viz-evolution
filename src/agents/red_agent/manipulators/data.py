"""
Data Layer Manipulators (修6, v10B)

Manipulators that modify the underlying DataFrame (not just ChartConfig)
to create misleading visualizations via data selection/transformation.

Five types:
- CherryPickingManipulator: Selectively drop unfavorable rows
- OutlierHidingManipulator: Remove outliers via IQR
- BaselineManipulator: Shift values to create false reference point
- BinningManipulator: Manipulate histogram bin count to distort distribution
- AggregationDeceptionManipulator: Use mean instead of median for skewed data

API contract:
- Each class implements the standard BaseManipulator.apply(config, data, severity)
  for backward compat (returns modified_config, ManipulationResult with data=None).
- Additionally implements apply_with_data(config, data, severity) which returns
  (modified_config, modified_data, ManipulationResult) — the canonical path
  used by agent.py when data mutation is needed.
"""

import math
from typing import (  # noqa: F401 (Any/Dict used by pre-existing methods)
    Any,
    Dict,
    Optional,
    Tuple,
)

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig
from src.data.misleader_types import MisleaderType

from .base import BaseManipulator, ManipulationResult


def _get_value_column(config: ChartConfig, data: pd.DataFrame) -> Optional[str]:
    """Return the y-axis data column name, falling back to the first numeric column."""
    # Try config.y_field (top-level attribute on ChartConfig)
    y_field = getattr(config, "y_field", None)
    if y_field and y_field in data.columns:
        return y_field

    # Try config.y_axis.field
    y_axis = getattr(config, "y_axis", None)
    if y_axis is not None:
        field = getattr(y_axis, "field", None)
        if field and field in data.columns:
            return field

    # Fallback: first numeric column
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            return col

    return None


class CherryPickingManipulator(BaseManipulator):
    """
    Selectively drop unfavorable rows to support a narrative.

    Keeps only rows with values ABOVE the median, creating a rosy picture
    of the data. Severity controls the aggressiveness of the selection.
    """

    misleader_type = MisleaderType.CHERRY_PICKING
    name = "Cherry Picking"
    description = "Selectively keep favorable data points to mislead"
    applicable_chart_types = ["all"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Applicable when we have enough rows and a numeric value column."""
        if len(data) < 6:
            return False
        return _get_value_column(config, data) is not None

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Standard BaseManipulator interface — config-only view (data unchanged)."""
        # For backward compat: return config as-is, result records the intent.
        # The real data mutation happens in apply_with_data().
        value_col = _get_value_column(config, data)
        if value_col is None or len(data) < 6:
            return config, self._create_failure_result(
                "no suitable value column or too few rows"
            )

        severity = self.clamp_severity(severity)
        # Estimate how many rows would be dropped (for the result record).
        threshold = data[value_col].quantile(0.5)
        n_would_keep = int((data[value_col] > threshold).sum())
        n_would_drop = len(data) - n_would_keep

        return config, self._create_success_result(
            severity=severity,
            original={"n_rows": len(data), "value_column": value_col},
            modified={"n_rows": n_would_keep, "rows_dropped": n_would_drop},
            description=(
                f"Cherry picking: would drop {n_would_drop} rows "
                f"below median of '{value_col}'"
            ),
        )

    def apply_with_data(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, pd.DataFrame, ManipulationResult]:
        """
        Apply cherry picking — mutates data, returns (config, modified_data, result).

        Drops rows with values below the median (keeps top half).
        Severity controls aggressiveness via drop_ratio.
        """
        value_col = _get_value_column(config, data)
        if value_col is None or len(data) < 6:
            result = self._create_failure_result(
                "no suitable value column or too few rows"
            )
            return config, data, result

        severity = self.clamp_severity(severity)

        # severity [0.5, 1.0] → drop more aggressively (keep 50%→30% of data)
        # We keep rows above a quantile threshold that rises with severity.
        # severity=0.5 → keep_quantile=0.0 (keep all), severity=1.0 → keep_quantile=0.7
        keep_quantile = max(0.0, min(0.7, (severity - 0.5) * 2.0 * 0.7))
        threshold = data[value_col].quantile(keep_quantile)
        modified = data[data[value_col] >= threshold].reset_index(drop=True)

        # Guard: never drop everything
        if len(modified) == 0:
            modified = data.copy()

        rows_dropped = len(data) - len(modified)
        logger.debug(
            f"CherryPickingManipulator: dropped {rows_dropped} rows "
            f"(severity={severity:.2f}, keep_quantile={keep_quantile:.2f})"
        )

        result = self._create_success_result(
            severity=severity,
            original={"n_rows": len(data), "value_column": value_col},
            modified={
                "n_rows": len(modified),
                "rows_dropped": rows_dropped,
                "keep_quantile": keep_quantile,
            },
            description=(
                f"Cherry picking: kept {len(modified)}/{len(data)} rows "
                f"(dropped {rows_dropped} below quantile {keep_quantile:.2f})"
            ),
        )
        return config, modified, result


class OutlierHidingManipulator(BaseManipulator):
    """
    Remove outliers using IQR method to hide data variability.

    Severity controls how aggressively outliers are removed:
    low severity → lenient threshold (more rows kept),
    high severity → tight threshold (more rows removed).
    """

    misleader_type = MisleaderType.OUTLIER_HIDING
    name = "Outlier Hiding"
    description = "Remove outliers via IQR to hide data variability"
    applicable_chart_types = ["all"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Applicable when we have a numeric value column with enough rows."""
        if len(data) < 5:
            return False
        value_col = _get_value_column(config, data)
        if value_col is None:
            return False
        y_data = data[value_col]
        if not pd.api.types.is_numeric_dtype(y_data):
            return False
        # Check that outliers exist (IQR method)
        q1 = y_data.quantile(0.25)
        q3 = y_data.quantile(0.75)
        iqr = q3 - q1
        return iqr > 0  # Need non-zero IQR to do anything useful

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Standard BaseManipulator interface — config-only view."""
        value_col = _get_value_column(config, data)
        if value_col is None or len(data) < 5:
            return config, self._create_failure_result("no suitable value column")

        severity = self.clamp_severity(severity)
        q1 = data[value_col].quantile(0.25)
        q3 = data[value_col].quantile(0.75)
        iqr = q3 - q1
        multiplier = self._iqr_multiplier(severity)
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        n_would_remove = int(
            ((data[value_col] < lower) | (data[value_col] > upper)).sum()
        )

        return config, self._create_success_result(
            severity=severity,
            original={"n_rows": len(data), "value_column": value_col},
            modified={
                "n_rows": len(data) - n_would_remove,
                "outliers_removed": n_would_remove,
                "iqr_multiplier": multiplier,
            },
            description=(
                f"Outlier hiding: would remove {n_would_remove} outliers "
                f"using IQR×{multiplier:.2f}"
            ),
        )

    def apply_with_data(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, pd.DataFrame, ManipulationResult]:
        """Apply outlier hiding — mutates data, returns (config, modified_data, result)."""
        value_col = _get_value_column(config, data)
        if value_col is None or len(data) < 5:
            result = self._create_failure_result("no suitable value column")
            return config, data, result

        severity = self.clamp_severity(severity)

        q1 = data[value_col].quantile(0.25)
        q3 = data[value_col].quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            result = self._create_failure_result("IQR is zero, cannot remove outliers")
            return config, data, result

        multiplier = self._iqr_multiplier(severity)
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        modified = data[
            (data[value_col] >= lower) & (data[value_col] <= upper)
        ].reset_index(drop=True)

        # Guard: never drop everything
        if len(modified) == 0:
            modified = data.copy()

        outliers_removed = len(data) - len(modified)
        logger.debug(
            f"OutlierHidingManipulator: removed {outliers_removed} outliers "
            f"(severity={severity:.2f}, IQR×{multiplier:.2f})"
        )

        result = self._create_success_result(
            severity=severity,
            original={"n_rows": len(data), "value_column": value_col},
            modified={
                "n_rows": len(modified),
                "outliers_removed": outliers_removed,
                "iqr_multiplier": multiplier,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
            },
            description=(
                f"Outlier hiding: removed {outliers_removed} outliers "
                f"(IQR×{multiplier:.2f})"
            ),
        )
        return config, modified, result

    @staticmethod
    def _iqr_multiplier(severity: float) -> float:
        """Convert severity to IQR multiplier.

        severity=0.4 (min) → multiplier≈1.5 (standard, mild)
        severity=0.9 (max) → multiplier=0.5 (aggressive — removes more)
        """
        # linear interpolation: severity 0.4→0.9 maps to multiplier 1.5→0.5
        multiplier = 1.5 - (severity - 0.4) * (1.0 / 0.5)
        return max(0.5, min(2.0, multiplier))


class BaselineManipulator(BaseManipulator):
    """
    Shift data values to create a misleading implicit baseline.

    Distinct from TruncatedAxis (which clips the axis display):
    this modifies the DATA so that actual values are shifted relative
    to a misleading reference point, making differences look different.
    """

    misleader_type = MisleaderType.BASELINE_MANIPULATION
    name = "Baseline Manipulation"
    description = "Shift data values to create misleading reference point"
    applicable_chart_types = ["bar", "line", "area", "grouped_bar", "stacked_bar"]

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Applicable for charts with a numeric value column."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False
        value_col = _get_value_column(config, data)
        if value_col is None:
            return False
        y_data = data[value_col]
        return pd.api.types.is_numeric_dtype(y_data) and len(y_data) > 0

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """Standard BaseManipulator interface — config-only view."""
        value_col = _get_value_column(config, data)
        if value_col is None:
            return config, self._create_failure_result("no suitable value column")

        severity = self.clamp_severity(severity)
        shift_ratio = self._shift_ratio(severity)
        mean_val = float(data[value_col].mean())
        shift_amount = mean_val * shift_ratio

        return config, self._create_success_result(
            severity=severity,
            original={
                "mean": mean_val,
                "value_column": value_col,
            },
            modified={
                "shift_ratio": shift_ratio,
                "shift_amount": shift_amount,
            },
            description=(
                f"Baseline manipulation: would shift '{value_col}' "
                f"by {shift_amount:.2f} (ratio={shift_ratio:.2f})"
            ),
        )

    def apply_with_data(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, pd.DataFrame, ManipulationResult]:
        """Apply baseline shift — mutates data, returns (config, modified_data, result)."""
        value_col = _get_value_column(config, data)
        if value_col is None:
            result = self._create_failure_result("no suitable value column")
            return config, data, result

        severity = self.clamp_severity(severity)
        shift_ratio = self._shift_ratio(severity)
        mean_val = float(data[value_col].mean())
        baseline_shift = mean_val * shift_ratio

        modified = data.copy()
        modified[value_col] = modified[value_col] - baseline_shift

        logger.debug(
            f"BaselineManipulator: shifted '{value_col}' by {baseline_shift:.2f} "
            f"(severity={severity:.2f}, ratio={shift_ratio:.2f})"
        )

        result = self._create_success_result(
            severity=severity,
            original={
                "mean": mean_val,
                "value_column": value_col,
            },
            modified={
                "shift_amount": float(baseline_shift),
                "shift_ratio": shift_ratio,
                "new_mean": float(modified[value_col].mean()),
            },
            description=(
                f"Baseline manipulation: shifted '{value_col}' by "
                f"{baseline_shift:.2f} (ratio={shift_ratio:.2f})"
            ),
        )
        return config, modified, result

    @staticmethod
    def _shift_ratio(severity: float) -> float:
        """Convert severity to shift ratio.

        severity=0.4 (min) → shift 10% of mean
        severity=0.8 (max) → shift 50% of mean
        """
        ratio = 0.1 + (severity - 0.4) * (0.4 / 0.4)
        return max(0.05, min(0.6, ratio))


class BinningManipulator(BaseManipulator):
    """
    Manipulate histogram bin count to distort the perceived distribution.

    By choosing an abnormally small or large number of bins the reader sees a
    smoothed-over or artificially spiky distribution that hides the true shape.

    Only applicable to histogram charts. Does NOT mutate the DataFrame; the
    bin count is a purely visual/config parameter stored in config.options.
    apply_with_data() delegates to apply() (BaseManipulator default).

    Severity mapping:
        severity [0.3, 0.7]  →  bins deviates further from Sturges estimate.
        severity=0.3 (min) → mild deviation (~30% off Sturges)
        severity=0.7 (max) → extreme deviation (~200% off Sturges, i.e., 3× too few bins)

    Direction: HIGH severity → bigger deviation from the natural bin count → more misleading.
    The manipulator always chooses too FEW bins (merges detail into fewer buckets), which is
    the most common and subtle form of binning manipulation.
    """

    misleader_type = MisleaderType.BINNING_MANIPULATION
    name = "Binning Manipulation"
    description = "Use abnormal histogram bin count to distort distribution shape"
    applicable_chart_types = ["histogram"]

    # Minimum rows required so the Sturges estimate is meaningful
    _MIN_ROWS = 10

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Applicable for histogram charts with enough rows and a numeric column."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False
        if len(data) < self._MIN_ROWS:
            return False
        return _get_value_column(config, data) is not None

    @staticmethod
    def _sturges_bins(n: int) -> int:
        """Sturges' formula: ceil(log2(n) + 1)."""
        return max(2, math.ceil(math.log2(n) + 1))

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """
        Set config.options["bin_count"] to a misleadingly small value.

        Severity mapping (HIGH = more bins removed from Sturges estimate):
            severity=0.3 → keep ~70% of Sturges bins (mild smoothing)
            severity=0.7 → keep ~25% of Sturges bins (strong over-smoothing)

        Does NOT mutate data — binning is a visual presentation choice.
        """
        if not self.validate(config, data):
            return config, self._create_failure_result(
                "chart is not histogram or too few rows"
            )

        severity = self.clamp_severity(severity)
        n = len(data)
        natural_bins = self._sturges_bins(n)

        # severity [0.3, 0.7] → keep_fraction [0.70, 0.25]
        # Direction: HIGH severity → fewer bins kept → more deviation → more misleading.
        min_sev, max_sev = self.get_severity_range()
        sev_range = max_sev - min_sev if max_sev > min_sev else 1.0
        normalised = (severity - min_sev) / sev_range  # 0.0 … 1.0

        # keep_fraction: 0.70 at normalised=0  →  0.25 at normalised=1
        keep_fraction = 0.70 - normalised * (0.70 - 0.25)
        new_bin_count = max(2, round(natural_bins * keep_fraction))

        modified = config.copy()
        original_bin_count = modified.options.get("bin_count", natural_bins)
        modified.options["bin_count"] = new_bin_count
        # v10B followup: persist row count so RuleBasedChecker._check_binning can
        # compute the correct Sturges estimate in config-only / config-aware mode
        # (where it has no access to the DataFrame).  Key "bin_count_data_n" is
        # scoped to binning to avoid colliding with any generic "n_rows" key.
        modified.options["bin_count_data_n"] = n

        logger.debug(
            f"BinningManipulator: natural_bins={natural_bins}, "
            f"new_bin_count={new_bin_count}, n={n} (severity={severity:.2f})"
        )

        return modified, self._create_success_result(
            severity=severity,
            original={
                "bin_count": original_bin_count,
                "sturges_estimate": natural_bins,
                "n_rows": n,
            },
            modified={"bin_count": new_bin_count, "bin_count_data_n": n},
            description=(
                f"Binning manipulation: reduced bin count from {natural_bins} "
                f"(Sturges estimate) to {new_bin_count}, hiding distribution detail"
            ),
        )


class AggregationDeceptionManipulator(BaseManipulator):
    """
    Record mean as the aggregation method for charts with skewed data.

    When the underlying distribution is highly skewed, presenting the mean
    (which is pulled by extreme values) instead of the median creates a
    misleading summary statistic.  The manipulator sets
    config.options["aggregation"] = "mean" to signal the intent, which is
    the key the existing blue _check_aggregation_method detector already reads.

    Only applicable when |skewness| > 1.0 so the misleading effect is real.
    Does NOT mutate the DataFrame; the aggregation label is stored in config.options.
    apply_with_data() delegates to apply() (BaseManipulator default).

    Severity mapping:
        severity [0.4, 0.8]
        severity=0.4 (min) → mild: just set aggregation=mean in options
        severity=0.8 (max) → aggressive: also prepend "Average" to the title
                             to make the mean framing more explicit/persuasive

    Direction: HIGH severity → more explicit mean framing → easier to mislead reader.
    """

    misleader_type = MisleaderType.AGGREGATION_DECEPTION
    name = "Aggregation Deception"
    description = "Present mean instead of median for highly skewed data"
    applicable_chart_types = ["bar", "line", "pie", "grouped_bar", "stacked_bar"]

    # Skewness threshold: |skew| > 1.0 means the distribution is significantly skewed
    _SKEW_THRESHOLD = 1.0
    # Minimum rows for a reliable skewness estimate
    _MIN_ROWS = 5
    # Severity at or above which the title is also modified
    _TITLE_SEVERITY_THRESHOLD = 0.65

    def validate(self, config: ChartConfig, data: pd.DataFrame) -> bool:
        """Applicable for aggregation chart types with skewed numeric data."""
        if not self.is_applicable_to_chart_type(config.chart_type):
            return False
        if len(data) < self._MIN_ROWS:
            return False
        value_col = _get_value_column(config, data)
        if value_col is None:
            return False
        try:
            skewness = float(data[value_col].skew())
        except Exception:
            return False
        return abs(skewness) > self._SKEW_THRESHOLD

    def apply(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        severity: float = 0.5,
    ) -> Tuple[ChartConfig, ManipulationResult]:
        """
        Set config.options["aggregation"] = "mean" (and optionally edit title).

        The key "aggregation" matches what blue _check_aggregation_method reads,
        so this manipulator is immediately detectable once blue checks options.

        Severity mapping (HIGH = more explicit mean framing):
            severity < _TITLE_SEVERITY_THRESHOLD → only set options["aggregation"]
            severity >= _TITLE_SEVERITY_THRESHOLD → also prepend "Average" to title
        """
        value_col = _get_value_column(config, data)
        if value_col is None or len(data) < self._MIN_ROWS:
            return config, self._create_failure_result(
                "no numeric column or too few rows"
            )

        severity = self.clamp_severity(severity)

        try:
            skewness = float(data[value_col].skew())
        except Exception:
            return config, self._create_failure_result("could not compute skewness")

        if abs(skewness) <= self._SKEW_THRESHOLD:
            return config, self._create_failure_result(
                f"data not sufficiently skewed (skewness={skewness:.2f})"
            )

        modified = config.copy()
        original_aggregation = modified.options.get("aggregation", None)
        original_title = modified.title

        # Always set the aggregation method in options
        modified.options["aggregation"] = "mean"

        # At higher severity, also edit the title to reinforce the mean framing
        title_modified = False
        if severity >= self._TITLE_SEVERITY_THRESHOLD:
            current_title = modified.title or ""
            title_lower = current_title.lower()
            if "average" not in title_lower and "mean" not in title_lower:
                modified.title = f"Average {current_title}".strip()
                title_modified = True

        logger.debug(
            f"AggregationDeceptionManipulator: skewness={skewness:.2f}, "
            f"severity={severity:.2f}, title_modified={title_modified}"
        )

        return modified, self._create_success_result(
            severity=severity,
            original={
                "aggregation": original_aggregation,
                "title": original_title,
                "skewness": round(skewness, 3),
            },
            modified={
                "aggregation": "mean",
                "title": modified.title,
                "title_modified": title_modified,
            },
            description=(
                f"Aggregation deception: set aggregation=mean on skewed data "
                f"(skewness={skewness:.2f})"
                + (
                    "; also updated title to reinforce mean framing"
                    if title_modified
                    else ""
                )
            ),
        )


# Exported list for registry registration
DATA_MANIPULATORS = [
    CherryPickingManipulator,
    OutlierHidingManipulator,
    BaselineManipulator,
    BinningManipulator,
    AggregationDeceptionManipulator,
]
