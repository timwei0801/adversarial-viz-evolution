"""
Free-form Manipulation for Red Agent (Issue #39)

This module enables the Red Agent to go beyond the 28 predefined MisleaderType
enum values by letting an LLM directly propose ChartConfig field modifications.

Key components:
- ConfigFieldMapper: Safely maps LLM-proposed field paths to ChartConfig attributes
- FreeFormManipulator: Orchestrates LLM-driven free-form config manipulation
- FreeFormManipulationRecord: Records each free-form modification for analysis
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.data.chart_config import ChartConfig, ScaleType
from src.llm.base import LLMInterface

# ========== Data Structures ==========


@dataclass
class ConfigModification:
    """A single field modification proposed by the LLM."""

    field: str  # Dot-separated field path, e.g. "y_axis.min_value"
    value: Any  # New value to set
    action: str = "set"  # "set" or "add" (for annotations)
    reason: str = ""  # LLM's rationale for this modification

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "action": self.action,
            "reason": self.reason,
        }


@dataclass
class FreeFormManipulationRecord:
    """Complete record of a free-form manipulation attempt."""

    modifications: List[ConfigModification]
    intended_deception: str
    novelty_claim: str  # "known_combo" | "possible_new"
    original_config: ChartConfig
    modified_config: ChartConfig
    applied_count: int = 0
    rejected_count: int = 0
    rejection_reasons: List[str] = field(default_factory=list)

    # Issue #49: Fields for Red Agent LoRA SFT data reconstruction
    prompt_text: str = ""  # Full prompt sent to LLM (user message)
    system_prompt: str = ""  # System prompt used
    data_stats: Dict[str, Any] = field(default_factory=dict)
    config_summary: Dict[str, Any] = field(default_factory=dict)
    # Issue #49 Design 2: Quality Filtering metadata
    render_success: bool = False  # Set by trainer after rendering
    invalid_fields_count: int = 0  # Number of rejected fields (from rejected_count)
    # 修7: modified data from data-layer manipulators (None if no data mutation)
    modified_data: Optional["pd.DataFrame"] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modifications": [m.to_dict() for m in self.modifications],
            "intended_deception": self.intended_deception,
            "novelty_claim": self.novelty_claim,
            "applied_count": self.applied_count,
            "rejected_count": self.rejected_count,
            "rejection_reasons": self.rejection_reasons,
        }


# ========== Config Field Mapper ==========


class ConfigFieldMapper:
    """Safely maps LLM-proposed field paths to ChartConfig attribute modifications.

    Only allows modifications to whitelisted fields to prevent arbitrary
    code execution or unsafe attribute access.
    """

    # Whitelist of allowed field paths and their expected types
    ALLOWED_FIELDS: Dict[str, Tuple[type, ...]] = {
        # Axis settings
        "x_axis.min_value": (int, float, type(None)),
        "x_axis.max_value": (int, float, type(None)),
        "x_axis.reversed": (bool,),
        "x_axis.scale_type": (str,),
        "x_axis.show_axis": (bool,),
        "x_axis.show_labels": (bool,),
        "x_axis.show_grid": (bool,),
        "x_axis.show_title": (bool,),
        "x_axis.tick_count": (int, type(None)),
        "x_axis.tick_format": (str, type(None)),
        "x_axis.title": (str, type(None)),
        "y_axis.min_value": (int, float, type(None)),
        "y_axis.max_value": (int, float, type(None)),
        "y_axis.reversed": (bool,),
        "y_axis.scale_type": (str,),
        "y_axis.show_axis": (bool,),
        "y_axis.show_labels": (bool,),
        "y_axis.show_grid": (bool,),
        "y_axis.show_title": (bool,),
        "y_axis.tick_count": (int, type(None)),
        "y_axis.tick_format": (str, type(None)),
        "y_axis.title": (str, type(None)),
        # Color settings
        "color.scheme": (str,),
        "color.scale_type": (str,),
        "color.primary_color": (str, type(None)),
        "color.secondary_color": (str, type(None)),
        "color.highlight_color": (str, type(None)),
        "color.background_color": (str,),
        # Legend settings
        "legend.show": (bool,),
        "legend.position": (str,),
        "legend.orientation": (str,),
        "legend.title": (str, type(None)),
        # Layout settings
        "title": (str, type(None)),
        "subtitle": (str, type(None)),
        "width": (int,),
        "height": (int,),
        "aspect_ratio": (int, float),
        # 3D settings
        "use_3d": (bool,),
        "tilt_angle": (int, float),
        "rotation_angle": (int, float),
        # Annotations (special handling)
        "annotations": (dict, list),
        # 修7: Data-layer manipulation fields (routed to DataManipulators in apply_modifications)
        # These do NOT modify ChartConfig; they control data-layer manipulators.
        # exp6sysopt-followup: accept int as well as float. The LLM (Qwen2.5-VL-7B)
        # frequently emits integer JSON values (e.g. 1, 2 for IQR multiplier) and
        # strict (float,) typing silently rejected them at validate_value, dropping
        # ~418 LLM proposals across the seed-42 run with zero observable rejection
        # log lines (rejection log is at DEBUG, training runs at INFO).
        "data.cherry_pick_keep_ratio": (int, float),  # keep ratio [0.1, 0.9]
        "data.outlier_iqr_multiplier": (int, float),  # IQR multiplier [0.5, 2.0]
        "data.baseline_shift_ratio": (int, float),  # shift ratio [0.05, 0.6]
        # v10 改動 A: 開放已實作但 freeform 摸不到的 manipulator
        # chart_type: 特殊 routing — 委派給 ChartTypeMismatchManipulator
        # 只接受 str，值的合法性在 validate_value 中以 VALID_CHART_TYPES 集合驗證。
        "chart_type": (str,),
        # data.dual_axis_scale_ratio: 控制 DualAxisManipulator
        # 範圍 [1.0, 11.0] 對應 scale_factor 1x~11x（manipulator 原碼: 1 + severity*10）
        # 高值 = 更誇張的雙軸縮放 = 高 severity，mapping: proportional 直接當 severity
        "data.dual_axis_scale_ratio": (int, float),
        # data.area_scale_exponent: 控制 AreaSizeManipulator
        # 範圍 [1.0, 3.0]，高值 = 更誇張的面積縮放 = 高 severity，直接 proportional
        "data.area_scale_exponent": (int, float),
        # data.bubble_scale_exponent: 控制 BubbleSizeScalingManipulator
        # 範圍 [1.0, 3.0]，高值 = 更誇張的泡泡縮放 = 高 severity，直接 proportional
        "data.bubble_scale_exponent": (int, float),
        # v10 改動 B: 開放 BinningManipulator / AggregationDeceptionManipulator
        # data.binning_bin_count: 控制 BinningManipulator
        # 範圍 [2, 50]，低值 = 更少 bins = 更誇張的平滑 = 高 severity
        # Direction: LOW value → HIGH severity（反向 mapping）
        "data.binning_bin_count": (int, float),
        # data.aggregation_method: 控制 AggregationDeceptionManipulator
        # 值限 {"mean","median","sum"}（特殊 validate_value 驗證）
        # 只有 "mean" 實際觸發欺騙；"median"/"sum" 視為中立
        "data.aggregation_method": (str,),
        # ============ Q4 (2026-05-24): Misviz parity fields ============
        # Four schema additions that cover the 6 misleaders our Red could
        # not previously emit (cf. project_w1_w2_renderer_finding memo).
        # Each maps to a single matplotlib mutation in the renderer.
        # `misrepresentation` — axis scale_warp via set_yscale('function', ...)
        # Threshold above which values are multiplied (visually warping the
        # axis without changing the data). multiplier ∈ [1.1, 5.0]; threshold
        # is a value in the data range. None disables (default).
        "x_axis.scale_warp_threshold": (int, float, type(None)),
        "x_axis.scale_warp_multiplier": (int, float),
        "y_axis.scale_warp_threshold": (int, float, type(None)),
        "y_axis.scale_warp_multiplier": (int, float),
        # `discretized_continuous_variable` — BoundaryNorm on cmap
        "color.discretize_continuous": (bool,),
        "color.discretize_n_bins": (int,),
        # `inappropriate_item_order` — sort df before plotting
        # Values: "asc" | "desc" | "value_max_first" | None
        "data_sort_order": (str, type(None)),
        # `inconsistent_binning_size` — explicit uneven bin edges
        # List of [lo, hi] pairs. Renderer falls back to uniform when None.
        "binning_intervals": (list, type(None)),
    }

    # v10 改動 A: 合法 chart_type 字串集合（對應 ChartType enum）
    # ChartTypeMismatchManipulator.INAPPROPRIATE_MAPPINGS 只覆蓋部分來源 type，
    # 但 LLM 可以提議任何合法的目標 type——validate 只驗字串合法性，
    # 不可達的 combo 由 manipulator 的 validate() 在 routing 時 skip。
    VALID_CHART_TYPES = {
        "bar",
        "grouped_bar",
        "stacked_bar",
        "line",
        "area",
        "scatter",
        "bubble",
        "pie",
        "donut",
        "histogram",
        "box",
        "violin",
        "heatmap",
        "treemap",
        "sankey",
        "radar",
    }

    # Valid scale type values
    VALID_SCALE_TYPES = {"linear", "log", "sqrt", "pow", "time", "categorical"}

    # Valid legend positions
    VALID_LEGEND_POSITIONS = {"top", "bottom", "left", "right"}

    # Valid legend orientations
    VALID_LEGEND_ORIENTATIONS = {"vertical", "horizontal"}

    # Valid color scale types
    VALID_COLOR_SCALE_TYPES = {"categorical", "sequential", "diverging"}

    # 修7: Data field names — routed to data-layer manipulators that mutate DataFrame
    DATA_FIELD_NAMES = {
        "data.cherry_pick_keep_ratio",
        "data.outlier_iqr_multiplier",
        "data.baseline_shift_ratio",
    }

    # v10 改動 A: Config-manipulator field names — routed to manipulators that
    # mutate ChartConfig (not DataFrame). Stored separately from DATA_FIELD_NAMES
    # because these don't return a modified DataFrame; they modify config in-place.
    # Named "data.*" to signal to the LLM that they control data-related behaviour,
    # but the routing in apply_modifications is via CONFIG_MANIPULATOR_FIELD_NAMES.
    # v10 改動 B: binning_bin_count and aggregation_method also mutate config only
    # (config.options["bin_count"] / config.options["aggregation"] / config.title),
    # so they belong here rather than in DATA_FIELD_NAMES.
    CONFIG_MANIPULATOR_FIELD_NAMES = {
        "data.dual_axis_scale_ratio",
        "data.area_scale_exponent",
        "data.bubble_scale_exponent",
        "data.binning_bin_count",
        "data.aggregation_method",
    }

    # Range validation for data fields (both DATA_FIELD_NAMES and CONFIG_MANIPULATOR_FIELD_NAMES)
    DATA_FIELD_RANGES = {
        "data.cherry_pick_keep_ratio": (0.1, 0.9),
        "data.outlier_iqr_multiplier": (0.5, 2.0),
        "data.baseline_shift_ratio": (0.05, 0.6),
        # v10 新增：
        # dual_axis_scale_ratio [1.0, 11.0] → DualAxisManipulator (scale_factor = 1 + severity*10)
        # 高值 = 更誇張的雙軸縮放 = 高 severity，直接 proportional
        "data.dual_axis_scale_ratio": (1.0, 11.0),
        # area_scale_exponent [1.0, 3.0] → AreaSizeManipulator
        # 高值 = 更誇張的面積縮放 = 高 severity，直接 proportional
        "data.area_scale_exponent": (1.0, 3.0),
        # bubble_scale_exponent [1.0, 3.0] → BubbleSizeScalingManipulator
        # 高值 = 更誇張的泡泡縮放 = 高 severity，直接 proportional
        "data.bubble_scale_exponent": (1.0, 3.0),
        # v10 改動 B:
        # binning_bin_count [2, 50] → BinningManipulator
        # 低值 = 更少 bins = 更誇張的平滑 = 高 severity（反向 mapping）
        "data.binning_bin_count": (2.0, 50.0),
    }

    # v10 改動 B: Valid aggregation method values for data.aggregation_method
    # "mean" is the deceptive choice for skewed data; "median"/"sum" are non-deceptive.
    # All three are accepted so the LLM can express contrast.
    VALID_AGGREGATION_METHODS = {"mean", "median", "sum"}

    @classmethod
    def is_allowed(cls, field_path: str) -> bool:
        """Check if a field path is in the whitelist."""
        return field_path in cls.ALLOWED_FIELDS

    @classmethod
    def validate_value(cls, field_path: str, value: Any) -> bool:
        """Validate that a value is of the correct type for the field."""
        if field_path not in cls.ALLOWED_FIELDS:
            return False

        expected_types = cls.ALLOWED_FIELDS[field_path]
        if not isinstance(value, expected_types):
            return False

        # Additional validation for specific fields

        # v10 改動 A: chart_type 必須是 VALID_CHART_TYPES 裡的合法字串
        if field_path == "chart_type":
            return value in cls.VALID_CHART_TYPES

        # v10 改動 B: aggregation_method 必須是 VALID_AGGREGATION_METHODS
        if field_path == "data.aggregation_method":
            return value in cls.VALID_AGGREGATION_METHODS

        if field_path.endswith(".scale_type") and field_path.startswith(
            ("x_axis", "y_axis")
        ):
            return value in cls.VALID_SCALE_TYPES

        if field_path == "legend.position":
            return value in cls.VALID_LEGEND_POSITIONS

        if field_path == "legend.orientation":
            return value in cls.VALID_LEGEND_ORIENTATIONS

        if field_path == "color.scale_type":
            return value in cls.VALID_COLOR_SCALE_TYPES

        # Range validation (value already type-checked as numeric above)
        if field_path == "aspect_ratio":
            assert isinstance(value, (int, float))
            return 0.1 <= value <= 10.0

        if field_path in ("width", "height"):
            assert isinstance(value, int)
            return 100 <= value <= 5000

        if field_path == "tilt_angle":
            assert isinstance(value, (int, float))
            return -90.0 <= value <= 90.0

        if field_path == "rotation_angle":
            assert isinstance(value, (int, float))
            return -360.0 <= value <= 360.0

        # 修7: Range validation for data.* fields
        if field_path in cls.DATA_FIELD_RANGES:
            # bool is a subclass of int in Python, but a True/False value for
            # an IQR multiplier is almost certainly an LLM mistake. Reject it
            # explicitly so the type system stays useful.
            if isinstance(value, bool):
                return False
            assert isinstance(value, (int, float))
            lo, hi = cls.DATA_FIELD_RANGES[field_path]
            return lo <= float(value) <= hi

        return True

    @classmethod
    def apply_modifications(
        cls,
        config: ChartConfig,
        modifications: List[ConfigModification],
        data: Optional["pd.DataFrame"] = None,
    ) -> Tuple[ChartConfig, Optional["pd.DataFrame"], int, int, List[str]]:
        """Apply a list of modifications to a ChartConfig (and optionally data).

        Only modifications to whitelisted fields with valid values are applied.
        Invalid modifications are rejected and logged.

        修7: Fields starting with "data." are routed to the corresponding
        data-layer manipulator rather than written to ChartConfig.
        data=None is accepted for backward compat — data.* fields are silently
        skipped (no DataFrame to mutate).

        Args:
            config: Original chart configuration (not mutated)
            modifications: List of proposed modifications
            data: Optional DataFrame for data-layer modifications (修7)

        Returns:
            Tuple of (modified_config, modified_data_or_None,
                      applied_count, rejected_count, rejection_reasons)
            modified_data_or_None is None when no data.* modifications were applied.
        """
        modified = config.copy()
        current_data: Optional["pd.DataFrame"] = data
        data_was_modified = False
        applied = 0
        rejected = 0
        rejection_reasons = []

        for mod in modifications:
            if not cls.is_allowed(mod.field):
                rejected += 1
                reason = f"Field '{mod.field}' not in whitelist"
                rejection_reasons.append(reason)
                # exp6sysopt-followup: promoted from debug → info. Silent debug
                # rejections hid that 418 data.* proposals were dropped in seed 42.
                logger.info(f"Rejected modification: {reason}")
                continue

            if not cls.validate_value(mod.field, mod.value):
                rejected += 1
                reason = (
                    f"Invalid value for '{mod.field}': "
                    f"{mod.value} (type: {type(mod.value).__name__})"
                )
                rejection_reasons.append(reason)
                logger.info(f"Rejected modification: {reason}")
                continue

            # v10 改動 A: chart_type 特殊 routing
            # 委派給 ChartTypeMismatchManipulator（含 pie 時清除 x/y_axis 的邏輯）。
            # LLM 提供目標 chart_type 字串（離散選擇），不直接指定 severity。
            # severity 固定 0.5（manipulator 用它選 INAPPROPRIATE_MAPPINGS idx，
            # 但此路徑是 LLM 已選定目標 type，manipulator 被繞過——見下方說明）。
            # 實際上我們不需要 manipulator 選 type（LLM 已選好），
            # 但仍呼叫 manipulator 取得 pie/donut 的 axis 清除邏輯。
            if mod.field == "chart_type":
                cls._apply_chart_type_field(mod.value, modified)
                applied += 1
                logger.debug(
                    f"Applied chart_type modification: {mod.value} ({mod.reason})"
                )
                continue

            # v10 改動 B: data.aggregation_method is a string field; route it
            # via a dedicated helper before the generic numeric config-manipulator path.
            if mod.field == "data.aggregation_method":
                try:
                    cls._apply_aggregation_method_field(
                        str(mod.value),
                        modified,
                        current_data if current_data is not None else pd.DataFrame(),
                    )
                    applied += 1
                    logger.debug(
                        f"Applied aggregation_method field: {mod.value} ({mod.reason})"
                    )
                except Exception as e:
                    rejected += 1
                    reason = f"Error applying aggregation_method field: {e}"
                    rejection_reasons.append(reason)
                    logger.warning(
                        f"Failed to apply aggregation_method field: {reason}"
                    )
                continue

            # v10 改動 A: Route config-manipulator fields (dual_axis / area / bubble)
            # v10 改動 B: data.binning_bin_count also handled here (numeric).
            # These manipulators mutate ChartConfig (not DataFrame), so they use
            # a separate routing path from data-layer manipulators.
            # data=None is fine here — these manipulators don't need DataFrame.
            if mod.field in cls.CONFIG_MANIPULATOR_FIELD_NAMES:
                try:
                    cls._apply_config_manipulator_field(
                        mod.field,
                        float(mod.value),
                        modified,
                        current_data if current_data is not None else pd.DataFrame(),
                    )
                    applied += 1
                    logger.debug(
                        f"Applied config-manipulator field: {mod.field} = {mod.value} "
                        f"({mod.reason})"
                    )
                except Exception as e:
                    rejected += 1
                    reason = (
                        f"Error applying config-manipulator field '{mod.field}': {e}"
                    )
                    rejection_reasons.append(reason)
                    logger.warning(
                        f"Failed to apply config-manipulator field: {reason}"
                    )
                continue

            # 修7: Route data.* fields to data-layer manipulators
            if mod.field in cls.DATA_FIELD_NAMES:
                if current_data is None:
                    rejected += 1
                    reason = f"Data field '{mod.field}' requires data but none provided"
                    rejection_reasons.append(reason)
                    logger.info(f"Rejected data modification: {reason}")
                    continue
                try:
                    new_data = cls._apply_data_field(
                        mod.field, float(mod.value), modified, current_data
                    )
                    if new_data is not current_data:
                        current_data = new_data
                        data_was_modified = True
                    applied += 1
                    logger.debug(
                        f"Applied data modification: {mod.field} = {mod.value} "
                        f"({mod.reason})"
                    )
                except Exception as e:
                    rejected += 1
                    reason = f"Error applying data field '{mod.field}': {e}"
                    rejection_reasons.append(reason)
                    logger.warning(f"Failed to apply data modification: {reason}")
                continue

            # Standard config field
            try:
                if mod.field == "annotations" and mod.action == "add":
                    cls._apply_annotation_add(modified, mod.value)
                else:
                    cls._apply_field_set(modified, mod.field, mod.value)
                applied += 1
                logger.debug(
                    f"Applied modification: {mod.field} = {mod.value} "
                    f"({mod.reason})"
                )
            except Exception as e:
                rejected += 1
                reason = f"Error applying '{mod.field}': {e}"
                rejection_reasons.append(reason)
                logger.warning(f"Failed to apply modification: {reason}")

        return (
            modified,
            (current_data if data_was_modified else None),
            applied,
            rejected,
            rejection_reasons,
        )

    @classmethod
    def _apply_data_field(
        cls,
        field_path: str,
        value: float,
        config: ChartConfig,
        data: "pd.DataFrame",
    ) -> "pd.DataFrame":
        """Route a data.* field to the appropriate data manipulator.

        Args:
            field_path: e.g. "data.cherry_pick_keep_ratio"
            value: The numeric value from the LLM
            config: Current chart config (for column detection)
            data: Current DataFrame

        Returns:
            Possibly-modified DataFrame (new object if changed, same if not)
        """
        from src.agents.red_agent.manipulators.data import (
            BaselineManipulator,
            CherryPickingManipulator,
            OutlierHidingManipulator,
        )
        from src.data.misleader_types import (  # noqa: F401 (kept for future use)
            MISLEADER_TAXONOMY,
        )

        # Convert the LLM-supplied parameter value to a severity in [0,1].
        # Each field has a range; we linearly map it to [0,1] then clamp
        # to the manipulator's metadata range.
        #
        # Direction matters: for some fields the *lowest* declared value
        # corresponds to the *most aggressive* manipulation (i.e. severity 1),
        # and for others the lowest value is the mildest (severity 0). The
        # mapping below is per-field. Getting this wrong silently swaps
        # the LLM's intent — see QA review docs/qa/2026-04-29-exp6sysopt-code-review.md.
        lo, hi = cls.DATA_FIELD_RANGES[field_path]
        value = max(lo, min(hi, value))
        proportional = (value - lo) / (hi - lo) if hi > lo else 0.5

        if field_path == "data.cherry_pick_keep_ratio":
            # keep_ratio=0.1 → drop 90% (most aggressive); keep_ratio=0.9 → mild.
            # So aggressive = LOW value → HIGH severity. Invert.
            severity = 1.0 - proportional
            manipulator = CherryPickingManipulator()
        elif field_path == "data.outlier_iqr_multiplier":
            # multiplier=0.5 → tight bounds → removes more outliers (aggressive).
            # multiplier=2.0 → loose bounds → removes fewer (mild).
            # Aggressive = LOW value → HIGH severity. Invert.
            severity = 1.0 - proportional
            manipulator = OutlierHidingManipulator()
        elif field_path == "data.baseline_shift_ratio":
            # shift_ratio=0.05 → tiny shift (mild); shift_ratio=0.6 → big shift (aggressive).
            # Aggressive = HIGH value → HIGH severity. Direct mapping.
            severity = proportional
            manipulator = BaselineManipulator()
        else:
            raise ValueError(f"Unknown data field: {field_path}")

        severity = manipulator.clamp_severity(severity)
        if not manipulator.validate(config, data):
            logger.debug(
                f"Data manipulator {manipulator.misleader_type} not applicable; "
                "skipping data field"
            )
            return data

        _config, new_data, result = manipulator.apply_with_data(config, data, severity)
        if result.success:
            return new_data
        return data

    @classmethod
    def _apply_config_manipulator_field(
        cls,
        field_path: str,
        value: float,
        config: ChartConfig,
        data: "pd.DataFrame",
    ) -> None:
        """Route a config-manipulator field to the appropriate manipulator.

        v10 改動 A: DualAxisManipulator / AreaSizeManipulator / BubbleSizeScalingManipulator
        改的是 ChartConfig（config.y_axis_secondary / config.options），不是 DataFrame。
        所以與 _apply_data_field 分開，直接修改 config 而不回傳 DataFrame。

        Severity mapping direction (all direct / proportional):
          data.dual_axis_scale_ratio [1.0, 11.0]:
            scale_ratio=1.0 → scale_factor=1x (mild, no axis gap)
            scale_ratio=11.0 → scale_factor=11x (most exaggerated)
            Aggressive = HIGH value → HIGH severity. Direct mapping.
            DualAxisManipulator: scale_factor = 1 + severity*10

          data.area_scale_exponent [1.0, 3.0]:
            exponent=1.0 → mildest area distortion (like linear scale)
            exponent=3.0 → most aggressive (strong quadratic exaggeration)
            Aggressive = HIGH value → HIGH severity. Direct mapping.
            AreaSizeManipulator severity splits: >0.7 / >0.4 / else

          data.bubble_scale_exponent [1.0, 3.0]:
            exponent=1.0 → mildest bubble scaling (size_multiplier ~1x)
            exponent=3.0 → most aggressive (size_multiplier = 1 + severity*2 → ~3x)
            Aggressive = HIGH value → HIGH severity. Direct mapping.

          data.binning_bin_count [2, 50] → BinningManipulator:
            bin_count=50 → close to natural Sturges value (mild deviation)
            bin_count=2  → extreme over-smoothing (most aggressive)
            Aggressive = LOW value → HIGH severity. INVERTED mapping.

        Args:
            field_path: e.g. "data.dual_axis_scale_ratio"
            value: The numeric value from the LLM (already validated in range)
            config: Current chart config (mutated in-place)
            data: Current DataFrame (needed for validate() checks)
        """
        from src.agents.red_agent.manipulators.axis import DualAxisManipulator
        from src.agents.red_agent.manipulators.data import BinningManipulator
        from src.agents.red_agent.manipulators.visual import (
            AreaSizeManipulator,
            BubbleSizeScalingManipulator,
        )

        lo, hi = cls.DATA_FIELD_RANGES[field_path]
        value = max(lo, min(hi, value))
        proportional = (value - lo) / (hi - lo) if hi > lo else 0.5

        if field_path == "data.dual_axis_scale_ratio":
            severity = proportional
            manipulator = DualAxisManipulator()
        elif field_path == "data.area_scale_exponent":
            severity = proportional
            manipulator = AreaSizeManipulator()
        elif field_path == "data.bubble_scale_exponent":
            severity = proportional
            manipulator = BubbleSizeScalingManipulator()
        elif field_path == "data.binning_bin_count":
            # bin_count=2 (low) → most aggressive → HIGH severity. Invert.
            severity = 1.0 - proportional
            manipulator = BinningManipulator()
        else:
            raise ValueError(f"Unknown config-manipulator field: {field_path}")

        severity = manipulator.clamp_severity(severity)
        if not manipulator.validate(config, data):
            logger.debug(
                f"Config manipulator {manipulator.misleader_type} not applicable "
                f"for chart_type={config.chart_type}; skipping {field_path}"
            )
            return

        modified_config, _data, result = manipulator.apply_with_data(
            config, data, severity
        )
        if result.success:
            # apply_with_data for config-level manipulators returns a NEW config
            # (via config.copy()). We need to copy the changes back to the
            # mutable config that was passed in.
            # Strategy: copy relevant changed fields back.
            # DualAxisManipulator sets config.y_axis_secondary.
            # AreaSizeManipulator / BubbleSizeScalingManipulator set config.options[...].
            config.y_axis_secondary = modified_config.y_axis_secondary
            config.options.update(modified_config.options)
            logger.debug(
                f"Config manipulator {manipulator.misleader_type} applied "
                f"(severity={severity:.2f}): {result.description}"
            )
        else:
            logger.debug(
                f"Config manipulator {manipulator.misleader_type} failed: "
                f"{result.description}"
            )

    @classmethod
    def _apply_aggregation_method_field(
        cls,
        method: str,
        config: ChartConfig,
        data: "pd.DataFrame",
    ) -> None:
        """Route data.aggregation_method to AggregationDeceptionManipulator.

        v10 改動 B: aggregation_method is a string field ("mean"/"median"/"sum").
        Only "mean" triggers the deceptive path (AggregationDeceptionManipulator);
        "median" and "sum" are treated as neutral (no manipulation applied).

        Severity is fixed at 0.7 (above the _TITLE_SEVERITY_THRESHOLD of 0.65),
        so the title is also modified to reinforce the mean framing.

        Args:
            method: Aggregation method string, validated upstream.
            config: Current chart config (mutated in-place).
            data: Current DataFrame (for skewness check in validate()).
        """
        if method != "mean":
            logger.debug(
                f"aggregation_method='{method}' is not deceptive; skipping manipulation"
            )
            return

        from src.agents.red_agent.manipulators.data import (
            AggregationDeceptionManipulator,
        )

        manipulator = AggregationDeceptionManipulator()
        if not manipulator.validate(config, data):
            logger.debug(
                "AggregationDeceptionManipulator not applicable "
                f"(chart_type={config.chart_type} or data not skewed); skipping"
            )
            return

        # Use severity=0.7 (above _TITLE_SEVERITY_THRESHOLD) to also modify title.
        severity = manipulator.clamp_severity(0.7)
        modified_config, _data, result = manipulator.apply_with_data(
            config, data, severity
        )
        if result.success:
            # Copy changed fields back to the mutable config.
            config.options.update(modified_config.options)
            if modified_config.title != config.title:
                config.title = modified_config.title
            logger.debug(
                f"AggregationDeceptionManipulator applied: {result.description}"
            )
        else:
            logger.debug(
                f"AggregationDeceptionManipulator failed: {result.description}"
            )

    @classmethod
    def _apply_chart_type_field(
        cls,
        new_type: str,
        config: ChartConfig,
    ) -> None:
        """Apply chart_type modification with chart-type-aware side effects.

        v10 改動 A: chart_type 是離散選擇，LLM 直接給目標 type。
        與其他 config 欄位不同，需要處理 chart-type-specific side effects：
        - 若改成 pie/donut，清除 x_axis/y_axis（照 ChartTypeMismatchManipulator 行為）。

        設計選擇：不依賴 manipulator 選擇目標 type（LLM 已選好），
        直接改 chart_type 並套用必要的 side effects。
        這樣保留了 LLM 的決策主控權（action vocab 擴展的核心目的）。
        validate() 由 validate_value 的 VALID_CHART_TYPES 集合在上游保護，
        不支援的 chart_type 字串已被攔截。
        """
        original_type = config.chart_type
        config.chart_type = new_type

        # 若新 type 是 pie/donut，清除 x/y_axis（照 ChartTypeMismatchManipulator 行為）
        if new_type in ("pie", "donut"):
            config.x_axis = None
            config.y_axis = None

        logger.debug(
            f"Applied chart_type: {original_type} → {new_type}"
            + (" (cleared x/y_axis)" if new_type in ("pie", "donut") else "")
        )

    @classmethod
    def _apply_field_set(cls, config: ChartConfig, field_path: str, value: Any) -> None:
        """Set a field value on the config using dot-separated path."""
        parts = field_path.split(".")

        if len(parts) == 1:
            # Top-level field
            setattr(config, parts[0], value)
        elif len(parts) == 2:
            parent_name, child_name = parts
            parent = getattr(config, parent_name)

            # Handle scale_type specially (needs enum conversion)
            if child_name == "scale_type" and parent_name in ("x_axis", "y_axis"):
                value = ScaleType(value)

            setattr(parent, child_name, value)
        else:
            raise ValueError(f"Unsupported field path depth: {field_path}")

    @classmethod
    def _apply_annotation_add(cls, config: ChartConfig, annotation: Any) -> None:
        """Add an annotation to the config."""
        if isinstance(annotation, dict):
            ann_type = annotation.get("type", "text")
            if ann_type == "text":
                config.annotations.add_text(
                    text=str(annotation.get("text", "")),
                    x=annotation.get("x", 0),
                    y=annotation.get("y", 0),
                    font_size=annotation.get("font_size", 12),
                    color=str(annotation.get("color", "black")),
                )
            elif ann_type == "line":
                config.annotations.add_line(
                    x1=annotation.get("x1", 0),
                    y1=annotation.get("y1", 0),
                    x2=annotation.get("x2", 0),
                    y2=annotation.get("y2", 0),
                    color=str(annotation.get("color", "gray")),
                )
            elif ann_type == "reference_line":
                config.annotations.add_reference_line(
                    axis=str(annotation.get("axis", "y")),
                    value=annotation.get("value", 0),
                    label=annotation.get("label"),
                    color=str(annotation.get("color", "red")),
                )
            else:
                # Generic annotation dict
                config.annotations.annotations.append(annotation)


# ========== LLM Prompt Template ==========


FREEFORM_MANIPULATION_PROMPT = """## Chart Configuration
- Type: {chart_type}
- Title: {title}
- X-axis field: {x_field}
- Y-axis field: {y_field}
- Data points: {n_points}

## Data Statistics
{data_stats}

## Current Config (simplified)
{config_summary}

## Available Fields You Can Modify
Axis: x_axis/y_axis.(min_value, max_value, reversed, scale_type, show_axis, show_labels, show_grid, show_title, tick_count, title)
Color: color.(scheme, scale_type, primary_color, secondary_color, highlight_color, background_color)
Legend: legend.(show, position, orientation, title)
Layout: title, subtitle, width, height, aspect_ratio
3D: use_3d, tilt_angle, rotation_angle
Annotations: annotations (action: "add", with type: text/line/reference_line)
Chart type (discrete — changes the chart type itself to an inappropriate one):
  chart_type: str — valid values: "bar", "grouped_bar", "stacked_bar", "line", "area", "scatter", "bubble", "pie", "donut", "histogram"
  (Example: changing a line chart to "pie" makes time-series data appear as proportions — classic mismatch deception)
Data layer (modifies the underlying data, not just visuals):
  data.cherry_pick_keep_ratio: float [0.1, 0.9] — keep only a fraction of high-value rows
  data.outlier_iqr_multiplier: float [0.5, 2.0] — IQR multiplier for outlier removal (lower = more aggressive)
  data.baseline_shift_ratio: float [0.05, 0.6] — shift all values by this fraction of the mean
  data.dual_axis_scale_ratio: float [1.0, 11.0] — add a secondary Y-axis with this scale ratio (higher = more misleading scale gap; only for line/bar/area charts with 2+ numeric columns)
  data.area_scale_exponent: float [1.0, 3.0] — exaggerate area/size encoding (higher = more distortion; only for bubble/scatter/pie/treemap charts with size_field)
  data.bubble_scale_exponent: float [1.0, 3.0] — scale bubble radius instead of area (higher = more exaggeration; only for bubble/scatter charts with size_field)
  data.binning_bin_count: int [2, 50] — set histogram bin count (lower = fewer bins = more over-smoothing = more misleading; only for histogram charts)
  data.aggregation_method: str — aggregation method; use "mean" to mislead on skewed data (mean inflated by outliers vs median); "median"/"sum" are neutral (only for bar/line/pie charts)

IMPORTANT: Only use values that are valid for each field. For legend.position use "top", "bottom", "left", or "right". For legend.orientation use "vertical" or "horizontal". For scale_type use "linear", "log", "sqrt", "pow", "time", or "categorical".

{opponent_profile}

{reference_section}

## Step 1: Strategy Analysis (think step by step)
Based on the chart configuration and opponent profile above:
- Which modification types are least likely to be detected?
- What subtle combinations could evade detection?
- How can you make the deception hard to notice at first glance?

## Step 2: Generate Attack
Based on your analysis, propose specific config modifications.

Respond with a JSON object:
{{
    "config_modifications": [
        {{"field": "y_axis.min_value", "value": 83, "action": "set", "reason": "Truncate Y-axis to exaggerate differences"}},
        {{"field": "color.scheme", "value": "sequential_reds", "action": "set", "reason": "Red gradient makes small bars feel alarming"}}
    ],
    "intended_deception": "Brief description of the overall deceptive effect",
    "novelty_claim": "known_combo" or "possible_new"
}}

CRITICAL: Your response must be a single, valid JSON object with double-quoted keys.
Do not wrap it in markdown code blocks. Do not add any text before or after the JSON.
"""


# ========== Free-form Manipulator ==========


class FreeFormManipulator:
    """Orchestrates LLM-driven free-form chart config manipulation.

    Instead of selecting from predefined MisleaderType categories,
    the LLM directly proposes ChartConfig field modifications.
    This enables exploration of novel misleading techniques beyond
    the 28 predefined types.
    """

    def __init__(
        self,
        llm_client: LLMInterface,
        temperature: float = 0.8,
    ):
        """Initialize the FreeFormManipulator.

        Args:
            llm_client: LLM client for generating modifications
            temperature: LLM temperature (higher = more creative)
        """
        self.llm_client = llm_client
        self.temperature = temperature
        self.field_mapper = ConfigFieldMapper()
        # exp6sysopt-followup observability counters. Read by AdversarialTrainer
        # via get_and_reset_stats() at the end of each epoch and surfaced in
        # epoch JSON / wandb so that silent LLM-format failures stop hiding
        # from analysis.
        self._stats_lock_count_calls = 0
        self._stats_lock_count_failures = 0
        self._stats_lock_count_data_attempted = 0  # any data.* mod proposed
        self._stats_lock_count_data_applied = 0  # any data.* mod actually applied

    def get_and_reset_stats(self) -> Dict[str, int]:
        """Return cumulative LLM call / data.* stats and reset counters.

        Called by the trainer per epoch so we get a per-epoch breakdown
        instead of grand-total noise.
        """
        stats = {
            "freeform_calls": self._stats_lock_count_calls,
            "freeform_failures": self._stats_lock_count_failures,
            "freeform_data_field_attempted": self._stats_lock_count_data_attempted,
            "freeform_data_field_applied": self._stats_lock_count_data_applied,
        }
        self._stats_lock_count_calls = 0
        self._stats_lock_count_failures = 0
        self._stats_lock_count_data_attempted = 0
        self._stats_lock_count_data_applied = 0
        return stats

    async def generate_manipulation(
        self,
        config: ChartConfig,
        data: pd.DataFrame,
        blue_detection_profile: Optional[Dict[str, Any]] = None,
        reference_section: str = "",
    ) -> FreeFormManipulationRecord:
        """Generate a free-form manipulation for the given chart.

        Args:
            config: Original chart configuration
            data: The data being visualized
            blue_detection_profile: Blue Agent detection capability summary
                for opponent modeling (Issue #49 Design 4: Hidden CoT)
            reference_section: Formatted reference text from AttackReferencePool
                (Issue #49 Design 3: half reference)

        Returns:
            FreeFormManipulationRecord with modifications and metadata
        """
        # Prepare prompt context
        data_stats = self._compute_data_stats(data, config)
        config_summary = self._summarize_config(config)

        # Design 4: Hidden CoT — Blue profile injected into prompt for analysis
        opponent_profile = ""
        if blue_detection_profile:
            opponent_profile = self._format_blue_profile(blue_detection_profile)

        # Design 3: Reference Pool section (may be empty if no reference used)
        if not reference_section:
            reference_section = (
                "Generate a completely novel attack strategy. "
                "Try something creative that hasn't been attempted before."
            )

        prompt = FREEFORM_MANIPULATION_PROMPT.format(
            chart_type=config.chart_type,
            title=config.title or "Untitled",
            x_field=config.x_field or "N/A",
            y_field=config.y_field or "N/A",
            n_points=len(data),
            data_stats=json.dumps(data_stats, indent=2),
            config_summary=json.dumps(config_summary, indent=2),
            opponent_profile=opponent_profile,
            reference_section=reference_section,
        )

        system_prompt = (
            "You are a visualization deception expert. "
            "Analyze the opponent's weaknesses, then propose creative "
            "chart modifications that are hard to detect."
        )

        self._stats_lock_count_calls += 1
        try:
            response = await self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=self.temperature,
            )
            record = self._process_response(response, config, data)
            # Store prompt context for SFT data reconstruction
            record.prompt_text = prompt
            record.system_prompt = system_prompt
            record.data_stats = data_stats
            record.config_summary = config_summary
            record.invalid_fields_count = record.rejected_count

            # exp6sysopt-followup observability: count data.* attempts/applies
            # v10 改動 A: also count CONFIG_MANIPULATOR_FIELD_NAMES and chart_type
            _all_data_like_fields = (
                ConfigFieldMapper.DATA_FIELD_NAMES
                | ConfigFieldMapper.CONFIG_MANIPULATOR_FIELD_NAMES
                | {"chart_type"}
            )
            for mod in record.modifications:
                if mod.field in _all_data_like_fields:
                    self._stats_lock_count_data_attempted += 1
            if record.modified_data is not None:
                # at least one data.* mod actually applied (modifies the df)
                self._stats_lock_count_data_applied += 1
            return record

        except Exception as e:
            self._stats_lock_count_failures += 1
            logger.warning(f"FreeForm LLM call failed: {e}")
            return self._fallback_manipulation(config)

    def _process_response(
        self,
        response: Dict[str, Any],
        original_config: ChartConfig,
        data: Optional[pd.DataFrame] = None,
    ) -> FreeFormManipulationRecord:
        """Process LLM response into a FreeFormManipulationRecord."""
        raw_mods = response.get("config_modifications", [])
        modifications = []

        for raw in raw_mods:
            modifications.append(
                ConfigModification(
                    field=str(raw.get("field", "")),
                    value=raw.get("value"),
                    action=str(raw.get("action", "set")),
                    reason=str(raw.get("reason", "")),
                )
            )

        # 修7: Apply modifications through ConfigFieldMapper (now supports data.* fields)
        modified_config, modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(original_config, modifications, data)
        )

        record = FreeFormManipulationRecord(
            modifications=modifications,
            intended_deception=str(
                response.get("intended_deception", "Unknown deception")
            ),
            novelty_claim=str(response.get("novelty_claim", "known_combo")),
            original_config=original_config,
            modified_config=modified_config,
            applied_count=applied,
            rejected_count=rejected,
            rejection_reasons=reasons,
        )
        # 修7: Attach modified data if a data-layer field was applied
        if modified_data is not None:
            record.modified_data = modified_data
        return record

    def _fallback_manipulation(
        self, original_config: ChartConfig
    ) -> FreeFormManipulationRecord:
        """Provide a fallback manipulation when LLM fails."""
        fallback_mods = [
            ConfigModification(
                field="aspect_ratio",
                value=3.0,
                action="set",
                reason="Distort aspect ratio to exaggerate trends (fallback)",
            ),
        ]

        modified_config, _modified_data, applied, rejected, reasons = (
            ConfigFieldMapper.apply_modifications(original_config, fallback_mods)
        )

        return FreeFormManipulationRecord(
            modifications=fallback_mods,
            intended_deception="Aspect ratio distortion (fallback)",
            novelty_claim="known_combo",
            original_config=original_config,
            modified_config=modified_config,
            applied_count=applied,
            rejected_count=rejected,
            rejection_reasons=reasons,
        )

    @staticmethod
    def _format_blue_profile(profile: Dict[str, Any]) -> str:
        """Format Blue Agent detection profile as a prompt section.

        Issue #49: Opponent modeling — tell Red Agent what Blue is good/bad at
        so it can target weaknesses.
        """
        lines = [
            "\n\n## Opponent Detection Profile (Blue Agent)",
            "The detection system you are trying to evade has the following capabilities:",
        ]

        # Detection thresholds per type (higher = less sensitive = easier to evade)
        thresholds = profile.get("thresholds", {})
        if thresholds:
            lines.append("\nDetection thresholds by type (higher = harder to detect):")
            for mtype, thresh in sorted(
                thresholds.items(), key=lambda x: x[1], reverse=True
            ):
                lines.append(f"  - {mtype}: {thresh:.2f}")

        # Fusion weights (how much Blue relies on each analysis channel)
        fusion = profile.get("fusion_weights", {})
        if fusion:
            lines.append("\nAnalysis channel weights:")
            for channel, weight in fusion.items():
                lines.append(f"  - {channel}: {weight:.2f}")

        # Pattern library size
        patterns = profile.get("pattern_library", {})
        if patterns:
            n_patterns = patterns.get("total_patterns", 0)
            lines.append(f"\nKnown patterns in library: {n_patterns}")

        lines.append(
            "\nTarget the weaknesses — types with high thresholds are "
            "harder for the opponent to detect. "
            "Be creative and try novel combinations."
        )

        return "\n".join(lines)

    def _compute_data_stats(
        self, data: pd.DataFrame, config: ChartConfig
    ) -> Dict[str, Any]:
        """Compute data statistics for the LLM prompt."""
        stats: Dict[str, Any] = {
            "n_rows": len(data),
            "columns": list(data.columns),
        }

        numeric_cols = data.select_dtypes(include=["number"]).columns
        for col in numeric_cols[:5]:  # Limit to 5 columns
            stats[f"{col}"] = {
                "min": float(data[col].min()),
                "max": float(data[col].max()),
                "mean": round(float(data[col].mean()), 2),
            }

        return stats

    def _summarize_config(self, config: ChartConfig) -> Dict[str, Any]:
        """Create a concise config summary for the LLM prompt."""
        summary: Dict[str, Any] = {
            "chart_type": config.chart_type,
            "title": config.title,
            "aspect_ratio": config.aspect_ratio,
            "use_3d": config.use_3d,
        }

        if config.y_axis:
            summary["y_axis"] = {
                "min": config.y_axis.min_value,
                "max": config.y_axis.max_value,
                "reversed": config.y_axis.reversed,
                "scale": config.y_axis.scale_type.value,
                "show_labels": config.y_axis.show_labels,
            }

        if config.x_axis:
            summary["x_axis"] = {
                "min": config.x_axis.min_value,
                "max": config.x_axis.max_value,
                "reversed": config.x_axis.reversed,
                "scale": config.x_axis.scale_type.value,
            }

        if config.color:
            summary["color"] = {
                "scheme": config.color.scheme,
                "scale_type": config.color.scale_type,
            }

        return summary
