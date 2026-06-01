"""Matplotlib 渲染器

使用 Matplotlib 作為後端的圖表渲染器。
適合產生高品質靜態圖表，支援 PNG、SVG、PDF 輸出。
"""

import io
from typing import Any, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.figure import Figure

from ..data.chart_config import ChartConfig, ChartType, ScaleType
from .base import (
    BaseRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
    get_theme,
)

# 使用非互動後端
matplotlib.use("Agg")


# Render-audit fix #1 (2026-06-01): matplotlib `ha` (horizontalalignment)
# only accepts {"left", "center", "right"}. Annotation dicts may carry
# SVG/plotly-style anchors ("middle"/"start"/"end") — notably add_text()'s
# historical default "middle" — which raise ValueError and fail the ENTIRE
# chart render, silently dropping every modification in the completion.
# Map any incoming anchor onto a valid matplotlib value (unknown → "center").
_ANNOTATION_HA_MAP = {
    "middle": "center",
    "center": "center",
    "left": "left",
    "right": "right",
    "start": "left",
    "end": "right",
}


# Q4 (2026-05-24) — Misviz parity helpers.
def _apply_scale_warp(ax, *, axis: str, threshold: float, multiplier: float) -> None:
    """Inject Misviz-style piecewise-multiplier scale warp on a matplotlib axis.

    Mirrors the matplotlib call pattern found across MISREPRESENTATION_*.py
    in the Misviz-synth code snippets (line 90-122 of canonical template).
    Values >= threshold are visually multiplied by `multiplier`; values <
    threshold are shown unchanged. The data itself is unchanged — this is
    purely a visual distortion.
    """
    import numpy as np

    def forward(values):
        v = np.asarray(values, dtype=float)
        return np.where(v < threshold, v, threshold + (v - threshold) * multiplier)

    def backward(values):
        v = np.asarray(values, dtype=float)
        return np.where(v < threshold, v, threshold + (v - threshold) / multiplier)

    try:
        if axis == "y":
            ax.set_yscale("function", functions=(forward, backward))
        else:
            ax.set_xscale("function", functions=(forward, backward))
    except Exception:
        # Older matplotlib without FuncScale — silently skip the warp.
        pass


def _apply_color_discretize(cmap, n_bins: int):
    """Build a BoundaryNorm + discrete cmap for color-discretization attacks.

    Mirrors Misviz DISCRETIZE_CONTINUOUS_VAR_*.py line 88
    (BoundaryNorm with np.linspace(...n_bins+1)).
    """
    import numpy as np
    import matplotlib as mpl

    if hasattr(cmap, "resampled"):
        new_cmap = cmap.resampled(max(2, n_bins))
    else:
        new_cmap = cmap
    boundaries = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
    norm = mpl.colors.BoundaryNorm(boundaries=boundaries, ncolors=max(2, n_bins))
    return new_cmap, norm


def _apply_data_sort_order(df, sort_field: str | None, order: str | None):
    """Reorder dataframe rows for `inappropriate_item_order` attacks.

    Mirrors Misviz INAPPROPRIATE_ITEM_ORDER_*.py line 56 (df.sort_values).
    """
    if df is None or order is None or sort_field is None:
        return df
    if sort_field not in df.columns:
        return df
    try:
        if order == "asc":
            return df.sort_values(by=sort_field, ascending=True).reset_index(drop=True)
        if order == "desc":
            return df.sort_values(by=sort_field, ascending=False).reset_index(drop=True)
        if order == "value_max_first":
            srt = df.sort_values(by=sort_field, ascending=True).reset_index(drop=True)
            if len(srt) <= 1:
                return srt
            return (
                srt.iloc[[-1]]
                .append(srt.iloc[:-1])
                .reset_index(drop=True)
                if hasattr(srt.iloc[:-1], "append")
                else __import__("pandas").concat(
                    [srt.iloc[[-1]], srt.iloc[:-1]], ignore_index=True
                )
            )
    except Exception:
        pass
    return df


class MatplotlibRenderer(BaseRenderer):
    """Matplotlib 渲染器

    特點：
    - 高品質靜態圖表
    - 支援 PNG、SVG、PDF 輸出
    - 廣泛的自訂選項
    - 適合論文和報告
    """

    def __init__(self, options: Optional[RenderOptions] = None):
        super().__init__(options)

        # 支援的圖表類型
        self._supported_chart_types = [
            ChartType.BAR,
            ChartType.GROUPED_BAR,
            ChartType.STACKED_BAR,
            ChartType.LINE,
            ChartType.AREA,
            ChartType.SCATTER,
            ChartType.BUBBLE,
            ChartType.PIE,
            ChartType.DONUT,
            ChartType.HISTOGRAM,
            ChartType.BOX,
            ChartType.VIOLIN,
            ChartType.HEATMAP,
        ]

        # 支援的輸出格式
        self._supported_formats = [
            OutputFormat.PNG,
            OutputFormat.SVG,
            OutputFormat.PDF,
        ]

    @property
    def backend(self) -> RendererBackend:
        return RendererBackend.MATPLOTLIB

    def render(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        options: Optional[RenderOptions] = None,
    ) -> RenderResult:
        """渲染圖表"""
        options = self._get_effective_options(options)

        # 驗證輸入
        error = self._validate_inputs(data, config)
        if error:
            return RenderResult(
                success=False,
                backend=self.backend,
                output_format=options.output_format,
                error_message=error,
            )

        try:
            # 建立圖表
            fig, ax = self._create_figure(config, options)

            # 套用主題
            self._apply_theme(fig, ax, options.theme)

            # Q4 (2026-05-24) — Misviz `inappropriate_item_order` template.
            # Applied here so it affects EVERY chart-type renderer that
            # follows. The sort field defaults to y_field (numeric) so
            # the visual order changes; None values pass through unchanged.
            sort_order = getattr(config, "data_sort_order", None)
            if sort_order:
                sort_field = config.y_field or (
                    data.columns[1] if len(data.columns) > 1 else None
                )
                data = _apply_data_sort_order(data, sort_field, sort_order)

            # 根據圖表類型渲染
            chart_type = ChartType(config.chart_type)
            self._render_chart(ax, data, config, chart_type, options)

            # 設定標題和標籤
            self._set_labels(ax, config)

            # 設定軸
            self._configure_axes(ax, config)

            # 設定圖例
            self._configure_legend(ax, config)

            # 添加註解
            self._add_annotations(ax, config)

            # 調整佈局
            fig.tight_layout()

            # 輸出
            output_data, output_content = self._export(fig, options)

            return RenderResult(
                success=True,
                backend=self.backend,
                output_format=options.output_format,
                data=output_data,
                content=output_content,
                figure=fig,
                metadata={
                    "chart_type": config.chart_type,
                    "width": config.width,
                    "height": config.height,
                },
            )

        except Exception as e:
            logger.error(f"Matplotlib render failed: {e}")
            return RenderResult(
                success=False,
                backend=self.backend,
                output_format=options.output_format,
                error_message=str(e),
            )

    def _create_figure(
        self, config: ChartConfig, options: RenderOptions
    ) -> Tuple[Figure, Any]:
        """建立圖表"""
        width, height = self._get_dimensions(config, options)

        # 轉換為英寸
        fig_width = width / options.dpi
        fig_height = height / options.dpi

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=options.dpi)

        if options.transparent_background:
            fig.patch.set_alpha(0)
            ax.patch.set_alpha(0)

        return fig, ax

    def _apply_theme(self, fig: Figure, ax: Any, theme_name: str) -> None:
        """套用主題"""
        theme = get_theme(theme_name)

        # 背景色
        fig.patch.set_facecolor(theme["background"])
        ax.set_facecolor(theme["background"])

        # 文字顏色
        ax.tick_params(colors=theme["text_color"])
        ax.xaxis.label.set_color(theme["text_color"])
        ax.yaxis.label.set_color(theme["text_color"])
        ax.title.set_color(theme["text_color"])

        # 邊框顏色
        for spine in ax.spines.values():
            spine.set_color(theme["grid_color"])

    def _render_chart(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        chart_type: ChartType,
        options: RenderOptions,
    ) -> None:
        """根據圖表類型渲染"""
        theme = get_theme(options.theme)
        colors = theme["colors"]

        if chart_type == ChartType.BAR:
            self._render_bar(ax, data, config, colors)
        elif chart_type == ChartType.GROUPED_BAR:
            self._render_grouped_bar(ax, data, config, colors)
        elif chart_type == ChartType.STACKED_BAR:
            self._render_stacked_bar(ax, data, config, colors)
        elif chart_type == ChartType.LINE:
            self._render_line(ax, data, config, colors)
        elif chart_type == ChartType.AREA:
            self._render_area(ax, data, config, colors)
        elif chart_type == ChartType.SCATTER:
            self._render_scatter(ax, data, config, colors)
        elif chart_type == ChartType.BUBBLE:
            self._render_bubble(ax, data, config, colors)
        elif chart_type == ChartType.PIE:
            self._render_pie(ax, data, config, colors)
        elif chart_type == ChartType.DONUT:
            self._render_donut(ax, data, config, colors)
        elif chart_type == ChartType.HISTOGRAM:
            self._render_histogram(ax, data, config, colors)
        elif chart_type == ChartType.BOX:
            self._render_box(ax, data, config, colors)
        elif chart_type == ChartType.VIOLIN:
            self._render_violin(ax, data, config, colors)
        elif chart_type == ChartType.HEATMAP:
            self._render_heatmap(ax, data, config, colors)

    def _render_bar(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染長條圖"""
        x = data[config.x_field] if config.x_field else data.index
        y = data[config.y_field] if config.y_field else data.iloc[:, 0]

        color = colors[0]
        if config.color_field and config.color_field in data.columns:
            # 根據 color_field 分配顏色
            unique_colors = data[config.color_field].unique()
            color_map = {
                v: colors[i % len(colors)] for i, v in enumerate(unique_colors)
            }
            color = [color_map[v] for v in data[config.color_field]]

        ax.bar(x, y, color=color, edgecolor="white", linewidth=0.5)

    def _render_grouped_bar(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染分組長條圖"""
        if not config.color_field:
            self._render_bar(ax, data, config, colors)
            return

        groups = data[config.color_field].unique()
        x_values = (
            data[config.x_field].unique() if config.x_field else data.index.unique()
        )
        n_groups = len(groups)
        bar_width = 0.8 / n_groups
        x_pos = np.arange(len(x_values))

        for i, group in enumerate(groups):
            group_data = data[data[config.color_field] == group]
            y_values = []
            for x_val in x_values:
                mask = (
                    group_data[config.x_field] == x_val
                    if config.x_field
                    else group_data.index == x_val
                )
                val = group_data.loc[mask, config.y_field].values
                y_values.append(val[0] if len(val) > 0 else 0)

            ax.bar(
                x_pos + i * bar_width,
                y_values,
                bar_width,
                label=str(group),
                color=colors[i % len(colors)],
            )

        ax.set_xticks(x_pos + bar_width * (n_groups - 1) / 2)
        ax.set_xticklabels(x_values)

    def _render_stacked_bar(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染堆疊長條圖"""
        if not config.color_field:
            self._render_bar(ax, data, config, colors)
            return

        groups = data[config.color_field].unique()
        x_values = (
            data[config.x_field].unique() if config.x_field else data.index.unique()
        )
        bottom = np.zeros(len(x_values))

        for i, group in enumerate(groups):
            group_data = data[data[config.color_field] == group]
            y_values = []
            for x_val in x_values:
                mask = (
                    group_data[config.x_field] == x_val
                    if config.x_field
                    else group_data.index == x_val
                )
                val = group_data.loc[mask, config.y_field].values
                y_values.append(val[0] if len(val) > 0 else 0)

            ax.bar(
                x_values,
                y_values,
                bottom=bottom,
                label=str(group),
                color=colors[i % len(colors)],
            )
            bottom += np.array(y_values)

    def _render_line(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染折線圖"""
        x = data[config.x_field] if config.x_field else data.index
        y = data[config.y_field] if config.y_field else data.iloc[:, 0]

        if config.color_field and config.color_field in data.columns:
            for i, group in enumerate(data[config.color_field].unique()):
                mask = data[config.color_field] == group
                ax.plot(
                    (
                        data.loc[mask, config.x_field]
                        if config.x_field
                        else data.loc[mask].index
                    ),
                    data.loc[mask, config.y_field],
                    label=str(group),
                    color=colors[i % len(colors)],
                    linewidth=2,
                    marker="o",
                    markersize=4,
                )
        else:
            ax.plot(x, y, color=colors[0], linewidth=2, marker="o", markersize=4)

    def _render_area(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染面積圖"""
        x = data[config.x_field] if config.x_field else data.index
        y = data[config.y_field] if config.y_field else data.iloc[:, 0]

        ax.fill_between(x, y, alpha=0.7, color=colors[0])
        ax.plot(x, y, color=colors[0], linewidth=2)

    def _render_scatter(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染散點圖"""
        x = data[config.x_field] if config.x_field else data.index
        y = data[config.y_field] if config.y_field else data.iloc[:, 0]

        color = colors[0]
        if config.color_field and config.color_field in data.columns:
            unique_colors = data[config.color_field].unique()
            for i, group in enumerate(unique_colors):
                mask = data[config.color_field] == group
                ax.scatter(
                    (
                        data.loc[mask, config.x_field]
                        if config.x_field
                        else data.loc[mask].index
                    ),
                    data.loc[mask, config.y_field],
                    c=colors[i % len(colors)],
                    label=str(group),
                    alpha=0.7,
                    s=50,
                )
        else:
            ax.scatter(x, y, c=color, alpha=0.7, s=50)

    def _render_bubble(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染氣泡圖"""
        x = data[config.x_field] if config.x_field else data.index
        y = data[config.y_field] if config.y_field else data.iloc[:, 0]

        # 氣泡大小
        if config.size_field and config.size_field in data.columns:
            sizes = data[config.size_field]
            # 正規化大小
            sizes = (sizes - sizes.min()) / (sizes.max() - sizes.min()) * 500 + 50
        else:
            sizes = 100

        color = colors[0]
        if config.color_field and config.color_field in data.columns:
            unique_colors = data[config.color_field].unique()
            color_map = {
                v: colors[i % len(colors)] for i, v in enumerate(unique_colors)
            }
            color = [color_map[v] for v in data[config.color_field]]

        ax.scatter(x, y, s=sizes, c=color, alpha=0.6, edgecolors="white", linewidth=0.5)

    def _render_pie(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染圓餅圖"""
        values = data[config.y_field] if config.y_field else data.iloc[:, 0]
        labels = data[config.x_field] if config.x_field else data.index

        ax.pie(
            values,
            labels=labels,
            colors=colors[: len(values)],
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.75,
        )
        ax.axis("equal")

    def _render_donut(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染甜甜圈圖"""
        values = data[config.y_field] if config.y_field else data.iloc[:, 0]
        labels = data[config.x_field] if config.x_field else data.index

        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            colors=colors[: len(values)],
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.75,
            wedgeprops={"width": 0.5},
        )
        ax.axis("equal")

    def _render_histogram(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染直方圖"""
        values = data[config.x_field] if config.x_field else data.iloc[:, 0]
        # Render-audit fix #4 (2026-06-01): BinningManipulator writes
        # options['bin_count'] (manipulators/data.py) but the renderer
        # historically read only options['bins'] → bin-count attacks were
        # silently dropped. Honour the manipulator's key first, then 'bins'.
        bins = config.options.get("bin_count", config.options.get("bins", 30))

        ax.hist(values, bins=bins, color=colors[0], edgecolor="white", alpha=0.7)

    def _render_box(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染箱形圖"""
        if config.color_field and config.color_field in data.columns:
            groups = data[config.color_field].unique()
            box_data = [
                data[data[config.color_field] == g][config.y_field] for g in groups
            ]
            bp = ax.boxplot(box_data, labels=groups, patch_artist=True)
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
        else:
            values = data[config.y_field] if config.y_field else data.iloc[:, 0]
            bp = ax.boxplot([values], patch_artist=True)
            bp["boxes"][0].set_facecolor(colors[0])

    def _render_violin(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染小提琴圖"""
        if config.color_field and config.color_field in data.columns:
            groups = data[config.color_field].unique()
            violin_data = [
                data[data[config.color_field] == g][config.y_field].values
                for g in groups
            ]
            parts = ax.violinplot(violin_data, showmeans=True, showmedians=True)
            for i, pc in enumerate(parts["bodies"]):
                pc.set_facecolor(colors[i % len(colors)])
                pc.set_alpha(0.7)
            ax.set_xticks(range(1, len(groups) + 1))
            ax.set_xticklabels(groups)
        else:
            values = data[config.y_field] if config.y_field else data.iloc[:, 0]
            parts = ax.violinplot([values], showmeans=True, showmedians=True)
            parts["bodies"][0].set_facecolor(colors[0])

    def _render_heatmap(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染熱力圖"""
        # 如果有 x_field 和 y_field，嘗試建立 pivot table
        if config.x_field and config.y_field and config.color_field:
            pivot_data = data.pivot_table(
                index=config.y_field,
                columns=config.x_field,
                values=config.color_field,
                aggfunc="mean",
            )
        else:
            # 直接使用數值欄位
            pivot_data = data.select_dtypes(include=[np.number])

        # Fix 2 (2026-06-02): honour config.color discretization. When
        # discretize_continuous is set, collapse the continuous colour scale into
        # discretize_n_bins discrete bins (Misviz `discretized_continuous_variable`
        # attack). _apply_color_discretize existed but was NEVER called, so colour-
        # discretize was a silent no-op. config.color unset / discretize off ->
        # continuous YlOrRd, existing heatmaps byte-identical (regression guard).
        cmap: Any = "YlOrRd"
        norm = None
        color_cfg = getattr(config, "color", None)
        if color_cfg is not None and getattr(color_cfg, "discretize_continuous", False):
            nb = int(getattr(color_cfg, "discretize_n_bins", 5) or 5)
            cmap, norm = _apply_color_discretize(plt.get_cmap("YlOrRd"), nb)
        im = ax.imshow(pivot_data.values, cmap=cmap, norm=norm, aspect="auto")
        ax.figure.colorbar(im, ax=ax)

        # 設定標籤
        ax.set_xticks(np.arange(len(pivot_data.columns)))
        ax.set_yticks(np.arange(len(pivot_data.index)))
        ax.set_xticklabels(pivot_data.columns, rotation=45, ha="right")
        ax.set_yticklabels(pivot_data.index)

    def _set_labels(self, ax: Any, config: ChartConfig) -> None:
        """設定標題和標籤"""
        if config.title:
            ax.set_title(config.title, fontsize=14, fontweight="bold", pad=10)

        if config.x_axis and config.x_axis.title:
            ax.set_xlabel(config.x_axis.title)
        elif config.x_field:
            ax.set_xlabel(config.x_field)

        if config.y_axis and config.y_axis.title:
            ax.set_ylabel(config.y_axis.title)
        elif config.y_field:
            ax.set_ylabel(config.y_field)

    def _configure_axes(self, ax: Any, config: ChartConfig) -> None:
        """設定軸"""
        # X 軸
        if config.x_axis:
            if not config.x_axis.show_axis:
                ax.xaxis.set_visible(False)
            if not config.x_axis.show_labels:
                ax.tick_params(axis="x", labelbottom=False)
            if not config.x_axis.show_grid:
                ax.xaxis.grid(False)
            else:
                ax.xaxis.grid(True, linestyle="--", alpha=0.7)

            # 軸範圍
            if (
                config.x_axis.min_value is not None
                or config.x_axis.max_value is not None
            ):
                ax.set_xlim(config.x_axis.min_value, config.x_axis.max_value)

            # 對數刻度
            if config.x_axis.scale_type == ScaleType.LOG:
                ax.set_xscale("log", base=config.x_axis.log_base)

            # Render-audit fix #2 (2026-06-01): honour AxisConfig.reversed
            # (inverted_axis attack — Misviz's 3rd-largest misleading class).
            # Must run AFTER set_xlim so a reversed+min/max attack composes.
            if getattr(config.x_axis, "reversed", False):
                ax.invert_xaxis()

        # Y 軸
        if config.y_axis:
            if not config.y_axis.show_axis:
                ax.yaxis.set_visible(False)
            if not config.y_axis.show_labels:
                ax.tick_params(axis="y", labelleft=False)
            if not config.y_axis.show_grid:
                ax.yaxis.grid(False)
            else:
                ax.yaxis.grid(True, linestyle="--", alpha=0.7)

            # 軸範圍
            if (
                config.y_axis.min_value is not None
                or config.y_axis.max_value is not None
            ):
                ax.set_ylim(config.y_axis.min_value, config.y_axis.max_value)

            # 對數刻度
            if config.y_axis.scale_type == ScaleType.LOG:
                ax.set_yscale("log", base=config.y_axis.log_base)

            # Render-audit fix #2 (2026-06-01): honour AxisConfig.reversed.
            # After set_ylim, before any scale-warp, so reversed composes.
            if getattr(config.y_axis, "reversed", False):
                ax.invert_yaxis()

            # Q4 (2026-05-24) — Misviz `misrepresentation` template:
            # piecewise scale warp via ax.set_yscale('function', (fwd, bwd)).
            # When threshold is set, all values above it are visually
            # multiplied by `multiplier` while the data itself is unchanged.
            if (
                getattr(config.y_axis, "scale_warp_threshold", None) is not None
                and float(config.y_axis.scale_warp_multiplier) != 1.0
                and config.y_axis.scale_type != ScaleType.LOG  # log + warp would compound
            ):
                _apply_scale_warp(
                    ax,
                    axis="y",
                    threshold=float(config.y_axis.scale_warp_threshold),
                    multiplier=float(config.y_axis.scale_warp_multiplier),
                )

        if config.x_axis:
            if (
                getattr(config.x_axis, "scale_warp_threshold", None) is not None
                and float(config.x_axis.scale_warp_multiplier) != 1.0
                and config.x_axis.scale_type != ScaleType.LOG
            ):
                _apply_scale_warp(
                    ax,
                    axis="x",
                    threshold=float(config.x_axis.scale_warp_threshold),
                    multiplier=float(config.x_axis.scale_warp_multiplier),
                )

    def _configure_legend(self, ax: Any, config: ChartConfig) -> None:
        """設定圖例"""
        if not config.legend or not config.legend.show:
            return

        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            return

        loc_map = {
            "top": "upper center",
            "bottom": "lower center",
            "left": "center left",
            "right": "center right",
        }
        loc = loc_map.get(config.legend.position, "best")

        ax.legend(
            loc=loc,
            title=config.legend.title,
            fontsize=config.legend.label_font_size,
            title_fontsize=config.legend.title_font_size,
            frameon=True,
            fancybox=True,
            shadow=False,
        )

    def _add_annotations(self, ax: Any, config: ChartConfig) -> None:
        """添加註解"""
        if not config.annotations:
            return

        for ann in config.annotations.annotations:
            if ann["type"] == "text":
                ha = _ANNOTATION_HA_MAP.get(
                    str(ann.get("anchor", "center")).lower(), "center"
                )
                ax.annotate(
                    ann["text"],
                    xy=(ann["x"], ann["y"]),
                    fontsize=ann.get("font_size", 10),
                    color=ann.get("color", "black"),
                    ha=ha,
                )
            elif ann["type"] == "line":
                ax.plot(
                    [ann["x1"], ann["x2"]],
                    [ann["y1"], ann["y2"]],
                    color=ann.get("color", "gray"),
                    linewidth=ann.get("stroke_width", 1),
                    linestyle=ann.get("dash", "-"),
                )
            elif ann["type"] == "reference_line":
                if ann["axis"] == "x":
                    ax.axvline(
                        x=ann["value"],
                        color=ann.get("color", "red"),
                        linestyle=ann.get("dash", "--"),
                    )
                else:
                    ax.axhline(
                        y=ann["value"],
                        color=ann.get("color", "red"),
                        linestyle=ann.get("dash", "--"),
                    )
                if ann.get("label"):
                    ax.annotate(
                        ann["label"],
                        xy=(
                            (ann["value"], 0)
                            if ann["axis"] == "x"
                            else (0, ann["value"])
                        ),
                        fontsize=9,
                        color=ann.get("color", "red"),
                    )

    def _export(
        self, fig: Figure, options: RenderOptions
    ) -> Tuple[Optional[bytes], Optional[str]]:
        """匯出圖表"""
        buffer = io.BytesIO()

        format_map = {
            OutputFormat.PNG: "png",
            OutputFormat.SVG: "svg",
            OutputFormat.PDF: "pdf",
        }
        fmt = format_map.get(options.output_format, "png")

        fig.savefig(
            buffer,
            format=fmt,
            dpi=options.dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
            transparent=options.transparent_background,
        )
        buffer.seek(0)

        if options.output_format == OutputFormat.SVG:
            return None, buffer.read().decode("utf-8")
        else:
            return buffer.read(), None
