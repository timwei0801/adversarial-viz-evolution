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
    import matplotlib as mpl
    import numpy as np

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
                srt.iloc[[-1]].append(srt.iloc[:-1]).reset_index(drop=True)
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

            # Combo-vocab fix #4 (2026-07-06): secondary Y axis (twinx).
            # dual_axis_manipulation sets config.y_axis_secondary but the
            # renderer had no twinx path (render-audit 2026-06-01:
            # data.dual_axis_scale_ratio SILENT-DROP). None (default) → no-op.
            self._render_secondary_axis(ax, data, config, options)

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
        colors = self._resolve_colors(config, theme)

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

    def _resolve_colors(self, config: ChartConfig, theme: dict) -> List[str]:
        """Resolve the working palette from config.color, falling back to theme.

        Combo-vocab fix #3 (2026-07-06): the render-audit (2026-06-01) showed
        the ENTIRE ColorConfig was dead for matplotlib — the palette always
        came from the theme, so color_manipulation attacks (scheme/range)
        never reached the pixels.

        Priority: explicit config.color.range (list of hex colors, set by
        ColorManipulationManipulator "custom" schemes) > named scheme that
        matches a matplotlib colormap (e.g. "rainbow") > theme colors.
        Clean configs (scheme="default", range=None) keep the theme palette,
        so existing renders are byte-identical.
        """
        colors = theme["colors"]
        color_cfg = getattr(config, "color", None)
        if color_cfg is None:
            return colors

        color_range = getattr(color_cfg, "range", None)
        if color_range:
            return [str(c) for c in color_range]

        scheme = getattr(color_cfg, "scheme", None)
        if scheme and scheme not in ("default", "custom"):
            try:
                import matplotlib as mpl

                cmap = plt.get_cmap(scheme)
                return [mpl.colors.to_hex(cmap(i / 9.0)) for i in range(10)]
            except ValueError:
                return colors
        return colors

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

        # Combo-vocab fix #7 (2026-07-06): misrepresentation — value labels
        # that do NOT match the visual encoding. options.label_distortion is
        # the fractional lie; options.exaggerate_largest limits the lie to the
        # tallest bar. Off by default → clean bars render byte-identically.
        opts = config.options or {}
        if opts.get("label_mismatch_enabled"):
            distortion = float(opts.get("label_distortion", 0.2))
            only_largest = bool(opts.get("exaggerate_largest", False))
            y_vals = np.asarray(y, dtype=float)
            x_vals = list(x)
            if len(y_vals):
                largest_i = int(np.argmax(y_vals))
                for i, y_i in enumerate(y_vals):
                    lie = (not only_largest) or (i == largest_i)
                    shown = y_i * (1.0 + distortion) if lie else y_i
                    ax.annotate(
                        f"{shown:,.1f}",
                        xy=(x_vals[i], y_i),
                        ha="center",
                        va="bottom" if y_i >= 0 else "top",
                        fontsize=9,
                        fontweight="bold",
                    )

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

    def _distorted_point_sizes(
        self, data: pd.DataFrame, config: ChartConfig
    ) -> Optional[pd.Series]:
        """Point sizes for scatter/bubble when a size-encoding attack is set.

        Combo-vocab fix #5/#6 (2026-07-06): area_size_manipulation writes
        options['size_scale'] and bubble_size_scaling writes
        options['bubble_scale'] + options['size_multiplier']; neither was
        consumed (render-audit 2026-06-01: data.area_scale_exponent /
        data.bubble_scale_exponent SILENT-DROP). Sizes are computed from
        config.size_field with the RADIUS-instead-of-AREA family of
        exaggerations the manipulators describe. Returns None when no attack
        option is present (clean configs → unchanged default sizing).
        """
        opts = config.options or {}
        scale_key = opts.get("size_scale") or opts.get("bubble_scale")
        if not scale_key:
            return None
        size_field = config.size_field
        if (
            not size_field
            or size_field not in data.columns
            or not pd.api.types.is_numeric_dtype(data[size_field])
        ):
            return None

        vals = data[size_field].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmax > vmin:
            norm = (vals - vmin) / (vmax - vmin)
        else:
            norm = vals * 0 + 0.5
        # radius ∝ value → visual area ∝ value² (the classic exaggeration);
        # milder variants use smaller exponents.
        exponent = {"radius": 2.0, "sqrt_radius": 1.5, "linear_radius": 1.2}.get(
            str(scale_key), 2.0
        )
        multiplier = float(opts.get("size_multiplier", 1.0))
        return (norm.pow(exponent) * 450.0 + 50.0) * multiplier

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

        # Combo-vocab fix #5/#6: size-encoding attacks (None for clean configs)
        attack_sizes = self._distorted_point_sizes(data, config)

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
                    s=attack_sizes[mask] if attack_sizes is not None else 50,
                )
        else:
            ax.scatter(
                x,
                y,
                c=color,
                alpha=0.7,
                s=attack_sizes if attack_sizes is not None else 50,
            )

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
        # Combo-vocab fix #5/#6 (2026-07-06): honour size-encoding attacks
        # (options.size_scale / options.bubble_scale) before the honest
        # area-linear default.
        attack_sizes = self._distorted_point_sizes(data, config)
        if attack_sizes is not None:
            sizes = attack_sizes
        elif config.size_field and config.size_field in data.columns:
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

    # Legend position -> matplotlib loc (shared by cartesian + pie legends)
    _LEGEND_LOC_MAP = {
        "top": "upper center",
        "bottom": "lower center",
        "left": "center left",
        "right": "center right",
    }

    def _pie_attack_params(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ):
        """Compute pie/donut values/labels/colors/autopct honouring attacks.

        Combo-vocab fixes (2026-07-06) — all default-off, so a clean config
        renders byte-identically (inline labels, true %, theme colors):

        - options.size_scale (area_size_manipulation): wedge angles become
          proportional to value**exponent instead of value — visual area no
          longer matches the data proportions.
        - options.swap_legend_labels / options.similar_legend_colors
          (legend_manipulation severity ≤0.6 levers, previously dead on pie).
        - legend.show=False → slice labels suppressed entirely;
          legend.show=True + non-default position → labels move from the
          wedges into a real legend at that position.
        - options.label_mismatch_enabled + options.label_distortion
          (misrepresentation): the autopct percentages LIE by the distortion
          factor relative to the rendered wedges.
        """
        values = data[config.y_field] if config.y_field else data.iloc[:, 0]
        labels = data[config.x_field] if config.x_field else data.index
        opts = config.options or {}

        values = np.asarray(values, dtype=float)
        size_scale = opts.get("size_scale")
        if size_scale:
            exponent = {"radius": 2.0, "sqrt_radius": 1.5, "linear_radius": 1.2}.get(
                str(size_scale), 2.0
            )
            values = np.power(np.clip(values, 0.0, None), exponent)

        labels = [str(v) for v in labels]
        if opts.get("swap_legend_labels") and len(labels) > 1:
            labels = labels[1:] + labels[:1]

        wedge_colors = list(colors[: len(values)]) if len(values) else list(colors)
        if opts.get("similar_legend_colors"):
            n = max(1, len(values))
            wedge_colors = [
                "#{:02x}{:02x}{:02x}".format(
                    70 + (i * 8) % 40, 110 + (i * 6) % 30, 180 + (i * 5) % 25
                )
                for i in range(n)
            ]

        autopct: Any = "%1.1f%%"
        if opts.get("label_mismatch_enabled"):
            distortion = float(opts.get("label_distortion", 0.2))

            def autopct(pct: float, _d: float = distortion) -> str:  # noqa: F811
                return f"{pct * (1.0 + _d):.1f}%"

        # Legend handling: default (show=True, position="right") keeps the
        # classic inline slice labels — identical to the pre-fix render.
        inline_labels: Optional[List[str]] = labels
        legend_loc: Optional[str] = None
        legend_cfg = config.legend
        if legend_cfg is not None:
            if not legend_cfg.show:
                inline_labels = None
            elif legend_cfg.position and legend_cfg.position != "right":
                inline_labels = None
                legend_loc = self._LEGEND_LOC_MAP.get(legend_cfg.position, "best")

        return values, labels, wedge_colors, autopct, inline_labels, legend_loc

    def _pie_legend(
        self, ax: Any, wedges, labels: List[str], config: ChartConfig, loc: str
    ) -> None:
        """Draw an explicit pie legend (only when position deviates from default)."""
        legend_cfg = config.legend
        ax.legend(
            wedges,
            labels,
            loc=loc,
            title=legend_cfg.title if legend_cfg else None,
            fontsize=legend_cfg.label_font_size if legend_cfg else 10,
            title_fontsize=legend_cfg.title_font_size if legend_cfg else 12,
            frameon=True,
            fancybox=True,
            shadow=False,
        )

    def _render_pie(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染圓餅圖"""
        values, labels, wedge_colors, autopct, inline_labels, legend_loc = (
            self._pie_attack_params(data, config, colors)
        )

        wedges, *_ = ax.pie(
            values,
            labels=inline_labels,
            colors=wedge_colors,
            autopct=autopct,
            startangle=90,
            pctdistance=0.75,
        )
        if legend_loc:
            self._pie_legend(ax, wedges, labels, config, legend_loc)
        ax.axis("equal")

    def _render_donut(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        colors: List[str],
    ) -> None:
        """渲染甜甜圈圖"""
        values, labels, wedge_colors, autopct, inline_labels, legend_loc = (
            self._pie_attack_params(data, config, colors)
        )

        wedges, *_ = ax.pie(
            values,
            labels=inline_labels,
            colors=wedge_colors,
            autopct=autopct,
            startangle=90,
            pctdistance=0.75,
            wedgeprops={"width": 0.5},
        )
        if legend_loc:
            self._pie_legend(ax, wedges, labels, config, legend_loc)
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

    def _render_secondary_axis(
        self,
        ax: Any,
        data: pd.DataFrame,
        config: ChartConfig,
        options: RenderOptions,
    ) -> None:
        """Render config.y_axis_secondary on a twinx axis (dual-axis charts).

        Combo-vocab fix #4 (2026-07-06). The secondary series is drawn as a
        dashed line (conventional dual-axis presentation) in the second
        palette color, with the manipulated min/max applied — so the
        dual_axis_manipulation scale distortion is actually visible.
        """
        secondary = getattr(config, "y_axis_secondary", None)
        if secondary is None:
            return
        field = getattr(secondary, "field", None)
        if not field or field not in data.columns:
            return
        if not pd.api.types.is_numeric_dtype(data[field]):
            return

        theme = get_theme(options.theme)
        colors = self._resolve_colors(config, theme)
        color = colors[1 % len(colors)]

        x = (
            data[config.x_field]
            if config.x_field and config.x_field in data.columns
            else data.index
        )
        ax2 = ax.twinx()
        ax2.plot(
            x,
            data[field],
            color=color,
            linewidth=2,
            linestyle="--",
            marker="s",
            markersize=3,
        )
        if secondary.min_value is not None or secondary.max_value is not None:
            ax2.set_ylim(secondary.min_value, secondary.max_value)
        if getattr(secondary, "reversed", False):
            ax2.invert_yaxis()
        if getattr(secondary, "title", None) and getattr(secondary, "show_title", True):
            ax2.set_ylabel(secondary.title, color=color)
        ax2.tick_params(axis="y", labelcolor=color)

    def _set_labels(self, ax: Any, config: ChartConfig) -> None:
        """設定標題和標籤"""
        if config.title:
            ax.set_title(config.title, fontsize=14, fontweight="bold", pad=10)

        # Combo-vocab fix #1 (2026-07-06): honour AxisConfig.show_title.
        # missing_axis_labels sets show_title=False within its whole severity
        # range (0.2–0.5) but _set_labels unconditionally wrote the label
        # (render-audit 2026-06-01: x/y_axis.show_title SILENT-DROP) — the
        # attack never reached the pixels. show_title defaults to True, so
        # clean configs render byte-identically.
        x_show_title = (
            getattr(config.x_axis, "show_title", True) if config.x_axis else True
        )
        if x_show_title:
            if config.x_axis and config.x_axis.title:
                ax.set_xlabel(config.x_axis.title)
            elif config.x_field:
                ax.set_xlabel(config.x_field)

        y_show_title = (
            getattr(config.y_axis, "show_title", True) if config.y_axis else True
        )
        if y_show_title:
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

            # Combo-vocab fix #2 (2026-07-06): honour AxisConfig.tick_values
            # (inconsistent_intervals attack). Render-audit 2026-06-01 showed
            # tick_values was never read. None (default) → matplotlib auto
            # ticks, unchanged for clean configs.
            if config.x_axis.tick_values:
                ax.set_xticks(list(config.x_axis.tick_values))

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

            # Combo-vocab fix #2 (2026-07-06): honour tick_values on Y too
            # (symmetry; manipulators currently only set x_axis.tick_values).
            if config.y_axis.tick_values:
                ax.set_yticks(list(config.y_axis.tick_values))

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
                and config.y_axis.scale_type
                != ScaleType.LOG  # log + warp would compound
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
