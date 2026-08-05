"""Plotly 渲染器

使用 Plotly 作為後端的圖表渲染器。
適合產生互動式圖表，支援 HTML 輸出。
"""

from typing import Any, Dict, Optional

import pandas as pd
from loguru import logger

from ..data.chart_config import ChartConfig, ChartType, ScaleType
from .base import (
    BaseRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
    get_theme,
)

# 延遲導入 Plotly
try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    px = None
    go = None


class PlotlyRenderer(BaseRenderer):
    """Plotly 渲染器

    特點：
    - 互動式圖表（縮放、平移、懸停）
    - 支援 HTML、PNG、SVG、PDF 輸出
    - 豐富的動畫效果
    - 適合 Web 呈現和探索性數據分析
    """

    def __init__(self, options: Optional[RenderOptions] = None):
        if not PLOTLY_AVAILABLE:
            raise ImportError(
                "plotly package is not installed. "
                "Install it with: pip install plotly kaleido"
            )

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
            ChartType.TREEMAP,
            ChartType.SANKEY,
            ChartType.RADAR,
        ]

        # 支援的輸出格式
        self._supported_formats = [
            OutputFormat.HTML,
            OutputFormat.PNG,
            OutputFormat.SVG,
            OutputFormat.PDF,
            OutputFormat.JSON,
        ]

    @property
    def backend(self) -> RendererBackend:
        return RendererBackend.PLOTLY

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
            # 根據圖表類型建立圖表
            chart_type = ChartType(config.chart_type)
            fig = self._create_chart(data, config, chart_type, options)

            # 套用佈局設定
            self._apply_layout(fig, config, options)

            # 設定互動選項
            self._configure_interactivity(fig, config, options)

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
                    "interactive": options.output_format == OutputFormat.HTML,
                },
            )

        except Exception as e:
            logger.error(f"Plotly render failed: {e}")
            return RenderResult(
                success=False,
                backend=self.backend,
                output_format=options.output_format,
                error_message=str(e),
            )

    def _create_chart(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        chart_type: ChartType,
        options: RenderOptions,
    ) -> Any:
        """根據圖表類型建立 Plotly 圖表"""
        theme = get_theme(options.theme)

        if chart_type == ChartType.BAR:
            return self._create_bar(data, config, theme)
        elif chart_type == ChartType.GROUPED_BAR:
            return self._create_grouped_bar(data, config, theme)
        elif chart_type == ChartType.STACKED_BAR:
            return self._create_stacked_bar(data, config, theme)
        elif chart_type == ChartType.LINE:
            return self._create_line(data, config, theme)
        elif chart_type == ChartType.AREA:
            return self._create_area(data, config, theme)
        elif chart_type == ChartType.SCATTER:
            return self._create_scatter(data, config, theme)
        elif chart_type == ChartType.BUBBLE:
            return self._create_bubble(data, config, theme)
        elif chart_type == ChartType.PIE:
            return self._create_pie(data, config, theme)
        elif chart_type == ChartType.DONUT:
            return self._create_donut(data, config, theme)
        elif chart_type == ChartType.HISTOGRAM:
            return self._create_histogram(data, config, theme)
        elif chart_type == ChartType.BOX:
            return self._create_box(data, config, theme)
        elif chart_type == ChartType.VIOLIN:
            return self._create_violin(data, config, theme)
        elif chart_type == ChartType.HEATMAP:
            return self._create_heatmap(data, config, theme)
        elif chart_type == ChartType.TREEMAP:
            return self._create_treemap(data, config, theme)
        elif chart_type == ChartType.SANKEY:
            return self._create_sankey(data, config, theme)
        elif chart_type == ChartType.RADAR:
            return self._create_radar(data, config, theme)
        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

    def _create_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立長條圖"""
        fig = px.bar(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_grouped_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立分組長條圖"""
        fig = px.bar(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            barmode="group",
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_stacked_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立堆疊長條圖"""
        fig = px.bar(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            barmode="stack",
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_line(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立折線圖"""
        fig = px.line(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            markers=True,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_area(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立面積圖"""
        fig = px.area(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_scatter(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立散點圖"""
        fig = px.scatter(
            data,
            x=config.x_field,
            y=config.y_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_bubble(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立氣泡圖"""
        fig = px.scatter(
            data,
            x=config.x_field,
            y=config.y_field,
            size=config.size_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_pie(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立圓餅圖"""
        fig = px.pie(
            data,
            names=config.x_field,
            values=config.y_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_donut(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立甜甜圈圖"""
        fig = px.pie(
            data,
            names=config.x_field,
            values=config.y_field,
            hole=0.4,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_histogram(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立直方圖"""
        # Render-audit fix (2026-06-08): BinningManipulator writes
        # options['bin_count'] (manipulators/data.py ~line 481) but this
        # renderer historically read only options['bins'] → bin-count attacks
        # were silently dropped.  Mirror matplotlib_renderer.py:589 precedence:
        # honour 'bin_count' first, then 'bins', then default 30.
        nbins = config.options.get("bin_count", config.options.get("bins", 30))
        # Render-audit fix (2026-06-08, agent-C): build_baseline_chart leaves
        # x_field=None for histograms (the value column is y_field). px.histogram
        # with x=None falls into wide-form inference over ALL columns and RAISES
        # "cannot process wide-form data with columns of different type" whenever
        # the frame carries any non-numeric column (the common case for real
        # training data) — the entire render fails. Bin along the explicit
        # numeric field instead of relying on wide-form inference.
        hist_field = config.x_field or config.y_field
        if hist_field is None or hist_field not in data.columns:
            numeric_cols = list(data.select_dtypes(include="number").columns)
            hist_field = numeric_cols[0] if numeric_cols else config.x_field
        fig = px.histogram(
            data,
            x=hist_field,
            color=config.color_field,
            nbins=nbins,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_box(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立箱形圖"""
        fig = px.box(
            data,
            x=config.x_field if config.color_field else None,
            y=config.y_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_violin(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立小提琴圖"""
        fig = px.violin(
            data,
            x=config.x_field if config.color_field else None,
            y=config.y_field,
            color=config.color_field,
            box=True,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_heatmap(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立熱力圖"""
        # 如果有明確的欄位設定，建立 pivot table
        if config.x_field and config.y_field:
            value_field = config.color_field or config.size_field
            if value_field:
                pivot_data = data.pivot_table(
                    index=config.y_field,
                    columns=config.x_field,
                    values=value_field,
                    aggfunc="mean",
                )
                fig = px.imshow(
                    pivot_data,
                    color_continuous_scale="YlOrRd",
                    aspect="auto",
                )
            else:
                # 計數
                pivot_data = data.pivot_table(
                    index=config.y_field,
                    columns=config.x_field,
                    aggfunc="size",
                    fill_value=0,
                )
                fig = px.imshow(
                    pivot_data,
                    color_continuous_scale="YlOrRd",
                    aspect="auto",
                )
        else:
            # 直接使用數值欄位
            numeric_data = data.select_dtypes(include=["number"])
            fig = px.imshow(
                numeric_data,
                color_continuous_scale="YlOrRd",
                aspect="auto",
            )
        return fig

    def _create_treemap(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立樹狀圖"""
        path_fields = config.options.get("path", [config.x_field])
        fig = px.treemap(
            data,
            path=path_fields,
            values=config.y_field,
            color=config.color_field,
            color_discrete_sequence=theme["colors"],
        )
        return fig

    def _create_sankey(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立桑基圖"""
        # 桑基圖需要特殊的數據格式
        # 預期 data 有 source, target, value 欄位
        source_field = config.options.get("source", "source")
        target_field = config.options.get("target", "target")
        value_field = config.y_field or config.options.get("value", "value")

        # 建立節點列表
        all_nodes = list(set(data[source_field].tolist() + data[target_field].tolist()))
        node_indices = {node: i for i, node in enumerate(all_nodes)}

        fig = go.Figure(
            data=[
                go.Sankey(
                    node=dict(
                        pad=15,
                        thickness=20,
                        line=dict(color="black", width=0.5),
                        label=all_nodes,
                        color=theme["colors"][: len(all_nodes)],
                    ),
                    link=dict(
                        source=[node_indices[s] for s in data[source_field]],
                        target=[node_indices[t] for t in data[target_field]],
                        value=data[value_field],
                    ),
                )
            ]
        )
        return fig

    def _create_radar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立雷達圖"""
        # 雷達圖需要特殊處理
        categories = (
            data[config.x_field].tolist() if config.x_field else data.index.tolist()
        )
        values = (
            data[config.y_field].tolist()
            if config.y_field
            else data.iloc[:, 0].tolist()
        )

        # 閉合圖形
        categories = categories + [categories[0]]
        values = values + [values[0]]

        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories,
                fill="toself",
                fillcolor=theme["colors"][0],
                line_color=theme["colors"][0],
                opacity=0.6,
            )
        )
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True),
            ),
        )
        return fig

    def _apply_layout(
        self, fig: Any, config: ChartConfig, options: RenderOptions
    ) -> None:
        """套用佈局設定"""
        theme = get_theme(options.theme)
        width, height = self._get_dimensions(config, options)

        layout_updates = {
            "width": width,
            "height": height,
            "title": (
                {
                    "text": config.title,
                    "font": {"size": options.title_font_size},
                }
                if config.title
                else None
            ),
            "paper_bgcolor": (
                "rgba(0,0,0,0)"
                if options.transparent_background
                else theme["background"]
            ),
            "plot_bgcolor": (
                "rgba(0,0,0,0)"
                if options.transparent_background
                else theme["background"]
            ),
            "font": {
                "family": options.font_family,
                "size": options.label_font_size,
                "color": theme["text_color"],
            },
            "margin": dict(
                l=config.margin.get("left", 50),
                r=config.margin.get("right", 50),
                t=config.margin.get("top", 50) + (30 if config.title else 0),
                b=config.margin.get("bottom", 50),
            ),
        }

        # 移除 None 值
        layout_updates = {k: v for k, v in layout_updates.items() if v is not None}

        fig.update_layout(**layout_updates)

        # 設定 X 軸
        if config.x_axis:
            x_axis_config = self._build_axis_config(config.x_axis, theme)
            if config.x_axis.title:
                x_axis_config["title"] = config.x_axis.title
            fig.update_xaxes(**x_axis_config)

        # 設定 Y 軸
        if config.y_axis:
            y_axis_config = self._build_axis_config(config.y_axis, theme)
            if config.y_axis.title:
                y_axis_config["title"] = config.y_axis.title
            fig.update_yaxes(**y_axis_config)

        # 設定圖例
        if config.legend:
            legend_config = {
                "visible": config.legend.show,
                "title": {"text": config.legend.title} if config.legend.title else None,
                "font": {"size": config.legend.label_font_size},
            }

            # 位置對應
            position_map = {
                "top": {
                    "orientation": "h",
                    "yanchor": "bottom",
                    "y": 1.02,
                    "xanchor": "center",
                    "x": 0.5,
                },
                "bottom": {
                    "orientation": "h",
                    "yanchor": "top",
                    "y": -0.15,
                    "xanchor": "center",
                    "x": 0.5,
                },
                "left": {
                    "orientation": "v",
                    "yanchor": "middle",
                    "y": 0.5,
                    "xanchor": "right",
                    "x": -0.1,
                },
                "right": {
                    "orientation": "v",
                    "yanchor": "middle",
                    "y": 0.5,
                    "xanchor": "left",
                    "x": 1.02,
                },
            }
            if config.legend.position in position_map:
                legend_config.update(position_map[config.legend.position])

            fig.update_layout(legend=legend_config)

        # 添加註解
        self._add_annotations(fig, config)

    def _build_axis_config(
        self, axis_config: Any, theme: Dict[str, Any]
    ) -> Dict[str, Any]:
        """建立軸配置"""
        config = {
            "showgrid": axis_config.show_grid,
            "gridcolor": theme["grid_color"],
            "showline": axis_config.show_axis,
            "showticklabels": axis_config.show_labels,
        }

        # 軸範圍
        # Render-audit fix (2026-06-08): for a LOG axis Plotly interprets
        # `range` as log10 EXPONENTS, not data values. Passing a data-unit range
        # (e.g. [-217, 2405]) makes Plotly draw 10^-217..10^2405 → "NaN×10^Inf"
        # tick labels and a collapsed line (non_linear_scale attacks were
        # rendering as garbage, not as a valid log chart). Convert a positive
        # range to log10; otherwise leave it unset so Plotly autoscales the log
        # axis. Linear/time axes keep the data-unit range unchanged.
        is_log = axis_config.scale_type == ScaleType.LOG
        if axis_config.min_value is not None or axis_config.max_value is not None:
            if is_log:
                import math

                mn, mx = axis_config.min_value, axis_config.max_value
                if mn is not None and mx is not None and mn > 0 and mx > 0:
                    config["range"] = [math.log10(mn), math.log10(mx)]
                # else: autoscale (avoid NaN/overflow on non-positive log range)
            else:
                config["range"] = [axis_config.min_value, axis_config.max_value]

        # 刻度類型
        if is_log:
            config["type"] = "log"
        elif axis_config.scale_type == ScaleType.TIME:
            config["type"] = "date"

        # 反轉
        if axis_config.reversed:
            config["autorange"] = "reversed"

        return config

    def _add_annotations(self, fig: Any, config: ChartConfig) -> None:
        """添加註解"""
        if not config.annotations:
            return

        for ann in config.annotations.annotations:
            if ann["type"] == "text":
                fig.add_annotation(
                    x=ann["x"],
                    y=ann["y"],
                    text=ann["text"],
                    font=dict(
                        size=ann.get("font_size", 12),
                        color=ann.get("color", "black"),
                    ),
                    showarrow=False,
                )
            elif ann["type"] == "line":
                # Mirror matplotlib_renderer.py:825 — draw a connecting line
                # between two data-coordinate points (used by
                # MisleadingAnnotationManipulator to draw trend arrows).
                fig.add_shape(
                    type="line",
                    x0=ann["x1"],
                    y0=ann["y1"],
                    x1=ann["x2"],
                    y1=ann["y2"],
                    line=dict(
                        color=ann.get("color", "gray"),
                        width=ann.get("stroke_width", 1),
                        dash="dash" if ann.get("dash") else "solid",
                    ),
                )
            elif ann["type"] == "reference_line":
                if ann["axis"] == "x":
                    fig.add_vline(
                        x=ann["value"],
                        line_dash="dash" if ann.get("dash") == "dashed" else "solid",
                        line_color=ann.get("color", "red"),
                        annotation_text=ann.get("label", ""),
                    )
                else:
                    fig.add_hline(
                        y=ann["value"],
                        line_dash="dash" if ann.get("dash") == "dashed" else "solid",
                        line_color=ann.get("color", "red"),
                        annotation_text=ann.get("label", ""),
                    )

    def _configure_interactivity(
        self, fig: Any, config: ChartConfig, options: RenderOptions
    ) -> None:
        """設定互動選項"""
        # 工具列設定
        modebar_config = {
            "displayModeBar": True,
            "modeBarButtonsToRemove": [],
        }

        if not options.enable_zoom:
            modebar_config["modeBarButtonsToRemove"].extend(
                ["zoom2d", "zoomIn2d", "zoomOut2d"]
            )

        if not options.enable_pan:
            modebar_config["modeBarButtonsToRemove"].append("pan2d")

        if not options.enable_selection:
            modebar_config["modeBarButtonsToRemove"].extend(["select2d", "lasso2d"])

        # 懸停設定
        if options.enable_hover:
            fig.update_layout(hovermode="closest")
        else:
            fig.update_layout(hovermode=False)

        # Tooltip 設定
        if config.tooltip:
            fig.update_traces(hoverinfo="all")
        else:
            fig.update_traces(hoverinfo="none")

    def _export(
        self, fig: Any, options: RenderOptions
    ) -> tuple[Optional[bytes], Optional[str]]:
        """匯出圖表"""
        if options.output_format == OutputFormat.HTML:
            html_content = fig.to_html(
                include_plotlyjs=options.include_plotly_js,
                full_html=True,
                config={
                    "displayModeBar": True,
                    "scrollZoom": options.enable_zoom,
                },
            )
            return None, html_content

        elif options.output_format == OutputFormat.JSON:
            json_content = fig.to_json()
            return None, json_content

        elif options.output_format in [
            OutputFormat.PNG,
            OutputFormat.SVG,
            OutputFormat.PDF,
        ]:
            format_str = options.output_format.value
            try:
                img_bytes = fig.to_image(
                    format=format_str,
                    width=fig.layout.width,
                    height=fig.layout.height,
                    scale=options.scale,
                )
                if options.output_format == OutputFormat.SVG:
                    return None, img_bytes.decode("utf-8")
                return img_bytes, None
            except Exception as e:
                logger.warning(
                    f"Failed to export to {format_str}: {e}. "
                    "Make sure kaleido is installed: pip install kaleido"
                )
                raise

        return None, None
