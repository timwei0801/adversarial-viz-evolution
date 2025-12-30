"""Altair 渲染器

使用 Altair (Vega-Lite) 作為後端的圖表渲染器。
適合宣告式視覺化語法，支援 JSON 規格輸出。
"""

import json
from typing import Any, Dict, Optional

import pandas as pd
from loguru import logger

from ..data.chart_config import ChartConfig, ChartType
from .base import (
    BaseRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
    get_theme,
)

# 延遲導入 Altair
try:
    import altair as alt

    ALTAIR_AVAILABLE = True
except ImportError:
    ALTAIR_AVAILABLE = False
    alt = None


class AltairRenderer(BaseRenderer):
    """Altair 渲染器

    特點：
    - 宣告式視覺化語法
    - 基於 Vega-Lite 規格
    - 支援 JSON、HTML、PNG、SVG 輸出
    - 適合可重現的視覺化研究
    """

    def __init__(self, options: Optional[RenderOptions] = None):
        if not ALTAIR_AVAILABLE:
            raise ImportError(
                "altair package is not installed. "
                "Install it with: pip install altair vl-convert-python"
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
            ChartType.HISTOGRAM,
            ChartType.BOX,
            ChartType.HEATMAP,
        ]

        # 支援的輸出格式
        self._supported_formats = [
            OutputFormat.JSON,
            OutputFormat.HTML,
            OutputFormat.PNG,
            OutputFormat.SVG,
            OutputFormat.PDF,
        ]

    @property
    def backend(self) -> RendererBackend:
        return RendererBackend.ALTAIR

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
            chart = self._create_chart(data, config, chart_type, options)

            # 套用配置
            chart = self._apply_config(chart, config, options)

            # 輸出
            output_data, output_content = self._export(chart, options)

            return RenderResult(
                success=True,
                backend=self.backend,
                output_format=options.output_format,
                data=output_data,
                content=output_content,
                figure=chart,
                metadata={
                    "chart_type": config.chart_type,
                    "width": config.width,
                    "height": config.height,
                    "vega_lite_spec": (
                        chart.to_dict() if hasattr(chart, "to_dict") else None
                    ),
                },
            )

        except Exception as e:
            logger.error(f"Altair render failed: {e}")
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
        """根據圖表類型建立 Altair 圖表"""
        theme = get_theme(options.theme)

        # 設定 Altair 主題
        self._configure_theme(theme)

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
        elif chart_type == ChartType.HISTOGRAM:
            return self._create_histogram(data, config, theme)
        elif chart_type == ChartType.BOX:
            return self._create_box(data, config, theme)
        elif chart_type == ChartType.HEATMAP:
            return self._create_heatmap(data, config, theme)
        else:
            raise ValueError(f"Unsupported chart type: {chart_type}")

    def _configure_theme(self, theme: Dict[str, Any]) -> None:
        """設定 Altair 主題"""

        def custom_theme():
            return {
                "config": {
                    "background": theme["background"],
                    "view": {"stroke": "transparent"},
                    "axis": {
                        "labelColor": theme["text_color"],
                        "titleColor": theme["text_color"],
                        "gridColor": theme["grid_color"],
                    },
                    "legend": {
                        "labelColor": theme["text_color"],
                        "titleColor": theme["text_color"],
                    },
                    "title": {"color": theme["text_color"]},
                    "range": {"category": theme["colors"]},
                }
            }

        alt.themes.register("custom", custom_theme)
        alt.themes.enable("custom")

    def _create_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立長條圖"""
        chart = alt.Chart(data).mark_bar()

        # 編碼
        encoding = {
            "x": alt.X(
                f"{config.x_field}:N",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_grouped_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立分組長條圖"""
        if not config.color_field:
            return self._create_bar(data, config, theme)

        chart = alt.Chart(data).mark_bar()

        encoding = {
            "x": alt.X(f"{config.color_field}:N", title=None),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
            "color": alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            ),
            "column": alt.Column(
                f"{config.x_field}:N",
                title=config.x_axis.title if config.x_axis else None,
            ),
        }

        return chart.encode(**encoding)

    def _create_stacked_bar(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立堆疊長條圖"""
        if not config.color_field:
            return self._create_bar(data, config, theme)

        chart = alt.Chart(data).mark_bar()

        encoding = {
            "x": alt.X(
                f"{config.x_field}:N",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
                stack="zero",
            ),
            "color": alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            ),
        }

        return chart.encode(**encoding)

    def _create_line(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立折線圖"""
        chart = alt.Chart(data).mark_line(point=True)

        encoding = {
            "x": alt.X(
                f"{config.x_field}:O",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_area(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立面積圖"""
        chart = alt.Chart(data).mark_area(opacity=0.7)

        encoding = {
            "x": alt.X(
                f"{config.x_field}:O",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_scatter(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立散點圖"""
        chart = alt.Chart(data).mark_circle(size=60, opacity=0.7)

        encoding = {
            "x": alt.X(
                f"{config.x_field}:Q",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_bubble(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立氣泡圖"""
        chart = alt.Chart(data).mark_circle(opacity=0.6)

        encoding = {
            "x": alt.X(
                f"{config.x_field}:Q",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.size_field:
            encoding["size"] = alt.Size(f"{config.size_field}:Q")

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_pie(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立圓餅圖"""
        chart = alt.Chart(data).mark_arc()

        encoding = {
            "theta": alt.Theta(f"{config.y_field}:Q"),
            "color": alt.Color(
                f"{config.x_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            ),
        }

        return chart.encode(**encoding)

    def _create_histogram(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立直方圖"""
        bins = config.options.get("bins", 30)

        chart = alt.Chart(data).mark_bar()

        encoding = {
            "x": alt.X(
                f"{config.x_field}:Q",
                bin=alt.Bin(maxbins=bins),
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y("count()", title="Frequency"),
        }

        if config.color_field:
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_box(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立箱形圖"""
        chart = alt.Chart(data).mark_boxplot()

        encoding = {
            "y": alt.Y(
                f"{config.y_field}:Q",
                title=config.y_axis.title if config.y_axis else None,
            ),
        }

        if config.color_field:
            encoding["x"] = alt.X(
                f"{config.color_field}:N",
                title=config.x_axis.title if config.x_axis else None,
            )
            encoding["color"] = alt.Color(
                f"{config.color_field}:N",
                scale=alt.Scale(range=theme["colors"]),
            )

        return chart.encode(**encoding)

    def _create_heatmap(
        self, data: pd.DataFrame, config: ChartConfig, theme: Dict[str, Any]
    ) -> Any:
        """建立熱力圖"""
        value_field = config.color_field or config.size_field or "value"

        chart = alt.Chart(data).mark_rect()

        encoding = {
            "x": alt.X(
                f"{config.x_field}:O",
                title=config.x_axis.title if config.x_axis else None,
            ),
            "y": alt.Y(
                f"{config.y_field}:O",
                title=config.y_axis.title if config.y_axis else None,
            ),
            "color": alt.Color(
                f"{value_field}:Q", scale=alt.Scale(scheme="yelloworangered")
            ),
        }

        return chart.encode(**encoding)

    def _apply_config(
        self, chart: Any, config: ChartConfig, options: RenderOptions
    ) -> Any:
        """套用配置"""
        width, height = self._get_dimensions(config, options)

        # 基本屬性
        chart = chart.properties(
            width=width
            - config.margin.get("left", 50)
            - config.margin.get("right", 50),
            height=height
            - config.margin.get("top", 50)
            - config.margin.get("bottom", 50),
        )

        # 標題
        if config.title:
            chart = chart.properties(
                title=alt.TitleParams(
                    text=config.title, fontSize=options.title_font_size
                )
            )

        # 互動
        if config.interactive and options.output_format == OutputFormat.HTML:
            chart = chart.interactive()

        # Tooltip - use all columns as tooltip
        if config.tooltip:
            chart = chart.encode(tooltip=alt.value(None))  # Reset, then use all fields
            # Enable default tooltips by using all available fields
            all_fields = [config.x_field, config.y_field]
            if config.color_field:
                all_fields.append(config.color_field)
            chart = chart.encode(tooltip=[f"{f}:N" for f in all_fields if f])

        return chart

    def _export(
        self, chart: Any, options: RenderOptions
    ) -> tuple[Optional[bytes], Optional[str]]:
        """匯出圖表"""
        if options.output_format == OutputFormat.JSON:
            return None, chart.to_json()

        elif options.output_format == OutputFormat.HTML:
            return None, chart.to_html()

        elif options.output_format == OutputFormat.PNG:
            try:
                png_data = chart.to_image(format="png", scale_factor=options.scale)
                return png_data, None
            except Exception as e:
                logger.warning(
                    f"Failed to export to PNG: {e}. "
                    "Make sure vl-convert-python is installed."
                )
                raise

        elif options.output_format == OutputFormat.SVG:
            try:
                svg_data = chart.to_image(format="svg")
                return (
                    None,
                    (
                        svg_data.decode("utf-8")
                        if isinstance(svg_data, bytes)
                        else svg_data
                    ),
                )
            except Exception as e:
                logger.warning(
                    f"Failed to export to SVG: {e}. "
                    "Make sure vl-convert-python is installed."
                )
                raise

        elif options.output_format == OutputFormat.PDF:
            try:
                pdf_data = chart.to_image(format="pdf")
                return pdf_data, None
            except Exception as e:
                logger.warning(
                    f"Failed to export to PDF: {e}. "
                    "Make sure vl-convert-python is installed."
                )
                raise

        return None, None


def get_vega_lite_spec(
    data: pd.DataFrame, config: ChartConfig, options: Optional[RenderOptions] = None
) -> dict:
    """便利函數：取得 Vega-Lite 規格

    Args:
        data: 圖表數據
        config: 圖表配置
        options: 渲染選項

    Returns:
        Vega-Lite 規格字典
    """
    renderer = AltairRenderer(options)
    result = renderer.render(
        data, config, RenderOptions(output_format=OutputFormat.JSON)
    )

    if result.success and result.content:
        return json.loads(result.content)
    else:
        raise ValueError(f"Failed to generate Vega-Lite spec: {result.error_message}")
