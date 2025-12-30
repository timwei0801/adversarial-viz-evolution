"""渲染器基礎架構

定義所有渲染器的共用介面與基礎類別。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from loguru import logger

from ..data.chart_config import ChartConfig, ChartType


class OutputFormat(Enum):
    """支援的輸出格式"""

    PNG = "png"
    SVG = "svg"
    PDF = "pdf"
    HTML = "html"  # 互動式圖表
    JSON = "json"  # Vega/Vega-Lite spec


class RendererBackend(Enum):
    """渲染器後端"""

    MATPLOTLIB = "matplotlib"
    PLOTLY = "plotly"
    ALTAIR = "altair"


@dataclass
class RenderResult:
    """渲染結果

    封裝渲染的輸出結果，包含圖片數據或檔案路徑。
    """

    success: bool
    backend: RendererBackend
    output_format: OutputFormat

    # 輸出內容（二選一）
    data: Optional[bytes] = None  # 二進位數據 (PNG, PDF)
    content: Optional[str] = None  # 文字內容 (SVG, HTML, JSON)
    file_path: Optional[Path] = None  # 如果已儲存到檔案

    # 圖表物件（用於進一步操作）
    figure: Optional[Any] = None

    # 錯誤訊息
    error_message: Optional[str] = None

    # 元數據
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_interactive(self) -> bool:
        """是否為互動式輸出"""
        return self.output_format == OutputFormat.HTML


@dataclass
class RenderOptions:
    """渲染選項

    控制渲染行為的各種選項。
    """

    # 輸出設定
    output_format: OutputFormat = OutputFormat.PNG
    dpi: int = 150  # 圖片解析度
    quality: int = 95  # JPEG 品質 (如果適用)

    # 尺寸（覆蓋 ChartConfig 中的設定）
    width: Optional[int] = None
    height: Optional[int] = None
    scale: float = 1.0  # 縮放比例

    # 樣式
    theme: str = "default"  # 主題名稱
    font_family: str = "sans-serif"
    title_font_size: int = 16
    label_font_size: int = 12

    # 互動設定（僅適用於 HTML 輸出）
    enable_zoom: bool = True
    enable_pan: bool = True
    enable_hover: bool = True
    enable_selection: bool = False

    # 其他
    transparent_background: bool = False
    include_plotly_js: str = "cdn"  # cdn, inline, False


class BaseRenderer(ABC):
    """渲染器基礎類別

    所有渲染器必須繼承此類別並實作抽象方法。
    """

    def __init__(self, options: Optional[RenderOptions] = None):
        self.options = options or RenderOptions()
        self._supported_chart_types: List[ChartType] = []
        self._supported_formats: List[OutputFormat] = []

    @property
    @abstractmethod
    def backend(self) -> RendererBackend:
        """返回渲染器後端類型"""
        pass

    @property
    def supported_chart_types(self) -> List[ChartType]:
        """支援的圖表類型"""
        return self._supported_chart_types

    @property
    def supported_formats(self) -> List[OutputFormat]:
        """支援的輸出格式"""
        return self._supported_formats

    def supports_chart_type(self, chart_type: Union[ChartType, str]) -> bool:
        """檢查是否支援指定圖表類型"""
        if isinstance(chart_type, str):
            try:
                chart_type = ChartType(chart_type)
            except ValueError:
                return False
        return chart_type in self._supported_chart_types

    def supports_format(self, output_format: Union[OutputFormat, str]) -> bool:
        """檢查是否支援指定輸出格式"""
        if isinstance(output_format, str):
            try:
                output_format = OutputFormat(output_format)
            except ValueError:
                return False
        return output_format in self._supported_formats

    @abstractmethod
    def render(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        options: Optional[RenderOptions] = None,
    ) -> RenderResult:
        """渲染圖表

        Args:
            data: 圖表數據
            config: 圖表配置
            options: 渲染選項（覆蓋初始化時的設定）

        Returns:
            RenderResult: 渲染結果
        """
        pass

    def render_to_file(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        output_path: Union[str, Path],
        options: Optional[RenderOptions] = None,
    ) -> RenderResult:
        """渲染圖表並儲存到檔案

        Args:
            data: 圖表數據
            config: 圖表配置
            output_path: 輸出檔案路徑
            options: 渲染選項

        Returns:
            RenderResult: 渲染結果
        """
        output_path = Path(output_path)

        # 根據副檔名決定輸出格式
        if options is None:
            options = RenderOptions()

        ext = output_path.suffix.lower().lstrip(".")
        try:
            options.output_format = OutputFormat(ext)
        except ValueError:
            logger.warning(f"Unknown file extension: {ext}, using PNG")
            options.output_format = OutputFormat.PNG

        # 渲染
        result = self.render(data, config, options)

        if not result.success:
            return result

        # 儲存到檔案
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if result.data:
                output_path.write_bytes(result.data)
            elif result.content:
                output_path.write_text(result.content, encoding="utf-8")
            else:
                return RenderResult(
                    success=False,
                    backend=self.backend,
                    output_format=options.output_format,
                    error_message="No output data to save",
                )

            result.file_path = output_path
            logger.info(f"Chart saved to: {output_path}")

        except Exception as e:
            return RenderResult(
                success=False,
                backend=self.backend,
                output_format=options.output_format,
                error_message=f"Failed to save file: {e}",
            )

        return result

    def _get_effective_options(self, options: Optional[RenderOptions]) -> RenderOptions:
        """合併選項，傳入的選項覆蓋預設選項"""
        if options is None:
            return self.options

        # 使用傳入的選項
        return options

    def _validate_inputs(
        self, data: pd.DataFrame, config: ChartConfig
    ) -> Optional[str]:
        """驗證輸入數據和配置

        Returns:
            錯誤訊息，如果驗證通過則返回 None
        """
        if data is None or data.empty:
            return "Data is empty or None"

        # 檢查必要欄位
        if config.x_field and config.x_field not in data.columns:
            return f"X field '{config.x_field}' not found in data"

        if config.y_field and config.y_field not in data.columns:
            return f"Y field '{config.y_field}' not found in data"

        # 檢查圖表類型支援
        try:
            chart_type = ChartType(config.chart_type)
            if not self.supports_chart_type(chart_type):
                return f"Chart type '{config.chart_type}' not supported by {self.backend.value}"
        except ValueError:
            return f"Unknown chart type: {config.chart_type}"

        return None

    def _get_dimensions(
        self, config: ChartConfig, options: RenderOptions
    ) -> tuple[int, int]:
        """取得圖表尺寸"""
        width = options.width or config.width
        height = options.height or config.height

        # 套用縮放
        width = int(width * options.scale)
        height = int(height * options.scale)

        return width, height


# 顏色主題定義
THEMES = {
    "default": {
        "colors": [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ],
        "background": "white",
        "text_color": "#333333",
        "grid_color": "#e0e0e0",
    },
    "dark": {
        "colors": [
            "#4ecdc4",
            "#ff6b6b",
            "#c9b1ff",
            "#ffeaa7",
            "#dfe6e9",
            "#fd79a8",
            "#74b9ff",
            "#a29bfe",
            "#55efc4",
            "#fab1a0",
        ],
        "background": "#1e1e1e",
        "text_color": "#ffffff",
        "grid_color": "#444444",
    },
    "minimal": {
        "colors": [
            "#2c3e50",
            "#e74c3c",
            "#3498db",
            "#2ecc71",
            "#f39c12",
            "#9b59b6",
            "#1abc9c",
            "#34495e",
        ],
        "background": "white",
        "text_color": "#2c3e50",
        "grid_color": "#ecf0f1",
    },
    "colorblind": {
        # 色盲友善配色
        "colors": [
            "#0072B2",
            "#E69F00",
            "#009E73",
            "#CC79A7",
            "#F0E442",
            "#56B4E9",
            "#D55E00",
            "#000000",
        ],
        "background": "white",
        "text_color": "#333333",
        "grid_color": "#e0e0e0",
    },
}


def get_theme(name: str) -> Dict[str, Any]:
    """取得主題配置"""
    return THEMES.get(name, THEMES["default"])
