"""渲染器工廠與管理器

提供統一的渲染器建立和管理介面。
"""

from typing import Dict, List, Optional, Type, Union

import pandas as pd

from ..data.chart_config import ChartConfig, ChartType
from .base import (
    BaseRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
)

# 渲染器註冊表
_RENDERER_REGISTRY: Dict[RendererBackend, Type[BaseRenderer]] = {}


def register_renderer(backend: RendererBackend):
    """裝飾器：註冊渲染器"""

    def decorator(cls: Type[BaseRenderer]):
        _RENDERER_REGISTRY[backend] = cls
        return cls

    return decorator


# 延遲註冊渲染器
def _ensure_renderers_registered():
    """確保渲染器已註冊"""
    if RendererBackend.MATPLOTLIB not in _RENDERER_REGISTRY:
        from .matplotlib_renderer import MatplotlibRenderer

        _RENDERER_REGISTRY[RendererBackend.MATPLOTLIB] = MatplotlibRenderer

    if RendererBackend.PLOTLY not in _RENDERER_REGISTRY:
        try:
            from .plotly_renderer import PlotlyRenderer

            _RENDERER_REGISTRY[RendererBackend.PLOTLY] = PlotlyRenderer
        except ImportError:
            pass

    if RendererBackend.ALTAIR not in _RENDERER_REGISTRY:
        try:
            from .altair_renderer import AltairRenderer

            _RENDERER_REGISTRY[RendererBackend.ALTAIR] = AltairRenderer
        except ImportError:
            pass


def get_available_backends() -> List[RendererBackend]:
    """取得可用的渲染後端"""
    _ensure_renderers_registered()
    return list(_RENDERER_REGISTRY.keys())


def is_backend_available(backend: Union[RendererBackend, str]) -> bool:
    """檢查渲染後端是否可用"""
    if isinstance(backend, str):
        try:
            backend = RendererBackend(backend)
        except ValueError:
            return False

    _ensure_renderers_registered()
    return backend in _RENDERER_REGISTRY


def create_renderer(
    backend: Union[RendererBackend, str] = RendererBackend.MATPLOTLIB,
    options: Optional[RenderOptions] = None,
) -> BaseRenderer:
    """建立渲染器

    Args:
        backend: 渲染後端類型
        options: 渲染選項

    Returns:
        BaseRenderer: 渲染器實例

    Raises:
        ValueError: 如果後端不可用
    """
    if isinstance(backend, str):
        backend = RendererBackend(backend)

    _ensure_renderers_registered()

    if backend not in _RENDERER_REGISTRY:
        raise ValueError(
            f"Backend '{backend.value}' is not available. "
            f"Available backends: {[b.value for b in get_available_backends()]}"
        )

    renderer_class = _RENDERER_REGISTRY[backend]
    return renderer_class(options)


def get_best_renderer_for_format(
    output_format: Union[OutputFormat, str],
    options: Optional[RenderOptions] = None,
) -> BaseRenderer:
    """根據輸出格式選擇最佳渲染器

    Args:
        output_format: 輸出格式
        options: 渲染選項

    Returns:
        最適合的渲染器
    """
    if isinstance(output_format, str):
        output_format = OutputFormat(output_format)

    _ensure_renderers_registered()

    # 格式偏好順序
    format_preferences = {
        OutputFormat.HTML: [RendererBackend.PLOTLY, RendererBackend.ALTAIR],
        OutputFormat.JSON: [RendererBackend.ALTAIR, RendererBackend.PLOTLY],
        OutputFormat.PNG: [
            RendererBackend.MATPLOTLIB,
            RendererBackend.PLOTLY,
            RendererBackend.ALTAIR,
        ],
        OutputFormat.SVG: [
            RendererBackend.MATPLOTLIB,
            RendererBackend.PLOTLY,
            RendererBackend.ALTAIR,
        ],
        OutputFormat.PDF: [RendererBackend.MATPLOTLIB, RendererBackend.PLOTLY],
    }

    preferences = format_preferences.get(output_format, list(RendererBackend))

    for backend in preferences:
        if backend in _RENDERER_REGISTRY:
            renderer = create_renderer(backend, options)
            if renderer.supports_format(output_format):
                return renderer

    # 回退到 Matplotlib
    return create_renderer(RendererBackend.MATPLOTLIB, options)


def get_best_renderer_for_chart_type(
    chart_type: Union[ChartType, str],
    output_format: Optional[Union[OutputFormat, str]] = None,
    options: Optional[RenderOptions] = None,
) -> BaseRenderer:
    """根據圖表類型選擇最佳渲染器

    Args:
        chart_type: 圖表類型
        output_format: 輸出格式（可選）
        options: 渲染選項

    Returns:
        最適合的渲染器
    """
    if isinstance(chart_type, str):
        chart_type = ChartType(chart_type)

    if output_format and isinstance(output_format, str):
        output_format = OutputFormat(output_format)

    _ensure_renderers_registered()

    # 圖表類型偏好順序
    chart_preferences = {
        # Plotly 更適合的類型
        ChartType.SANKEY: [RendererBackend.PLOTLY],
        ChartType.TREEMAP: [RendererBackend.PLOTLY],
        ChartType.RADAR: [RendererBackend.PLOTLY],
        # Altair 更適合的類型
        # Matplotlib 更適合的類型
        ChartType.VIOLIN: [RendererBackend.MATPLOTLIB, RendererBackend.PLOTLY],
    }

    preferences = chart_preferences.get(
        chart_type,
        [
            RendererBackend.MATPLOTLIB,
            RendererBackend.PLOTLY,
            RendererBackend.ALTAIR,
        ],
    )

    for backend in preferences:
        if backend in _RENDERER_REGISTRY:
            renderer = create_renderer(backend, options)
            if renderer.supports_chart_type(chart_type):
                # 如果指定了輸出格式，也要檢查支援
                if output_format and not renderer.supports_format(output_format):
                    continue
                return renderer

    # 回退到 Matplotlib
    return create_renderer(RendererBackend.MATPLOTLIB, options)


class RenderManager:
    """渲染管理器

    提供統一的渲染介面，自動選擇最佳渲染器。
    """

    def __init__(self, default_options: Optional[RenderOptions] = None):
        self.default_options = default_options or RenderOptions()
        self._renderers: Dict[RendererBackend, BaseRenderer] = {}

    def get_renderer(self, backend: Union[RendererBackend, str]) -> BaseRenderer:
        """取得或建立渲染器（快取）"""
        if isinstance(backend, str):
            backend = RendererBackend(backend)

        if backend not in self._renderers:
            self._renderers[backend] = create_renderer(backend, self.default_options)

        return self._renderers[backend]

    def render(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        backend: Optional[Union[RendererBackend, str]] = None,
        options: Optional[RenderOptions] = None,
    ) -> RenderResult:
        """渲染圖表

        Args:
            data: 圖表數據
            config: 圖表配置
            backend: 渲染後端（如果不指定則自動選擇）
            options: 渲染選項

        Returns:
            RenderResult: 渲染結果
        """
        options = options or self.default_options

        if backend:
            renderer = self.get_renderer(backend)
        else:
            # 自動選擇
            chart_type = (
                ChartType(config.chart_type)
                if isinstance(config.chart_type, str)
                else config.chart_type
            )
            renderer = get_best_renderer_for_chart_type(
                chart_type, options.output_format, options
            )

        return renderer.render(data, config, options)

    def render_to_file(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        output_path: str,
        backend: Optional[Union[RendererBackend, str]] = None,
        options: Optional[RenderOptions] = None,
    ) -> RenderResult:
        """渲染圖表並儲存到檔案"""
        options = options or self.default_options

        if backend:
            renderer = self.get_renderer(backend)
        else:
            # 根據副檔名選擇
            ext = output_path.split(".")[-1].lower()
            try:
                output_format = OutputFormat(ext)
            except ValueError:
                output_format = OutputFormat.PNG

            renderer = get_best_renderer_for_format(output_format, options)

        return renderer.render_to_file(data, config, output_path, options)

    def render_multiple(
        self,
        data: pd.DataFrame,
        config: ChartConfig,
        formats: List[Union[OutputFormat, str]],
        backend: Optional[Union[RendererBackend, str]] = None,
    ) -> Dict[OutputFormat, RenderResult]:
        """渲染多種格式

        Args:
            data: 圖表數據
            config: 圖表配置
            formats: 輸出格式列表
            backend: 渲染後端

        Returns:
            格式到渲染結果的映射
        """
        results = {}

        for fmt in formats:
            if isinstance(fmt, str):
                fmt = OutputFormat(fmt)

            options = RenderOptions(output_format=fmt)

            if backend:
                renderer = self.get_renderer(backend)
            else:
                renderer = get_best_renderer_for_format(fmt)

            results[fmt] = renderer.render(data, config, options)

        return results

    def get_supported_chart_types(
        self, backend: Optional[Union[RendererBackend, str]] = None
    ) -> List[ChartType]:
        """取得支援的圖表類型"""
        if backend:
            renderer = self.get_renderer(backend)
            return renderer.supported_chart_types
        else:
            # 所有渲染器支援的類型聯集
            all_types = set()
            _ensure_renderers_registered()
            for b in _RENDERER_REGISTRY:
                renderer = self.get_renderer(b)
                all_types.update(renderer.supported_chart_types)
            return list(all_types)

    def get_supported_formats(
        self, backend: Optional[Union[RendererBackend, str]] = None
    ) -> List[OutputFormat]:
        """取得支援的輸出格式"""
        if backend:
            renderer = self.get_renderer(backend)
            return renderer.supported_formats
        else:
            # 所有渲染器支援的格式聯集
            all_formats = set()
            _ensure_renderers_registered()
            for b in _RENDERER_REGISTRY:
                renderer = self.get_renderer(b)
                all_formats.update(renderer.supported_formats)
            return list(all_formats)


# 預設管理器實例
_default_manager: Optional[RenderManager] = None


def get_render_manager() -> RenderManager:
    """取得預設渲染管理器"""
    global _default_manager
    if _default_manager is None:
        _default_manager = RenderManager()
    return _default_manager


def reset_render_manager():
    """重置預設渲染管理器"""
    global _default_manager
    _default_manager = None


# 便利函數
def render_chart(
    data: pd.DataFrame,
    config: ChartConfig,
    output_format: Union[OutputFormat, str] = OutputFormat.PNG,
    backend: Optional[Union[RendererBackend, str]] = None,
    **options_kwargs,
) -> RenderResult:
    """便利函數：渲染圖表

    Args:
        data: 圖表數據
        config: 圖表配置
        output_format: 輸出格式
        backend: 渲染後端
        **options_kwargs: 渲染選項參數

    Returns:
        RenderResult: 渲染結果
    """
    if isinstance(output_format, str):
        output_format = OutputFormat(output_format)

    options = RenderOptions(output_format=output_format, **options_kwargs)

    manager = get_render_manager()
    return manager.render(data, config, backend, options)


def save_chart(
    data: pd.DataFrame,
    config: ChartConfig,
    output_path: str,
    backend: Optional[Union[RendererBackend, str]] = None,
    **options_kwargs,
) -> RenderResult:
    """便利函數：渲染並儲存圖表

    Args:
        data: 圖表數據
        config: 圖表配置
        output_path: 輸出檔案路徑
        backend: 渲染後端
        **options_kwargs: 渲染選項參數

    Returns:
        RenderResult: 渲染結果
    """
    options = RenderOptions(**options_kwargs)

    manager = get_render_manager()
    return manager.render_to_file(data, config, output_path, backend, options)
