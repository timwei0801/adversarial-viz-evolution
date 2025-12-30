"""圖表渲染模組

提供多後端圖表渲染支援：Matplotlib、Plotly、Altair。

使用方式：

    # 方式 1: 使用便利函數
    from src.rendering import render_chart, save_chart

    result = render_chart(data, config, output_format="png")
    save_chart(data, config, "output.html")

    # 方式 2: 使用渲染管理器
    from src.rendering import get_render_manager

    manager = get_render_manager()
    result = manager.render(data, config)

    # 方式 3: 直接使用特定渲染器
    from src.rendering import MatplotlibRenderer, PlotlyRenderer

    renderer = PlotlyRenderer()
    result = renderer.render(data, config)
"""

# 基礎類別
from .base import (
    THEMES,
    BaseRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
    get_theme,
)

# 工廠函數
from .factory import (
    RenderManager,
    create_renderer,
    get_available_backends,
    get_best_renderer_for_chart_type,
    get_best_renderer_for_format,
    get_render_manager,
    is_backend_available,
    render_chart,
    reset_render_manager,
    save_chart,
)

# Matplotlib 渲染器（總是可用）
from .matplotlib_renderer import MatplotlibRenderer

# 延遲導入可選渲染器
try:
    from .plotly_renderer import PlotlyRenderer
except ImportError:
    PlotlyRenderer = None

try:
    from .altair_renderer import AltairRenderer, get_vega_lite_spec
except ImportError:
    AltairRenderer = None
    get_vega_lite_spec = None


__all__ = [
    # 基礎類別
    "BaseRenderer",
    "OutputFormat",
    "RenderOptions",
    "RenderResult",
    "RendererBackend",
    "THEMES",
    "get_theme",
    # 渲染器
    "MatplotlibRenderer",
    "PlotlyRenderer",
    "AltairRenderer",
    # 工廠與管理
    "RenderManager",
    "create_renderer",
    "get_available_backends",
    "get_best_renderer_for_chart_type",
    "get_best_renderer_for_format",
    "get_render_manager",
    "is_backend_available",
    "reset_render_manager",
    # 便利函數
    "render_chart",
    "save_chart",
    "get_vega_lite_spec",
]
