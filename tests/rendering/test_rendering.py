"""圖表渲染模組測試

測試渲染器的基本功能。
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.chart_config import ChartConfig, ChartType
from src.rendering import (
    MatplotlibRenderer,
    OutputFormat,
    RendererBackend,
    RenderOptions,
    RenderResult,
    create_renderer,
    get_available_backends,
    get_render_manager,
    is_backend_available,
    render_chart,
    save_chart,
)


# 測試數據
@pytest.fixture
def sample_data():
    """建立測試用數據"""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "D", "E"],
            "value": [23, 45, 56, 78, 32],
            "group": ["G1", "G1", "G2", "G2", "G1"],
        }
    )


@pytest.fixture
def sample_config():
    """建立測試用配置"""
    return ChartConfig(
        chart_type="bar",
        title="Test Chart",
        x_field="category",
        y_field="value",
    )


class TestOutputFormat:
    """測試輸出格式枚舉"""

    def test_format_values(self):
        """測試格式值"""
        assert OutputFormat.PNG.value == "png"
        assert OutputFormat.SVG.value == "svg"
        assert OutputFormat.PDF.value == "pdf"
        assert OutputFormat.HTML.value == "html"
        assert OutputFormat.JSON.value == "json"


class TestRendererBackend:
    """測試渲染後端枚舉"""

    def test_backend_values(self):
        """測試後端值"""
        assert RendererBackend.MATPLOTLIB.value == "matplotlib"
        assert RendererBackend.PLOTLY.value == "plotly"
        assert RendererBackend.ALTAIR.value == "altair"


class TestRenderOptions:
    """測試渲染選項"""

    def test_default_options(self):
        """測試預設選項"""
        options = RenderOptions()
        assert options.output_format == OutputFormat.PNG
        assert options.dpi == 150
        assert options.scale == 1.0
        assert options.theme == "default"

    def test_custom_options(self):
        """測試自訂選項"""
        options = RenderOptions(
            output_format=OutputFormat.SVG,
            dpi=300,
            width=1200,
            height=800,
        )
        assert options.output_format == OutputFormat.SVG
        assert options.dpi == 300
        assert options.width == 1200
        assert options.height == 800


class TestRenderResult:
    """測試渲染結果"""

    def test_success_result(self):
        """測試成功結果"""
        result = RenderResult(
            success=True,
            backend=RendererBackend.MATPLOTLIB,
            output_format=OutputFormat.PNG,
            data=b"test_data",
        )
        assert result.success
        assert result.backend == RendererBackend.MATPLOTLIB
        assert result.data == b"test_data"
        assert not result.is_interactive

    def test_interactive_result(self):
        """測試互動式結果"""
        result = RenderResult(
            success=True,
            backend=RendererBackend.PLOTLY,
            output_format=OutputFormat.HTML,
            content="<html>...</html>",
        )
        assert result.is_interactive

    def test_failed_result(self):
        """測試失敗結果"""
        result = RenderResult(
            success=False,
            backend=RendererBackend.MATPLOTLIB,
            output_format=OutputFormat.PNG,
            error_message="Test error",
        )
        assert not result.success
        assert result.error_message == "Test error"


class TestMatplotlibRenderer:
    """測試 Matplotlib 渲染器"""

    def test_renderer_properties(self):
        """測試渲染器屬性"""
        renderer = MatplotlibRenderer()
        assert renderer.backend == RendererBackend.MATPLOTLIB
        assert ChartType.BAR in renderer.supported_chart_types
        assert ChartType.LINE in renderer.supported_chart_types
        assert OutputFormat.PNG in renderer.supported_formats
        assert OutputFormat.SVG in renderer.supported_formats

    def test_supports_chart_type(self):
        """測試圖表類型支援"""
        renderer = MatplotlibRenderer()
        assert renderer.supports_chart_type(ChartType.BAR)
        assert renderer.supports_chart_type("bar")
        assert not renderer.supports_chart_type(ChartType.SANKEY)

    def test_supports_format(self):
        """測試輸出格式支援"""
        renderer = MatplotlibRenderer()
        assert renderer.supports_format(OutputFormat.PNG)
        assert renderer.supports_format("svg")
        assert not renderer.supports_format(OutputFormat.HTML)

    def test_render_bar_chart(self, sample_data, sample_config):
        """測試渲染長條圖"""
        renderer = MatplotlibRenderer()
        result = renderer.render(sample_data, sample_config)

        assert result.success
        assert result.backend == RendererBackend.MATPLOTLIB
        assert result.data is not None
        assert len(result.data) > 0

    def test_render_line_chart(self, sample_data):
        """測試渲染折線圖"""
        config = ChartConfig(
            chart_type="line",
            title="Line Chart",
            x_field="category",
            y_field="value",
        )
        renderer = MatplotlibRenderer()
        result = renderer.render(sample_data, config)

        assert result.success
        assert result.data is not None

    def test_render_scatter_chart(self):
        """測試渲染散點圖"""
        data = pd.DataFrame(
            {
                "x": [1, 2, 3, 4, 5],
                "y": [2, 4, 1, 5, 3],
            }
        )
        config = ChartConfig(
            chart_type="scatter",
            x_field="x",
            y_field="y",
        )
        renderer = MatplotlibRenderer()
        result = renderer.render(data, config)

        assert result.success

    def test_render_pie_chart(self, sample_data, sample_config):
        """測試渲染圓餅圖"""
        config = ChartConfig(
            chart_type="pie",
            x_field="category",
            y_field="value",
        )
        renderer = MatplotlibRenderer()
        result = renderer.render(sample_data, config)

        assert result.success

    def test_render_with_color_field(self, sample_data):
        """測試帶顏色欄位的渲染"""
        config = ChartConfig(
            chart_type="bar",
            x_field="category",
            y_field="value",
            color_field="group",
        )
        renderer = MatplotlibRenderer()
        result = renderer.render(sample_data, config)

        assert result.success

    def test_render_svg_output(self, sample_data, sample_config):
        """測試 SVG 輸出"""
        renderer = MatplotlibRenderer()
        options = RenderOptions(output_format=OutputFormat.SVG)
        result = renderer.render(sample_data, sample_config, options)

        assert result.success
        assert result.content is not None
        assert "<svg" in result.content

    def test_render_to_file(self, sample_data, sample_config):
        """測試渲染到檔案"""
        renderer = MatplotlibRenderer()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_chart.png"
            result = renderer.render_to_file(sample_data, sample_config, output_path)

            assert result.success
            assert result.file_path == output_path
            assert output_path.exists()
            assert output_path.stat().st_size > 0

    def test_render_empty_data(self, sample_config):
        """測試空數據處理"""
        renderer = MatplotlibRenderer()
        empty_data = pd.DataFrame()
        result = renderer.render(empty_data, sample_config)

        assert not result.success
        assert "empty" in result.error_message.lower()

    def test_render_invalid_field(self, sample_data):
        """測試無效欄位處理"""
        config = ChartConfig(
            chart_type="bar",
            x_field="nonexistent",
            y_field="value",
        )
        renderer = MatplotlibRenderer()
        result = renderer.render(sample_data, config)

        assert not result.success
        assert "not found" in result.error_message.lower()


class TestFactory:
    """測試工廠函數"""

    def test_get_available_backends(self):
        """測試取得可用後端"""
        backends = get_available_backends()
        assert RendererBackend.MATPLOTLIB in backends

    def test_is_backend_available(self):
        """測試後端可用性檢查"""
        assert is_backend_available(RendererBackend.MATPLOTLIB)
        assert is_backend_available("matplotlib")

    def test_create_renderer(self):
        """測試建立渲染器"""
        renderer = create_renderer(RendererBackend.MATPLOTLIB)
        assert isinstance(renderer, MatplotlibRenderer)

    def test_create_renderer_with_string(self):
        """測試用字串建立渲染器"""
        renderer = create_renderer("matplotlib")
        assert isinstance(renderer, MatplotlibRenderer)

    def test_create_renderer_invalid(self):
        """測試建立無效渲染器"""
        with pytest.raises(ValueError):
            create_renderer("invalid_backend")


class TestRenderManager:
    """測試渲染管理器"""

    def test_get_render_manager(self):
        """測試取得渲染管理器"""
        manager = get_render_manager()
        assert manager is not None

    def test_manager_render(self, sample_data, sample_config):
        """測試管理器渲染"""
        manager = get_render_manager()
        result = manager.render(sample_data, sample_config)

        assert result.success

    def test_manager_get_supported_chart_types(self):
        """測試取得支援的圖表類型"""
        manager = get_render_manager()
        types = manager.get_supported_chart_types()

        assert ChartType.BAR in types
        assert ChartType.LINE in types

    def test_manager_get_supported_formats(self):
        """測試取得支援的格式"""
        manager = get_render_manager()
        formats = manager.get_supported_formats()

        assert OutputFormat.PNG in formats


class TestConvenienceFunctions:
    """測試便利函數"""

    def test_render_chart(self, sample_data, sample_config):
        """測試 render_chart 函數"""
        result = render_chart(sample_data, sample_config)

        assert result.success
        assert result.data is not None

    def test_render_chart_with_format(self, sample_data, sample_config):
        """測試指定格式的 render_chart"""
        result = render_chart(sample_data, sample_config, output_format="svg")

        assert result.success
        assert result.content is not None

    def test_save_chart(self, sample_data, sample_config):
        """測試 save_chart 函數"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "test_chart.png")
            result = save_chart(sample_data, sample_config, output_path)

            assert result.success
            assert Path(output_path).exists()


# ========== Plotly 整合測試（需要 Plotly）==========


@pytest.mark.skipif(
    not is_backend_available(RendererBackend.PLOTLY),
    reason="Plotly not available",
)
class TestPlotlyRenderer:
    """測試 Plotly 渲染器"""

    def test_renderer_properties(self):
        """測試渲染器屬性"""
        from src.rendering import PlotlyRenderer

        renderer = PlotlyRenderer()
        assert renderer.backend == RendererBackend.PLOTLY
        assert OutputFormat.HTML in renderer.supported_formats

    def test_render_html(self, sample_data, sample_config):
        """測試 HTML 輸出"""
        from src.rendering import PlotlyRenderer

        renderer = PlotlyRenderer()
        options = RenderOptions(output_format=OutputFormat.HTML)
        result = renderer.render(sample_data, sample_config, options)

        assert result.success
        assert result.content is not None
        assert "<html" in result.content.lower() or "plotly" in result.content.lower()


# ========== Altair 整合測試（需要 Altair）==========


@pytest.mark.skipif(
    not is_backend_available(RendererBackend.ALTAIR),
    reason="Altair not available",
)
class TestAltairRenderer:
    """測試 Altair 渲染器"""

    def test_renderer_properties(self):
        """測試渲染器屬性"""
        from src.rendering import AltairRenderer

        renderer = AltairRenderer()
        assert renderer.backend == RendererBackend.ALTAIR
        assert OutputFormat.JSON in renderer.supported_formats

    def test_render_json(self, sample_data, sample_config):
        """測試 JSON 輸出"""
        from src.rendering import AltairRenderer

        renderer = AltairRenderer()
        options = RenderOptions(output_format=OutputFormat.JSON)
        result = renderer.render(sample_data, sample_config, options)

        assert result.success
        assert result.content is not None
        assert "$schema" in result.content  # Vega-Lite spec


class TestThemes:
    """測試主題功能"""

    def test_default_theme(self, sample_data, sample_config):
        """測試預設主題"""
        renderer = MatplotlibRenderer()
        options = RenderOptions(theme="default")
        result = renderer.render(sample_data, sample_config, options)

        assert result.success

    def test_dark_theme(self, sample_data, sample_config):
        """測試暗色主題"""
        renderer = MatplotlibRenderer()
        options = RenderOptions(theme="dark")
        result = renderer.render(sample_data, sample_config, options)

        assert result.success

    def test_colorblind_theme(self, sample_data, sample_config):
        """測試色盲友善主題"""
        renderer = MatplotlibRenderer()
        options = RenderOptions(theme="colorblind")
        result = renderer.render(sample_data, sample_config, options)

        assert result.success
