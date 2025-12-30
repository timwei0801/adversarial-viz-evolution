"""
Visualization Utilities

Helper functions for rendering and saving charts.
"""

from typing import Any, Optional, Union
from pathlib import Path
from io import BytesIO

import pandas as pd
from PIL import Image
from loguru import logger

from ..data.chart_config import ChartConfig


def render_chart(
    config: ChartConfig,
    data: pd.DataFrame,
    engine: str = "matplotlib",
) -> Image.Image:
    """
    Render a chart to an image.

    Args:
        config: Chart configuration
        data: Data to visualize
        engine: Rendering engine ("matplotlib", "plotly", "altair")

    Returns:
        PIL Image of the rendered chart
    """
    if engine == "matplotlib":
        return _render_matplotlib(config, data)
    elif engine == "plotly":
        return _render_plotly(config, data)
    elif engine == "altair":
        return _render_altair(config, data)
    else:
        raise ValueError(f"Unknown rendering engine: {engine}")


def _render_matplotlib(config: ChartConfig, data: pd.DataFrame) -> Image.Image:
    """Render using matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(
            figsize=(config.width / 100, config.height / 100),
            dpi=100
        )

        chart_type = config.chart_type
        x_field = config.x_field
        y_field = config.y_field

        if chart_type == "bar":
            if x_field and y_field:
                ax.bar(data[x_field], data[y_field])
            else:
                # Default: first categorical vs first numeric
                numeric_cols = data.select_dtypes(include=['number']).columns
                cat_cols = data.select_dtypes(include=['object', 'category']).columns
                if len(cat_cols) > 0 and len(numeric_cols) > 0:
                    ax.bar(data[cat_cols[0]], data[numeric_cols[0]])

        elif chart_type == "line":
            if x_field and y_field:
                ax.plot(data[x_field], data[y_field])
            else:
                numeric_cols = data.select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0:
                    ax.plot(data[numeric_cols[0]])

        elif chart_type == "scatter":
            if x_field and y_field:
                ax.scatter(data[x_field], data[y_field])
            else:
                numeric_cols = data.select_dtypes(include=['number']).columns
                if len(numeric_cols) >= 2:
                    ax.scatter(data[numeric_cols[0]], data[numeric_cols[1]])

        elif chart_type in ["pie", "donut"]:
            if x_field and y_field:
                ax.pie(data[y_field], labels=data[x_field])
            else:
                cat_cols = data.select_dtypes(include=['object', 'category']).columns
                numeric_cols = data.select_dtypes(include=['number']).columns
                if len(cat_cols) > 0 and len(numeric_cols) > 0:
                    ax.pie(data[numeric_cols[0]], labels=data[cat_cols[0]])

        elif chart_type == "histogram":
            if y_field:
                ax.hist(data[y_field], bins=20)
            else:
                numeric_cols = data.select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0:
                    ax.hist(data[numeric_cols[0]], bins=20)

        # Set title
        if config.title:
            ax.set_title(config.title)

        # Set axis labels
        if config.x_axis and config.x_axis.title:
            ax.set_xlabel(config.x_axis.title)
        if config.y_axis and config.y_axis.title:
            ax.set_ylabel(config.y_axis.title)

        # Apply axis settings
        if config.y_axis:
            if config.y_axis.min_value is not None:
                ax.set_ylim(bottom=config.y_axis.min_value)
            if config.y_axis.max_value is not None:
                ax.set_ylim(top=config.y_axis.max_value)
            if config.y_axis.reversed:
                ax.invert_yaxis()

        if config.x_axis:
            if config.x_axis.reversed:
                ax.invert_xaxis()

        plt.tight_layout()

        # Convert to PIL Image
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        image = Image.open(buf).copy()

        plt.close(fig)

        return image

    except Exception as e:
        logger.error(f"Matplotlib rendering failed: {e}")
        # Return placeholder
        return Image.new('RGB', (config.width, config.height), color='white')


def _render_plotly(config: ChartConfig, data: pd.DataFrame) -> Image.Image:
    """Render using plotly."""
    try:
        import plotly.express as px
        import plotly.graph_objects as go

        chart_type = config.chart_type
        x_field = config.x_field
        y_field = config.y_field

        if chart_type == "bar":
            fig = px.bar(data, x=x_field, y=y_field, title=config.title)
        elif chart_type == "line":
            fig = px.line(data, x=x_field, y=y_field, title=config.title)
        elif chart_type == "scatter":
            fig = px.scatter(data, x=x_field, y=y_field, title=config.title)
        elif chart_type in ["pie", "donut"]:
            fig = px.pie(data, names=x_field, values=y_field, title=config.title)
        elif chart_type == "histogram":
            fig = px.histogram(data, x=y_field, title=config.title)
        else:
            fig = px.bar(data, x=x_field, y=y_field, title=config.title)

        fig.update_layout(
            width=config.width,
            height=config.height,
        )

        # Convert to image
        img_bytes = fig.to_image(format="png")
        image = Image.open(BytesIO(img_bytes))

        return image

    except Exception as e:
        logger.warning(f"Plotly rendering failed: {e}, falling back to matplotlib")
        return _render_matplotlib(config, data)


def _render_altair(config: ChartConfig, data: pd.DataFrame) -> Image.Image:
    """Render using altair."""
    try:
        import altair as alt
        import vl_convert as vlc

        chart_type = config.chart_type
        x_field = config.x_field or 'x'
        y_field = config.y_field or 'y'

        base = alt.Chart(data).properties(
            title=config.title or "",
            width=config.width,
            height=config.height,
        )

        if chart_type == "bar":
            chart = base.mark_bar().encode(
                x=alt.X(x_field),
                y=alt.Y(y_field),
            )
        elif chart_type == "line":
            chart = base.mark_line().encode(
                x=alt.X(x_field),
                y=alt.Y(y_field),
            )
        elif chart_type == "scatter":
            chart = base.mark_circle().encode(
                x=alt.X(x_field),
                y=alt.Y(y_field),
            )
        else:
            chart = base.mark_bar().encode(
                x=alt.X(x_field),
                y=alt.Y(y_field),
            )

        # Convert to PNG
        png_data = vlc.vegalite_to_png(chart.to_json())
        image = Image.open(BytesIO(png_data))

        return image

    except Exception as e:
        logger.warning(f"Altair rendering failed: {e}, falling back to matplotlib")
        return _render_matplotlib(config, data)


def save_chart(
    image: Image.Image,
    path: Union[str, Path],
    format: str = "png",
) -> Path:
    """
    Save chart image to file.

    Args:
        image: PIL Image to save
        path: Output path
        format: Image format

    Returns:
        Path to saved file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.suffix:
        path = path.with_suffix(f".{format}")

    image.save(path, format=format.upper())
    logger.debug(f"Chart saved to {path}")

    return path


def chart_to_base64(image: Image.Image, format: str = "png") -> str:
    """Convert chart image to base64 string."""
    import base64

    buf = BytesIO()
    image.save(buf, format=format.upper())
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')
