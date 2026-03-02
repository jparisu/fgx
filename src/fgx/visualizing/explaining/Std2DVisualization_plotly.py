"""Standard two-panel Plotly layout helper for 1D explanation plots."""

from __future__ import annotations

import logging

from plotly.subplots import make_subplots

from fgx.visualizing.dataplotting.DataPlotter import PlotlyAxes

logger = logging.getLogger(__name__)


def _pad_limits(limits: tuple[float, float], padding: float) -> tuple[float, float]:
    """Apply relative padding to axis limits.

    Args:
        limits: Raw axis limits.
        padding: Relative padding ratio.

    Returns:
        tuple[float, float]: Expanded limits.
    """
    min_value = float(min(limits[0], limits[1]))
    max_value = float(max(limits[0], limits[1]))
    span = max_value - min_value
    if span == 0:
        span = max(1.0, abs(min_value) * 0.1)
    return min_value - span * padding, max_value + span * padding


def generate_default_double_figure_plotly(
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    *,
    x_label: str = "Feature",
    y_label: str = "Predictions",
    y2_label: str = "Distributions",
    title: str = "Explanations",
    padding: float = 0.02,
) -> tuple[PlotlyAxes, PlotlyAxes]:
    """Generate a two-panel Plotly figure for explanation curves + distribution.

    Args:
        x_limits: Feature-axis limits.
        y_limits: Main explanation-axis limits.
        x_label: Shared x-axis label.
        y_label: Top-panel y-axis label.
        y2_label: Bottom-panel y-axis label.
        title: Figure title.
        padding: Relative padding applied to axis limits.

    Returns:
        tuple[PlotlyAxes, PlotlyAxes]: Wrapped axes ``(top, bottom)``.
    """
    logger.debug("Generating default Plotly double figure with x_limits=%s, y_limits=%s", x_limits, y_limits)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.8, 0.2],
        shared_xaxes=True,
        vertical_spacing=0.04,
    )

    x_min_value, x_max_value = _pad_limits(x_limits, padding)
    min_y_value, max_y_value = _pad_limits(y_limits, padding)

    fig.update_layout(title_text=title)
    fig.update_xaxes(range=[x_min_value, x_max_value], row=1, col=1, showticklabels=False, showgrid=True)
    fig.update_xaxes(range=[x_min_value, x_max_value], row=2, col=1, title_text=x_label, showgrid=True)
    fig.update_yaxes(range=[min_y_value, max_y_value], row=1, col=1, title_text=y_label, showgrid=True)
    fig.update_yaxes(
        range=[0.0, 1.0 + 10 * padding],
        row=2,
        col=1,
        title_text=y2_label,
        showticklabels=False,
        showgrid=True,
    )

    return PlotlyAxes(fig=fig, row=1, col=1), PlotlyAxes(fig=fig, row=2, col=1)
