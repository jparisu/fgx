"""Standard two-panel Matplotlib layout helper for 1D explanation plots."""

from __future__ import annotations

import logging

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from fgx.visualizing.dataplotting.DataPlotter import MatplotlibAxes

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


def generate_default_double_figure_matplotlib(
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    *,
    x_label: str = "Feature",
    y_label: str = "Predictions",
    y2_label: str = "Distributions",
    title: str = "Explanations",
    padding: float = 0.02,
) -> tuple[MatplotlibAxes, MatplotlibAxes]:
    """Generate a two-panel Matplotlib figure for explanation curves + distribution.

    Args:
        x_limits: Feature-axis limits.
        y_limits: Main explanation-axis limits.
        x_label: Shared x-axis label.
        y_label: Top-panel y-axis label.
        y2_label: Bottom-panel y-axis label.
        title: Figure title.
        padding: Relative padding applied to axis limits.

    Returns:
        tuple[MatplotlibAxes, MatplotlibAxes]: Wrapped axes ``(top, bottom)``.
    """
    logger.debug("Generating default double figure with x_limits=%s, y_limits=%s", x_limits, y_limits)

    fig = plt.figure(figsize=(12, 6))
    gs = gridspec.GridSpec(2, 1, height_ratios=[8, 2])
    ax_top = fig.add_subplot(gs[0])
    ax_bottom = fig.add_subplot(gs[1], sharex=ax_top)

    # Configure figure
    fig.suptitle(title)

    # Set X axis
    x_min_value, x_max_value = _pad_limits(x_limits, padding)
    ax_top.set_xlim(x_min_value, x_max_value)
    ax_bottom.set_xlim(x_min_value, x_max_value)
    ax_bottom.set_xlabel(x_label)

    # Set Top axis
    min_y_value, max_y_value = _pad_limits(y_limits, padding)
    ax_top.set_ylabel(y_label)
    ax_top.set_ylim(min_y_value, max_y_value)
    ax_top.grid()
    ax_top.set_xticklabels([])

    # Set Bottom axis
    min_y2_value = 0.0
    max_y2_value = 1.0 + 10 * padding
    ax_bottom.set_ylabel(y2_label)
    ax_bottom.grid()
    ax_bottom.set_ylim(min_y2_value, max_y2_value)
    # Remove number values in bottom axis
    ax_bottom.set_yticklabels([])

    return MatplotlibAxes(ax_top, fig), MatplotlibAxes(ax_bottom, fig)
