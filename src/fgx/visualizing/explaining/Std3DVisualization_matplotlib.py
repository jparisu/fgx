"""Standard 3D Matplotlib layout helper for explanation surfaces/curves."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt

from fgx.visualizing.dataplotting.DataPlotter3D import MatplotlibAxes3D

logger = logging.getLogger(__name__)


def _pad_limits(limits: tuple[float, float], padding: float) -> tuple[float, float]:
    min_value = float(min(limits[0], limits[1]))
    max_value = float(max(limits[0], limits[1]))
    span = max_value - min_value
    if span == 0:
        span = max(1.0, abs(min_value) * 0.1)
    return min_value - span * padding, max_value + span * padding


def generate_default_figure_3d_matplotlib(
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    z_limits: tuple[float, float],
    *,
    x_label: str = "Feature",
    y_label: str = "Predictions",
    z_label: str = "PDF",
    title: str = "3D Prediction Distributions",
    azimuth: float = 45.0,
    elevation: float = 25.0,
    padding: float = 0.02,
) -> MatplotlibAxes3D:
    """Generate one 3D Matplotlib figure with configured labels and camera."""
    logger.debug(
        "Generating default 3D Matplotlib figure with x=%s y=%s z=%s", x_limits, y_limits, z_limits
    )

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    fig.suptitle(title)

    x_min, x_max = _pad_limits(x_limits, padding)
    y_min, y_max = _pad_limits(y_limits, padding)
    z_min, z_max = _pad_limits(z_limits, padding)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_zlabel(z_label)
    ax.view_init(elev=elevation, azim=azimuth)
    ax.grid(True, alpha=0.25)

    return MatplotlibAxes3D(ax=ax, fig=fig)
