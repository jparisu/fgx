"""Standard 3D Plotly layout helper for explanation surfaces/curves."""

from __future__ import annotations

import logging

import numpy as np
import plotly.graph_objects as go

from fgx.visualizing.dataplotting.DataPlotter3D import PlotlyAxes3D

logger = logging.getLogger(__name__)


def _pad_limits(limits: tuple[float, float], padding: float) -> tuple[float, float]:
    min_value = float(min(limits[0], limits[1]))
    max_value = float(max(limits[0], limits[1]))
    span = max_value - min_value
    if span == 0:
        span = max(1.0, abs(min_value) * 0.1)
    return min_value - span * padding, max_value + span * padding


def _camera(azimuth: float, elevation: float, radius: float = 1.8) -> dict[str, dict[str, float]]:
    az = np.deg2rad(azimuth)
    el = np.deg2rad(elevation)
    return {
        "eye": {
            "x": float(radius * np.cos(el) * np.cos(az)),
            "y": float(radius * np.cos(el) * np.sin(az)),
            "z": float(radius * np.sin(el)),
        }
    }


def generate_default_figure_3d_plotly(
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
) -> PlotlyAxes3D:
    """Generate one 3D Plotly figure with configured labels and camera."""
    logger.debug(
        "Generating default 3D Plotly figure with x=%s y=%s z=%s", x_limits, y_limits, z_limits
    )

    x_min, x_max = _pad_limits(x_limits, padding)
    y_min, y_max = _pad_limits(y_limits, padding)
    z_min, z_max = _pad_limits(z_limits, padding)

    fig = go.Figure()
    fig.update_layout(
        title=title,
        scene={
            "xaxis": {"title": x_label, "range": [x_min, x_max]},
            "yaxis": {"title": y_label, "range": [y_min, y_max]},
            "zaxis": {"title": z_label, "range": [z_min, z_max]},
            "camera": _camera(azimuth=azimuth, elevation=elevation),
        },
    )
    return PlotlyAxes3D(fig=fig, scene="scene")
