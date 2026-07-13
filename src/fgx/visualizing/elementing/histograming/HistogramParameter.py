"""Styling parameter for histograms."""

from __future__ import annotations

from typing import Any

from fgx.visualizing.coloring import Color
from fgx.visualizing.elementing.basing import DataPlotterParameter


class HistogramParameter(DataPlotterParameter):
    """Visual styling for a histogram.

    Attributes:
        color: Bar fill color.
        alpha: Bar opacity in [0, 1].
        edge_color: Bar border color.
        density: If ``True``, normalize to a probability density.
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
        edge_color: Color | None = None,
        density: bool | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha
        self.edge_color = edge_color
        self.density = density

    @classmethod
    def attributes(cls) -> dict[str, type]:
        return {
            "color": Color,
            "alpha": float,
            "edge_color": Color,
            "density": bool,
        }

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"edge_color": "edgecolor"}

    def to_plotly(self) -> dict[str, Any]:
        marker: dict[str, Any] = {}
        if self.color is not None:
            marker["color"] = self._color_to_plotly(self.color)
        if self.edge_color is not None:
            marker["line"] = {"color": self._color_to_plotly(self.edge_color)}
        result: dict[str, Any] = {}
        if marker:
            result["marker"] = marker
        if self.alpha is not None:
            result["opacity"] = self.alpha
        if self.density:
            result["histnorm"] = "probability density"
        return result
