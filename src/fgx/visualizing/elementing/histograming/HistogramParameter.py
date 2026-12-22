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
        linestyle: Matplotlib line style of the bar border (e.g. ``'--'``).
            Matplotlib only: plotly bars have no dashed border.
    """

    def __init__(
        self,
        color: Color | None = None,
        alpha: float | None = None,
        edge_color: Color | None = None,
        density: bool | None = None,
        linestyle: str | None = None,
    ) -> None:
        self.color = color
        self.alpha = alpha
        self.edge_color = edge_color
        self.density = density
        self.linestyle = linestyle

    @classmethod
    def attributes(cls) -> dict[str, type]:
        """Map each styling attribute to its expected type.

        Returns:
            ``color`` and ``edge_color`` (:class:`Color`), ``alpha`` (float),
                ``density`` (bool) and ``linestyle`` (str).
        """
        return {
            "color": Color,
            "alpha": float,
            "edge_color": Color,
            "density": bool,
            "linestyle": str,
        }

    @classmethod
    def _matplotlib_keys(cls) -> dict[str, str]:
        return {"edge_color": "edgecolor"}

    def to_plotly(self) -> dict[str, Any]:
        """Return the kwargs of the plotly bar trace.

        ``color`` and ``edge_color`` become ``marker.color`` and
        ``marker.line.color``, ``alpha`` becomes ``opacity`` and a true
        ``density`` sets ``histnorm="probability density"``. ``linestyle`` is
        left out: plotly bars have no dashed border.

        Returns:
            The kwargs; unset attributes are omitted.
        """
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
